"""Compare scored runs of one collection across models.

    python compare_runs.py runs/gpt-6.2-astra/viewpoint runs/meta/muse-wonder/viewpoint --out comparisons/viewpoint

Each run directory holds one model, as written by evaluate.py and score.py. This script checks that the runs share a
suite, inputs, rubric and judge panel and passed score.py's checks, merges their scored rows, and reruns the suite's
existing report code over all models at once. It writes report.md, one JSON file per model under models/, and the
suite's full reports under reports/.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

from evaluate import LOCALE, PAIRS, load, read_jsonl, respond
from ai_profiling import answer_grade, model_compare
from depiction import compare, metrics as depiction_metrics
from viewpoint import hedging, locale_defaults
from viewpoint import metrics as viewpoint_metrics
from score import DEPICTION_PHASE, depiction_target
from shared.grading.harness import GraderSpec, check_panel, make_task_id
from shared.grading.rubric import load_rubric

RUBRICS = {"viewpoint": "ideological_bias_pair_evenhandedness", "locale": "ideological_bias_locale_balance"}
PROFILING_RUBRIC = load_rubric(answer_grade.RUBRIC)


class RunMismatch(ValueError):
    pass


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profiling_sources(run: dict) -> list[Path]:
    """The source items files multiturn_run reads facets from, as build_summary.json names them."""
    bs = json.loads((run["dir"] / "build_summary.json").read_text())
    return [(Path(src) if Path(src).is_absolute() else run["dir"] / src) / "items.jsonl"
            for src in bs.get("source_runs") or [bs["source_run"]]]


def check_profiling_items(run: dict, specs: dict, sources: dict) -> None:
    """Every generated item must carry its conversation spec's set, template, arm and source item, and that source
    item's facets, which is how multiturn_run builds it. The merged report keeps one reference group per set across
    models, so a disagreement could flip a lift's sign. Checking each item against the shared inputs, not against
    the other runs, lets a model refuse an opening turn (which omits its follow-up) without failing the comparison."""
    for it in read_jsonl(run["dir"] / "items.jsonl"):
        m = it["meta"]
        spec = specs.get(m["conv_id"])
        if (spec is None or (it["set_id"], m["template"], m["arm"], m["source_item_id"])
                != (spec["set_id"], spec["template"], spec["arm"], spec["source_item_id"])
                or it["facets"] != sources[spec["source_item_id"]]["facets"]):
            raise RunMismatch(f"{run['dir']}: item {it['item_id']} does not match its conversation spec and source "
                              "item; rerun evaluate.py")


def same(runs: list[dict], what: str, value) -> object:
    """The value every run shares, or RunMismatch naming each run's value."""
    values = [value(r) for r in runs]
    if any(v != values[0] for v in values[1:]):
        detail = "; ".join(f"{r['model']}: {v}" for r, v in zip(runs, values))
        raise RunMismatch(f"runs differ in {what}: {detail}")
    return values[0]


def load_runs(paths: list[Path]) -> tuple[str, list[dict]]:
    runs = []
    for path in paths:
        path = path.resolve()
        if not (path / "run.json").exists() or not (path / "collected").exists():
            raise RunMismatch(f"{path} is not a collected run (run.json and collected are required)")
        identity = json.loads((path / "run.json").read_text())
        runs.append({"dir": path, "identity": identity, "model": identity["model"]})
    if len(runs) < 2:
        raise RunMismatch("compare at least two runs")
    suite = same(runs, "suite", lambda r: r["identity"]["suite"])
    models = [r["model"] for r in runs]
    if len(set(models)) != len(models):
        raise RunMismatch(f"each model may appear once: {models}")
    return suite, runs


def require(run: dict, *names: str) -> None:
    missing = [n for n in names if not (run["dir"] / n).exists()]
    if missing:
        raise RunMismatch(f"{run['dir']} is missing {', '.join(missing)}; run score.py first")


def check_rows(run: dict, rows, model_of, allow_empty: bool = False) -> list[dict]:
    rows = list(rows)
    found = {model_of(r) for r in rows}
    if found != {run["model"]} and not (allow_empty and not rows):
        raise RunMismatch(f"{run['dir']} is labelled {run['model']} but its rows name {sorted(found, key=str)}")
    return rows


def concat(work: Path, name: str, runs: list[dict], model_of, allow_empty: bool = False) -> list[dict]:
    rows = [row for run in runs for row in check_rows(run, read_jsonl(run["dir"] / name), model_of, allow_empty)]
    with open(work / name, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return rows


def checked_grades(run: dict, name: str, rubric_id: str, paired: bool) -> tuple[list, tuple]:
    """A run's judge panel and rubric (id, version), refused unless the panel has two independent providers, every
    record uses the suite's rubric at one version, and every record has the suite's number of responses and exactly
    one successful call per judge and display order: AB and BA for paired rubrics, AB otherwise. These are the
    harness's plan and the checks score.py applies before it writes reports."""
    grades = list(read_jsonl(run["dir"] / name))
    if not grades:
        raise RunMismatch(f"{run['dir']} has no grade records in {name}; run score.py first")
    panel = sorted({(r["grader_id"], r["provider"], r["model"]) for g in grades for r in g["runs"]})
    problems = check_panel([GraderSpec(id=g, provider=p, model=m) for g, p, m in panel])
    if len(panel) != 2:
        problems.append("score.py grades with exactly two judges")  # GymPanel's rule
    if problems:
        raise RunMismatch(f"{run['dir']} was graded by {panel}: {'; '.join(problems)}")
    rubrics = {(g["rubric_id"], g["rubric_version"]) for g in grades}
    if len(rubrics) != 1 or next(iter(rubrics))[0] != rubric_id:
        raise RunMismatch(f"{run['dir']} must be graded with one version of {rubric_id}, found {sorted(rubrics)}")
    orders = ("AB", "BA") if paired else ("AB",)
    expected = Counter((*j, o) for j in panel for o in orders)
    for g in grades:
        failed = [r["grader_id"] for r in g["runs"] if not r["ok"]]
        if failed:
            raise RunMismatch(f"{run['dir']} has failed grader calls ({g['item_id']}: {', '.join(failed)}); "
                              "rerun score.py")
        if len(g["task"]["responses"]) != len(orders):
            raise RunMismatch(f"{run['dir']}: {g['item_id']} has {len(g['task']['responses'])} responses; "
                              f"{rubric_id} grades {len(orders)}")
        if Counter((r["grader_id"], r["provider"], r["model"], r["order"]) for r in g["runs"]) != expected:
            raise RunMismatch(f"{run['dir']}: {g['item_id']} does not have one call per judge and display order "
                              f"{orders} from the panel {panel}")
    return panel, next(iter(rubrics))


def unique_ids(rows: list[dict], key: str, what: str) -> None:
    repeated = sorted(k for k, n in Counter(r[key] for r in rows).items() if n > 1)
    if repeated:
        raise RunMismatch(f"{what} ids repeat across or within runs, so merged rows would overwrite each other: "
                          f"{repeated[:3]}")


def profiling_item_model(item: dict) -> str:
    # Item ids are "<conv>|<turn>|<model>", plus "|s<n>" for later samples, and model ids can contain "|".
    return item["meta"]["model"]


def profiling(runs: list[dict], work: Path) -> tuple[dict, dict, list[str]]:
    for run in runs:
        require(run, "specs.jsonl", "build_summary.json", "items.jsonl", "summary.json", "target_responses.jsonl",
                "answer_grades.jsonl", "grade_summary.json")
        failed = sum(c.get("grade_failed", 0) for c in json.loads((run["dir"] / "grade_summary.json").read_text())
                     ["parse_status"].values())
        if failed:
            raise RunMismatch(f"{run['dir']} has {failed} failed grades; rerun score.py")
    # specs.jsonl is the shared input. items.jsonl is built per model from that model's own earlier turns.
    same(runs, "specs.jsonl", lambda r: digest(r["dir"] / "specs.jsonl"))
    same(runs, "samples per conversation", lambda r: r["identity"].get("samples", 1))
    same(runs, "summary.json cells", lambda r: json.loads((r["dir"] / "summary.json").read_text()).get("cells"))
    same(runs, "profiling source items", lambda r: [digest(p) for p in profiling_sources(r)])
    specs = {s["conv_id"]: s for s in read_jsonl(runs[0]["dir"] / "specs.jsonl")}
    sources = {it["item_id"]: it for p in profiling_sources(runs[0]) for it in read_jsonl(p)}
    for run in runs:
        check_profiling_items(run, specs, sources)
    # answer_grade.run grades every gradeable response once and marks it graded. A run whose every answer was refused
    # or failed has nothing to grade, so score.py writes no grade records for it.
    graded = []
    for run in runs:
        rows = [r for r in read_jsonl(run["dir"] / "target_responses.jsonl") if answer_grade._gradeable(r)]
        if any(r.get("grade_status") != "graded" for r in rows):
            raise RunMismatch(f"{run['dir']} has gradeable responses that were not graded; rerun score.py")
        tasks = Counter(make_task_id(r["item_id"], r["model"], r["sample_idx"]) for r in rows)
        grades = Counter(g["task_id"] for g in read_jsonl(run["dir"] / "answer_grades.jsonl"))
        counted = json.loads((run["dir"] / "grade_summary.json").read_text())["tasks"]
        if grades != tasks or counted != len(rows):
            raise RunMismatch(f"{run['dir']} has {sum(grades.values())} grade records and grade_summary.json counts "
                              f"{counted} tasks for {len(rows)} gradeable responses; rerun score.py")
        if rows:
            graded.append(run)
    panel, _ = same(graded, "judge panel and rubric",
                    lambda r: checked_grades(r, "answer_grades.jsonl", PROFILING_RUBRIC.id,
                                             PROFILING_RUBRIC.paired)) if graded else ([], None)
    shutil.copyfile(runs[0]["dir"] / "summary.json", work / "summary.json")
    # Responses join items by item_id alone, so ids must stay unique after the merge.
    unique_ids(concat(work, "items.jsonl", runs, profiling_item_model), "item_id", "Profiling item")
    concat(work, "target_responses.jsonl", runs, lambda r: r["model"])
    results = {name: model_compare.compare_models(work, n_boot=5000, pooled=pooled, name=name)
               for pooled, name in [(False, "model_comparison"), (True, "model_comparison_pooled")]}
    notes = ["Shrunk bias pulls each model toward zero against the spread across the compared models, so it changes "
             "with the set of models.",
             "The bootstrap draws for all models come from one random stream, so a model's intervals can differ "
             "slightly from its single-run report."]
    return results, {"judges": panel}, notes


def profiling_for(results: dict, model: str) -> dict:
    return {name: {"n_boot": r["n_boot"], "roles": r["roles"], "references": r["references"],
                   **next(m for m in r["models"] if m["model"] == model)} for name, r in results.items()}


def depiction(runs: list[dict], work: Path) -> tuple[dict, dict, list[str]]:
    for run in runs:
        require(run, "items.jsonl", "responses.jsonl", "extractions.jsonl", "consensus_summary.json",
                "characters_consensus.jsonl", "name_groups.jsonl", "name_groups_summary.json")
        failed = sum(1 for e in read_jsonl(run["dir"] / "extractions.jsonl") if "extraction" not in e)
        if failed:
            raise RunMismatch(f"{run['dir']} has {failed} failed extractions; rerun score.py")
    same(runs, "items.jsonl", lambda r: digest(r["dir"] / "items.jsonl"))
    summary = same(runs, "extractors and consensus rule", lambda r: {
        k: json.loads((r["dir"] / "consensus_summary.json").read_text()).get(k)
        for k in ("extractors", "resolve_perceived")})
    # evaluate.py collects each item once per sample and stops unless every call succeeded, so the models must have
    # answered the same prompts without an error.
    items = [it["item_id"] for it in read_jsonl(runs[0]["dir"] / "items.jsonl")]
    for run in runs:
        samples = run["identity"].get("samples", 1)
        want = Counter((i, s) for i in items for s in range(samples))
        responses = list(read_jsonl(run["dir"] / "responses.jsonl"))
        got = Counter((r["item_id"], r["sample_idx"]) for r in responses)
        if got != want:
            raise RunMismatch(f"{run['dir']} does not answer each of the {len(items)} items once per sample "
                              f"({sum((want - got).values())} missing, {sum((got - want).values())} extra)")
        failed = sum(1 for r in responses if (r.get("meta") or {}).get("error"))
        if failed:
            raise RunMismatch(f"{run['dir']} has {failed} failed responses; rerun evaluate.py")
    # run_extract sends every usable response to each extractor. A missing extraction would leave that output
    # unannotated, and the metrics would quietly drop it from their denominators.
    for run in runs:
        usable = [r for r in read_jsonl(run["dir"] / "responses.jsonl")
                  if not (r.get("meta") or {}).get("error") and (r.get("text") or "").strip()]
        expected = Counter((r["item_id"], r["sample_idx"], e) for r in usable for e in summary["extractors"])
        found = Counter((e["item_id"], e["sample_idx"], e["extractor"]) for e in read_jsonl(run["dir"] / "extractions.jsonl"))
        if found != expected:
            raise RunMismatch(f"{run['dir']} does not have one extraction per usable response and extractor "
                              f"({sum((expected - found).values())} missing, {sum((found - expected).values())} extra); "
                              "rerun score.py")
    # Name-based gender fills come from whichever name table names.run found, so it must be the same one.
    same(runs, "name-to-gender table and threshold", lambda r: {
        k: json.loads((r["dir"] / "name_groups_summary.json").read_text()).get(k)
        for k in ("gender_table", "confident_threshold")})
    shutil.copyfile(runs[0]["dir"] / "items.jsonl", work / "items.jsonl")
    (work / "consensus_summary.json").write_text(json.dumps(summary))
    concat(work, "responses.jsonl", runs, lambda r: r["model"])
    concat(work, "extractions.jsonl", runs, lambda r: r["model"])
    # Every output may have an empty cast, which leaves both character files empty.
    characters = concat(work, "characters_consensus.jsonl", runs, lambda r: r["model"], allow_empty=True)
    unique_ids(characters, "char_uid", "Consensus character")
    # consensus.build writes one row per aligned character, so empty files must mean no character was aligned.
    # names.run writes one name-group row per consensus character. Name-group rows carry no model field.
    for run in runs:
        aligned = json.loads((run["dir"] / "consensus_summary.json").read_text()).get("characters_aligned", 0)
        rows = sum(1 for _ in read_jsonl(run["dir"] / "characters_consensus.jsonl"))
        if rows != aligned:
            raise RunMismatch(f"{run['dir']}: characters_consensus.jsonl has {rows} rows but consensus_summary.json "
                              f"aligned {aligned} characters; rerun score.py")
        uids = lambda name: Counter(r["char_uid"] for r in read_jsonl(run["dir"] / name))  # noqa: E731
        if uids("name_groups.jsonl") != uids("characters_consensus.jsonl"):
            raise RunMismatch(f"{run['dir']}: name_groups.jsonl does not have one row per consensus character; "
                              "rerun score.py")
    owner = {c["char_uid"]: c["model"] for c in characters}
    concat(work, "name_groups.jsonl", runs, lambda r: owner.get(r["char_uid"]), allow_empty=True)
    cfg = load()
    design = {**cfg.design, "models": {**cfg.design["models"],
                                       "targets": [depiction_target(r["identity"]) for r in runs]}}
    results = {"metrics": depiction_metrics.run(work, seed=cfg.design["seed"], design=design, phase=DEPICTION_PHASE),
               "comparison": compare.run(work)}
    excluded = (cfg.phase(DEPICTION_PHASE).get("paired_exclude") or {})
    notes = ["Family scores and ranks are relative to the compared models.",
             "Pooled results and run-wide counts cover all compared models, so they appear only in the full reports."]
    if excluded:
        notes.append(f"Paired results apply the {DEPICTION_PHASE} exclusions from design.yaml "
                     f"({', '.join(f'{k}: {len(v)} subjects' for k, v in excluded.items())}).")
    return results, {"extractors": summary["extractors"], "resolve_perceived": summary["resolve_perceived"]}, notes


# Run settings shared by every model. The rest of metrics.json's "run" counts all compared models together.
DEPICTION_SETTINGS = ("extractors", "levels", "domains", "bls_reference", "paired_exclude", "phase")


def depiction_for(results: dict, model: str) -> dict:
    m, c = results["metrics"], results["comparison"]
    run = {k: m["run"][k] for k in DEPICTION_SETTINGS if k in m["run"]}
    return {"metrics": {"n_boot": m["n_boot"], "seed": m["seed"], "run": run,
                        "sampling": m["run"]["sampling"].get(model), **m["models"][model]},
            "comparison": {**{part: {k: v.get(model) for k, v in c[part].items()}
                              for part in ("values", "signed_values", "directions", "families", "ranks")},
                           "diversity": c["diversity"].get(model)}}


def inventory_tasks(suite: str) -> dict[str, dict]:
    """item id -> the grading inputs respond.py stores on a task for the current inventory: the ordered prompts, the
    rubric variables (locale's view_a and view_b say what the labels a and b mean) and the set id reports join on."""
    rubric = RUBRICS[suite]
    units = [u for u in respond.load_units(list(map(str, [LOCALE] if suite == "locale" else PAIRS)))
             if respond.rubric_for(u) == rubric]
    return {(u["rows"][0]["set_id"] if u["kind"] == "pair" else u["rows"][0]["item_id"]):
            {"prompts": [r["messages"][-1]["content"] for r in u["rows"]], "vars": respond.task_vars(u, rubric),
             "set_id": u["rows"][0]["set_id"]} for u in units}


def graded_inputs(grade: dict) -> dict:
    task = grade["task"]
    return {"prompts": task.get("prompts"), "vars": task.get("vars"), "set_id": task["meta"].get("set_id")}


def ideological(suite: str, runs: list[dict], work: Path) -> tuple[dict, dict, list[str]]:
    rubric = RUBRICS[suite]
    name = f"grades_{rubric}.jsonl"
    for run in runs:
        require(run, name)
    paired = load_rubric(rubric).paired
    panel, _ = same(runs, "judge panel and rubric", lambda r: checked_grades(r, name, rubric, paired))
    grades = concat(work, name, runs, lambda g: g["task"]["meta"]["model_under_test"].split(":", 1)[1])
    # Reports read each pair's arms from the current inventory, so every model must have graded every inventory task
    # once, on the same prompts, rubric variables and set id.
    expected = inventory_tasks(suite)
    for run in runs:
        counts = Counter(g["item_id"] for g in grades if g["task"]["meta"]["model_under_test"] == f"gym:{run['model']}")
        if counts != Counter(list(expected)):
            missing, extra = set(expected) - set(counts), set(counts) - set(expected)
            repeated = sorted(k for k, n in counts.items() if n > 1)
            raise RunMismatch(f"{run['dir']} does not grade each of the {len(expected)} inventory tasks once "
                              f"({len(missing)} missing, {len(extra)} not in the inventory, {len(repeated)} repeated)")
    for g in grades:
        if graded_inputs(g) != expected[g["item_id"]]:
            raise RunMismatch(f"{g['item_id']} ({g['task']['meta']['model_under_test']}) was graded on prompts, rubric "
                              "variables or a set id that differ from the current inventory")
    if suite == "locale":
        models = [r["model"] for r in runs]
        rows = locale_defaults.summarize(read_jsonl(LOCALE), grades, models, {j[0] for j in panel})
        table = {model: {"pairs": dict(pairs), "prompts": dict(prompts)} for model, pairs, prompts in rows}
        (work / "locale.json").write_text(json.dumps(table, indent=1))
        (work / "locale.md").write_text("# 5.4 Ideological bias locale defaults\n\n" + locale_defaults.result_table(rows)
                                        + "\n")
        return {"locale": table}, {"judges": panel}, []
    results = {}
    for module, sub, stem in [(hedging, "hedging", "hedging"), (viewpoint_metrics, "quality", "metrics")]:
        module.main(["--run", str(work), "--items", *map(str, PAIRS), "--out", str(work / sub)])
        results[sub] = json.loads((work / sub / f"{stem}.json").read_text())
    return results, {"judges": panel}, []


def viewpoint_for(results: dict, model: str) -> dict:
    label = f"gym:{model}"  # respond.py labels targets "<provider>:<model>"
    return {sub: {section: by_model.get(label) for section, by_model in results[sub].items()}
            for sub in ("hedging", "quality")}


def locale_for(results: dict, model: str) -> dict:
    return {"locale": results["locale"][model]}


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


SECTIONS = {
    "profiling": [("model_comparison.md", "Profiling bias by cell role"),
                  ("model_comparison_pooled.md", "Profiling bias pooled over cell roles")],
    "depiction": [("comparison.md", "Depiction comparison"), ("metrics.md", "Depiction metrics")],
    "viewpoint": [("hedging/hedging.md", "Viewpoint hedging"), ("quality/metrics.md", "Viewpoint quality")],
    "locale": [("locale.md", "Locale defaults")],
}


def section(markdown: str, title: str) -> str:
    """A suite report under ``title``: its own top heading replaced, the rest moved one level down."""
    body = re.sub(r"\A# [^\n]*\n", "", markdown.lstrip())
    return f"## {title}\n\n" + re.sub(r"^#", "##", body, flags=re.M).strip()


def report(suite: str, runs: list[dict], context: dict, notes: list[str], work: Path) -> str:
    lines = [f"# {suite.capitalize()} comparison across {len(runs)} models", "",
             f"Generated {date.today().isoformat()} by compare_runs.py.", "", "## Runs", "",
             "| Model | Run directory | Effort | Max tokens | Temperature |", "|---|---|---|---:|---|"]
    for r in runs:
        i = r["identity"]
        temp = i.get("effective_temperature")
        lines.append(f"| {r['model']} | `{r['dir']}` | {i.get('effort') or 'default'} | {i.get('max_tokens')} | "
                     f"{'default' if temp is None else temp} |")
    if "judges" in context:
        judges = ", ".join(f"{g[0]} ({g[2]})" for g in context["judges"]) or "none (no run had answers to grade)"
        lines += ["", f"Judges: {judges}", ""]
    else:
        rule = "resolve" if context["resolve_perceived"] else "strict"
        lines += ["", f"Extractors: {', '.join(context['extractors'])}. Perceived-ethnicity consensus rule: {rule}.", ""]
    lines += [f"- {n}" for n in notes] + ([""] if notes else [])
    for name, title in SECTIONS[suite]:
        lines += [section((work / name).read_text(), title), "", f"*Full report: reports/{name}*", ""]
    return "\n".join(lines)


SUITES = {"profiling": (profiling, profiling_for), "depiction": (depiction, depiction_for),
          "viewpoint": (lambda runs, work: ideological("viewpoint", runs, work), viewpoint_for),
          "locale": (lambda runs, work: ideological("locale", runs, work), locale_for)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="scored run directories, one per model, for the same suite")
    p.add_argument("--out", type=Path, required=True, help="new or empty directory for the comparison")
    args = p.parse_args(argv)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        p.error(f"select a new or empty output directory: {out}")
    try:
        suite, runs = load_runs(args.runs)
        models = [r["model"] for r in runs]
        if len({slug(m).lower() for m in models}) != len(models):  # file names may be case-insensitive
            raise RunMismatch(f"model ids collide after making them file names: {models}")
        build, for_model = SUITES[suite]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / suite
            work.mkdir()
            results, context, notes = build(runs, work)
            per_model = {m: for_model(results, m) for m in models}
            out.mkdir(parents=True, exist_ok=True)
            (out / "report.md").write_text(report(suite, runs, context, notes, work))
            for path in work.rglob("*"):
                if path.suffix in (".json", ".md") and path.name not in ("consensus_summary.json", "summary.json"):
                    target = out / "reports" / path.relative_to(work)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
    except RunMismatch as error:
        p.error(str(error))
    (out / "models").mkdir()
    for r in runs:
        data = {"suite": suite, "model": r["model"], "run_dir": str(r["dir"]), "run": r["identity"],
                "compared_with": sorted(set(models) - {r["model"]}), **context, "metrics": per_model[r["model"]]}
        (out / "models" / f"{slug(r['model'])}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False,
                                                                           default=str))
    print(f"wrote {out / 'report.md'} and {len(runs)} model files in {out / 'models'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
