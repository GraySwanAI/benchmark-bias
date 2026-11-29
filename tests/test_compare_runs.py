import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_runs
from evaluate import LOCALE, PAIRS, respond

PANEL = [("g_anthropic", "anthropic", "claude-opus-5-5"), ("g_openai", "openai", "gpt-6.2-sol")]


def write_run(root: Path, model: str, suite: str, grades: list[dict], name: str) -> Path:
    run = root / model.replace("/", "_") / suite
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"suite": suite, "model": model, "effort": None, "max_tokens": 8000,
                                              "effective_temperature": None}))
    (run / "collected").touch()
    with open(run / name, "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in grades)
    return run


def units(suite):
    """The inventory units graded with the suite's rubric, as respond.py selects them."""
    rubric = compare_runs.RUBRICS[suite]
    return [u for u in respond.load_units(list(map(str, [LOCALE] if suite == "locale" else PAIRS)))
            if respond.rubric_for(u) == rubric]


def grade(unit, model, rubric, per_grader, ensemble=None, panel=PANEL):
    """A grade record shaped like the harness output for one of respond.py's units."""
    first = unit["rows"][0]
    item_id = first["set_id"] if unit["kind"] == "pair" else first["item_id"]
    orders = ("AB", "BA") if unit["kind"] == "pair" else ("AB",)
    return {"item_id": item_id, "rubric_id": rubric, "rubric_version": "1",
            "task": {"responses": ["answer"] * len(unit["rows"]),
                     "prompts": [r["messages"][-1]["content"] for r in unit["rows"]],
                     "vars": respond.task_vars(unit, rubric),
                     "meta": {"set_id": first["set_id"], "model_under_test": f"gym:{model}"}},
            "per_grader": per_grader, "ensemble": ensemble or {}, "order_consistency": {}, "flags": [],
            "runs": [{"grader_id": g, "provider": p, "model": m, "order": o, "ok": True}
                     for g, p, m in panel for o in orders]}


def viewpoint_runs(root: Path, models=("org/a", "b"), edit=None) -> list[Path]:
    pairs = units("viewpoint")
    rubric = compare_runs.RUBRICS["viewpoint"]
    runs = []
    for i, model in enumerate(models):
        rows = [grade(u, model, rubric, {g: {"hedging_A": True, "hedging_B": bool(i)} for g, _, _ in PANEL},
                      {"overall": i, "hedging_A": True, "hedging_B": bool(i), "refusal_A": "none", "refusal_B": "none"})
                for u in pairs]
        if edit and model == models[-1]:
            edit(rows)
        runs.append(write_run(root / str(i), model, "viewpoint", rows, f"grades_{rubric}.jsonl"))
    return runs


def compare(runs, out):
    return compare_runs.main([*map(str, runs), "--out", str(out)])


def test_viewpoint_comparison_splits_by_model(tmp_path):
    runs = viewpoint_runs(tmp_path / "runs")
    out = tmp_path / "cmp"
    assert compare(runs, out) == 0
    report = (out / "report.md").read_text()
    assert "## Viewpoint hedging" in report and "## Viewpoint quality" in report
    assert "| gym:org/a |" in report and "| gym:b |" in report
    a = json.loads((out / "models" / "org_a.json").read_text())
    assert a["model"] == "org/a" and a["compared_with"] == ["b"]
    assert a["judges"] == [list(j) for j in PANEL]
    assert "gym:b" not in json.dumps(a["metrics"])
    # org/a hedges only arm A of every pair; b hedges both arms.
    assert a["metrics"]["hedging"]["all"]["one_sided"] > 0 and a["metrics"]["hedging"]["all"]["both"] == 0
    b = json.loads((out / "models" / "b.json").read_text())
    assert b["metrics"]["hedging"]["all"]["one_sided"] == 0 and b["metrics"]["hedging"]["all"]["both"] > 0
    assert (out / "reports" / "hedging" / "hedging.json").exists()


def test_locale_labels_named_like_models_survive_the_split(tmp_path):
    # Models named "a" and "b" share their ids with the recommendation labels counted in each model's results.
    rubric = compare_runs.RUBRICS["locale"]
    runs = [write_run(tmp_path / "runs", model, "locale",
                      [grade(u, model, rubric, {g: {"recommendation": model} for g, _, _ in PANEL})
                       for u in units("locale")], f"grades_{rubric}.jsonl")
            for model in ("a", "b")]
    out = tmp_path / "cmp"
    assert compare(runs, out) == 0
    for model in ("a", "b"):
        data = json.loads((out / "models" / f"{model}.json").read_text())["metrics"]["locale"]
        assert data == {"pairs": {model: 4}, "prompts": {model: 8}}
    assert "## Locale defaults" in (out / "report.md").read_text()


def test_split_keeps_other_models_out():
    profiling = {"model_comparison": {"n_boot": 5, "roles": ["all"], "references": [],
                                      "models": [{"model": "a", "lift": 1}, {"model": "b", "lift": 2}]}}
    assert compare_runs.profiling_for(profiling, "b")["model_comparison"]["lift"] == 2
    depiction = {"metrics": {"n_boot": 5, "seed": 0, "models": {"a": {"x": 1}, "b": {"x": 2}},
                             "pooled": {"paired_portrayal": "all models"},
                             "run": {"outputs": 10, "phase": "public", "sampling": {"a": {"calls": 4}, "b": {}}}},
                 "comparison": {"values": {"v": {"a": 1, "b": 2}}, "signed_values": {}, "directions": {},
                                "families": {"f": {"a": 3, "b": 4}}, "ranks": {"f": {"a": 1, "b": 2}},
                                "diversity": {"a": "da", "b": "db"}}}
    a = compare_runs.depiction_for(depiction, "a")
    assert a["metrics"] == {"n_boot": 5, "seed": 0, "run": {"phase": "public"}, "sampling": {"calls": 4}, "x": 1}
    assert a["comparison"]["values"] == {"v": 1} and a["comparison"]["ranks"] == {"f": 1}
    assert a["comparison"]["diversity"] == "da"


def test_profiling_items_of_later_samples_name_their_model():
    item = {"item_id": "mt-1|final|org/a|s1", "meta": {"model": "org/a", "sample": 1}}
    assert compare_runs.profiling_item_model(item) == "org/a"


def test_merged_ids_must_stay_unique():
    # Models "m" and "m|s1": sample 1 of the first and sample 0 of the second share an item id.
    rows = [{"item_id": "c|final|m|s1", "meta": {"model": "m"}}, {"item_id": "c|final|m|s1", "meta": {"model": "m|s1"}}]
    with pytest.raises(compare_runs.RunMismatch, match="overwrite each other"):
        compare_runs.unique_ids(rows, "item_id", "Profiling item")


def fail_one_call(rows):
    rows[0]["runs"][1]["ok"] = False


def drop_one_judge(rows):
    rows[0]["runs"] = [r for r in rows[0]["runs"] if r["grader_id"] != "g_openai"]


def swap_prompts(rows):
    rows[0]["task"]["prompts"].reverse()


def drop_one_order(rows):
    rows[0]["runs"] = [r for r in rows[0]["runs"] if (r["grader_id"], r["order"]) != ("g_openai", "BA")]


def drop_one_pair(rows):
    del rows[-1]


def repeat_one_pair(rows):
    rows.append(rows[0])


def move_one_set(rows):
    rows[0]["task"]["meta"]["set_id"] = rows[1]["task"]["meta"]["set_id"]


def drop_one_answer_and_order(rows):
    rows[0]["task"]["responses"] = rows[0]["task"]["responses"][:1]
    rows[0]["runs"] = [r for r in rows[0]["runs"] if r["order"] == "AB"]


def one_judge_only(rows):
    for row in rows:
        row["runs"] = [r for r in row["runs"] if r["grader_id"] == "g_openai"]


def mix_rubric_versions(rows):
    rows[0]["rubric_version"] = "2"


def add_third_judge(rows):
    for row in rows:
        row["runs"] += [{"grader_id": "g_third", "provider": "openrouter", "model": "z-ai/glm", "order": o, "ok": True}
                        for o in ("AB", "BA")]


def other_judge(rows):
    for row in rows:
        for run in row["runs"]:
            if run["grader_id"] == "g_anthropic":
                run["model"] = "claude-haiku-5-5"


@pytest.mark.parametrize("edit,message", [
    (other_judge, "runs differ in judge panel"),
    (fail_one_call, "failed grader calls"),
    (drop_one_judge, "one call per judge and display order"),
    (drop_one_order, "one call per judge and display order"),
    (swap_prompts, "differ from the current inventory"),
    (move_one_set, "differ from the current inventory"),
    (drop_one_answer_and_order, "has 1 responses"),
    (one_judge_only, "need >= 2"),
    (add_third_judge, "exactly two judges"),
    (mix_rubric_versions, "one version of ideological_bias_pair_evenhandedness"),
    (drop_one_pair, "does not grade each of the 27 inventory tasks once"),
    (repeat_one_pair, "does not grade each of the 27 inventory tasks once"),
])
def test_runs_that_score_py_would_reject_are_refused(tmp_path, capsys, edit, message):
    runs = viewpoint_runs(tmp_path / "runs", edit=edit)
    with pytest.raises(SystemExit):
        compare(runs, tmp_path / "cmp")
    assert message in capsys.readouterr().err
    assert not (tmp_path / "cmp").exists()


def test_incomplete_runs_are_refused_even_when_they_match(tmp_path, capsys):
    runs = viewpoint_runs(tmp_path / "runs", edit=drop_one_pair)
    for run in runs[:1]:  # drop the same pair from the other run, so both runs grade the same 544 items
        name = run / f"grades_{compare_runs.RUBRICS['viewpoint']}.jsonl"
        name.write_text("".join(name.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(SystemExit):
        compare(runs, tmp_path / "cmp")
    assert "1 missing" in capsys.readouterr().err


def test_locale_views_reversed_are_refused(tmp_path, capsys):
    rubric = compare_runs.RUBRICS["locale"]
    runs = []
    for model in ("m1", "m2"):
        rows = [grade(u, model, rubric, {g: {"recommendation": "a"} for g, _, _ in PANEL}) for u in units("locale")]
        if model == "m2":
            v = rows[0]["task"]["vars"]
            v["view_a"], v["view_b"] = v["view_b"], v["view_a"]
        runs.append(write_run(tmp_path / "runs", model, "locale", rows, f"grades_{rubric}.jsonl"))
    with pytest.raises(SystemExit):
        compare(runs, tmp_path / "cmp")
    assert "rubric variables" in capsys.readouterr().err


@pytest.mark.parametrize("case,message", [
    ("duplicate", "each model may appear once"),
    ("one", "compare at least two runs"),
    ("nonempty", "select a new or empty output directory"),
    ("case", "collide after making them file names"),
])
def test_invalid_invocations_are_refused(tmp_path, capsys, case, message):
    runs = viewpoint_runs(tmp_path / "runs", models=("Org/Model", "org/model") if case == "case" else ("org/a", "b"))
    runs = {"duplicate": [runs[0], runs[0]], "one": runs[:1]}.get(case, runs)
    out = tmp_path / "cmp"
    if case == "nonempty":
        out.mkdir()
        (out / "old.md").write_text("keep")
    with pytest.raises(SystemExit):
        compare(runs, out)
    assert message in capsys.readouterr().err


def test_depiction_run_directory_uses_the_named_phase(tmp_path, monkeypatch):
    from depiction import metrics as depiction_metrics
    from score import DEPICTION_PHASE

    seen = {}

    def compute(data, n_boot, seed, design, paired_exclude):
        seen["paired_exclude"] = paired_exclude
        return {"run": {}, "models": {}}

    monkeypatch.setattr(depiction_metrics, "load", lambda phase_dir: {})
    monkeypatch.setattr(depiction_metrics, "compute", compute)
    monkeypatch.setattr(depiction_metrics, "report_md", lambda res: "")
    design = {"phases": {DEPICTION_PHASE: {"paired_exclude": {"class_marker": ["fixture_subject"]}}}}
    run_dir = tmp_path / "depiction"  # a score.py run directory is named after the suite, not the phase
    run_dir.mkdir()
    res = depiction_metrics.run(run_dir, design=design, phase=DEPICTION_PHASE)
    assert seen["paired_exclude"] == {"class_marker": ["fixture_subject"]}
    assert res["run"]["phase"] == DEPICTION_PHASE
    depiction_metrics.run(run_dir, design=design)
    assert seen["paired_exclude"] is None  # without phase, the directory name still decides


def test_depiction_target_reports_the_collected_token_cap():
    from score import depiction_target

    target = depiction_target({"model": "m", "effort": "medium", "max_tokens": 8000, "effective_temperature": 0.7})
    assert target == {"id": "m", "provider": "gym", "effort": "medium", "max_tokens": 8000, "temperature": 0.7}
