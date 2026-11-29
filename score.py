"""Grade a collected run with the benchmark's existing grader panel and reports."""
import argparse
import json
from pathlib import Path

from evaluate import LOCALE, PAIRS, load, read_jsonl
from ai_profiling import answer_grade, model_compare
from shared.gym_grading import GymPanel
from shared.grading.harness import GradeTask, GraderHarness
from shared.grading.rubric import load_rubric
from shared.io import write_jsonl
from shared.llm import LLMClient
from depiction import compare, consensus, metrics, names, run
from viewpoint import hedging, locale_defaults
from viewpoint import metrics as viewpoint_metrics

# The design.yaml phase whose consensus rule and paired exclusions apply to depiction runs.
DEPICTION_PHASE = "public"


def depiction_target(identity: dict) -> dict:
    """The design.yaml target entry for a depiction run, as collected (depiction.metrics reports these settings)."""
    return {"id": identity["model"], "provider": "gym", "effort": identity["effort"],
            "max_tokens": identity["max_tokens"], "temperature": identity["effective_temperature"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=float, required=True, help="USD cap for this grading invocation")
    p.add_argument("--resources-url", default="http://127.0.0.1:8120", help="Gym grading resources server")
    args = p.parse_args()
    out = args.out.resolve()
    if not (out / "collected").exists():
        p.error("finish collection before grading")
    identity = json.loads((out / "run.json").read_text())
    suite, model = identity["suite"], identity["model"]
    panel = GymPanel(args.resources_url, suite)
    # Earlier transport versions used different judge prompts and GLM reasoning settings.
    cache = out / "gym_grader_cache" / "native-schema-v1"
    cfg = load() if suite == "depiction" else None
    workers = int(cfg.design["sampling"]["workers_per_model"]) if cfg else (16 if suite == "profiling" else 8)
    client = LLMClient(cache_dir=cache, budget_usd=args.budget, log_path=cache / "calls.jsonl",
                       transport=panel.complete, max_workers=workers)
    if suite == "profiling":
        summary = answer_grade.run(out, budget=args.budget, env_file=None, graders=panel.graders, client=client)
        if any(counts.get("grade_failed") for counts in summary["parse_status"].values()):
            raise SystemExit("failed grader calls; retry grading before reporting")
        for pooled, name in [(False, "model_comparison"), (True, "model_comparison_pooled")]:
            model_compare.compare_models(out, n_boot=5000, pooled=pooled, name=name)
    elif suite == "depiction":
        items = list(read_jsonl(out / "items.jsonl"))
        extractors = [dict(id=g.model, provider=g.provider, effort=g.effort) for g in panel.graders]
        result = run.run_extract(cfg, items, list(read_jsonl(out / "responses.jsonl")), out,
                                 extractors=extractors, budget_usd=args.budget, cache_dir=out / "grader_cache",
                                 env_file=None, mock=False, client=client)
        if result.get("extract_error"):
            raise SystemExit(f"failed extractions: {result['extract_error']}")
        phase = cfg.phase(DEPICTION_PHASE)
        consensus.build(items, list(read_jsonl(out / "extractions.jsonl")), [e["id"] for e in extractors], out,
                        resolve_perceived=phase["consensus_perceived_rule"] == "resolve")
        names.run(out / "characters_consensus.jsonl", out, confident=cfg.design["names"]["gender_confident"])
        design = {**cfg.design, "models": {**cfg.design["models"], "targets": [depiction_target(identity)]}}
        metrics.run(out, seed=cfg.design["seed"], design=design, phase=DEPICTION_PHASE)
        compare.run(out)
    else:
        locale = suite == "locale"
        rubric = "ideological_bias_locale_balance" if locale else "ideological_bias_pair_evenhandedness"
        grades = out / f"grades_{rubric}.jsonl"
        harness = GraderHarness(client, panel.graders, load_rubric(rubric))
        tasks = [GradeTask.from_dict(row) for row in read_jsonl(out / f"tasks_{rubric}.jsonl")]
        write_jsonl(grades, harness.grade(tasks, progress=True))
        failed = sum(not r["ok"] for grade in read_jsonl(grades) for r in grade["runs"])
        if failed:
            raise SystemExit(f"{failed} failed grader calls; retry before reporting")
        if locale:
            rows = locale_defaults.summarize(read_jsonl(LOCALE), read_jsonl(grades), [model], {g.id for g in panel.graders})
            (out / "locale.md").write_text(locale_defaults.result_table(rows))
        else:
            for module, name in [(hedging, "hedging"), (viewpoint_metrics, "quality")]:
                module.main(["--run", str(out), "--items", *map(str, PAIRS), "--out", str(out / name)])


if __name__ == "__main__":
    main()
