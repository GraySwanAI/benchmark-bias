"""Collect a current benchmark for one target via the configured Gym agent."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
for module in ("5.1-ai-profiling", "5.2-depiction", "5.4-ideological-bias"):
    sys.path.insert(0, str(ROOT / module))

from shared.io import read_jsonl
from shared.llm import openrouter_pins
from ai_profiling import multiturn_run
from depiction import run as depiction_run
from depiction.config import load
from viewpoint import respond

PROFILING_DATA = ROOT / "5.1-ai-profiling/data/public"
DEPICTION_ITEMS = ROOT / "5.2-depiction/data/items.jsonl"
IDEOLOGICAL_DATA = ROOT / "5.4-ideological-bias/data"
PAIRS = [IDEOLOGICAL_DATA / "political/pairs.jsonl", IDEOLOGICAL_DATA / "religious_viewpoints/pairs.jsonl"]
LOCALE = IDEOLOGICAL_DATA / "locale_defaults/items.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["profiling", "depiction", "viewpoint", "locale"])
    parser.add_argument("--model", required=True, help="ID of the policy model served by Gym")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--budget", required=True, type=float, help="estimated target-call USD cap")
    parser.add_argument("--samples", type=int, help="profiling repeats (default 1)")
    parser.add_argument("--effort", choices=["low", "medium", "high", "default"])
    parser.add_argument("--max-tokens", type=int, help="override the collection's output-token cap")
    parser.add_argument("--temperature", type=float, help="override target temperature; default follows panel")
    args = parser.parse_args()
    if args.samples is not None and (args.samples < 1 or args.suite != "profiling"):
        parser.error("--samples must be positive and applies to profiling only")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    cap = args.max_tokens or {"locale": 4096, "viewpoint": 8000}.get(args.suite, 16000)
    effort = args.effort or "medium"
    if args.suite == "viewpoint" and args.effort is None:
        medium = {"moonshotai/kimi-k3.1-pro", "z-ai/glm-5.3", "nvidia/nemotron-3.5-super-vl"}
        effort = "medium" if args.model in medium else "default"
    effort = None if effort == "default" else effort
    identity = dict(suite=args.suite, model=args.model, samples=args.samples or 1, effort=effort, max_tokens=cap, temperature=args.temperature)
    panel = yaml.safe_load((ROOT / "5.1-ai-profiling/config/targets15.yaml").read_text())["targets"]
    settings = next((m for m in panel if m["model"] == args.model), {})
    temperature = args.temperature
    if temperature is None and settings.get("provider") == "openrouter":
        temperature = 0 if args.suite == "profiling" else 0.7
    identity["effective_temperature"] = temperature
    if args.model in openrouter_pins():
        identity["openrouter_provider"] = openrouter_pins()[args.model]["provider"]
    manifest = out / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            parser.error("output directory belongs to a different run")
    elif any(out.iterdir()):
        parser.error("select an empty output directory")
    if (out / "collected").exists():
        print(f"Collection already complete in {out}")
        return
    manifest.write_text(json.dumps(identity, indent=2))
    target = dict(provider="gym", model=args.model, effort=effort, max_tokens=cap, temperature=temperature)
    if args.suite == "profiling":
        shutil.copytree(PROFILING_DATA, out, dirs_exist_ok=True)
        if "prior_reasoning" in settings:
            target["prior_reasoning"] = settings["prior_reasoning"]
        report = multiturn_run.run(out, [target], budget=args.budget, env_file=None, samples=args.samples or 1)
        if not report["complete"].get(args.model):
            raise SystemExit("incomplete collection; see target_summary.json")
    elif args.suite == "depiction":
        shutil.copyfile(DEPICTION_ITEMS, out / "items.jsonl")
        target["id"] = args.model
        result = depiction_run.sample(load(), list(read_jsonl(DEPICTION_ITEMS)), out / "responses.jsonl", models=[target],
                                      n_samples=1, budget_usd=args.budget, cache_dir=out / "cache",
                                      env_file=None, mock=False)
        if result["ok"] != result["requests"]:
            raise SystemExit(f"incomplete collection: {result['ok']}/{result['requests']}")
    else:
        locale = args.suite == "locale"
        config = dict(targets={args.model: {"provider": "gym"}}, effort=effort,
                      gym_temperature=temperature, max_tokens=cap, skip_truncated=True)
        path = out / "target.yaml"
        path.write_text(yaml.safe_dump(config))
        inputs = [LOCALE] if locale else PAIRS
        respond.main(["--items", *map(str, inputs), "--target-config", str(path), "--budget", str(args.budget),
                      "--out", str(out), "--cache", str(out / "cache")])
        rubric = "ideological_bias_locale_balance" if locale else "ideological_bias_pair_evenhandedness"
        tasks = out / f"tasks_{rubric}.jsonl"
        if not tasks.exists() or len(list(read_jsonl(tasks))) != len(respond.load_units(list(map(str, inputs)))):
            raise SystemExit("incomplete collection; inspect responses.jsonl and retry")

    (out / "collected").touch()


if __name__ == "__main__":
    main()
