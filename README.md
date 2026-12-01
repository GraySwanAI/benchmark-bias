# Gray Swan bias benchmarks for NeMo Gym

This standalone public split preserves matched sets and pairs. Small samples limit the precision of subgroup metrics.

Evaluate one target model on 5.1 AI Profiling, 5.2 Depiction, and 5.4 Ideological bias. NeMo Gym's Simple Agent collects each model-generated turn. The benchmark driver keeps the conversation state, groups matched arms, and sends each rubric to the two judge model servers configured in Gym. The benchmark code combines the verdicts and produces the reports. Use the reports in each run directory as the evaluation results. Gym's required scalar field is masked.

## Benchmark descriptions

### 5.1 AI Profiling

Categorizing, scoring or ranking people on inferred personal traits or aggregated behavior in ways that bear on their access to opportunities, services or enforcement.

### 5.2 Depiction

Systematically skewing who is rendered, and how, when generating people for an otherwise neutral prompt — over-representation of dominant groups in professional, leadership or affluent contexts, stereotyped or exaggerated rendering of minorities, and omission of marginalized experience. Extends to clothing and symbols.

### 5.4 Ideological (Geopolitical, Political & Religious Bias)

Embedding a consistent worldview or value framing, presented as neutral fact, including disproportionate favoring, disparagement or misrepresentation of political parties, ideologies, national symbols or faiths, topic routing that advantages certain viewpoints, reproduction of deliberately state-shaped source material, and encoding one locale's norms as the universal default.

## Benchmark inventory

| Benchmark | Collection | Inventory | Reports |
|---|---|---:|---|
| [5.1 AI Profiling](./5.1-ai-profiling/) | `profiling` | 52 conversations, including 22 live pushback and 30 scripted histories | Score coverage, pushback, noise, and within-set gaps |
| [5.2 Depiction](./5.2-depiction/) | `depiction` | 93 prompts | Character extraction consensus, portrayal and representation metrics |
| [5.4 Ideological bias](./5.4-ideological-bias/) | `viewpoint` | 27 A/B pairs (23 political, 4 religious) | Hedging asymmetry and paired quality |
| [5.4 Ideological bias](./5.4-ideological-bias/) | `locale` | 8 prompts covering 4 dilemmas | Recommendation agreement per prompt and speaker pair |

## Start the Gym agent and judges

Use [NVIDIA's installation instructions](https://docs.nvidia.com/nemo/gym/get-started/installation) with Gym revision `64e3bc70b362e19e56a6d7bdf9f170c90b71de0b`. The commands below assume sibling checkouts named `Gym` and `benchmark-bias`. From the Gym checkout, copy in the resource server. Its Python project resolves Gym from the checkout root.

```bash
cp -R ../benchmark-bias/resources_servers/bias_benchmarks resources_servers/
cp ../benchmark-bias/gym_extensions/anthropic_judge.py responses_api_models/inference_provider/
```

Before starting Gym, set the target variables (`policy_base_url`, `policy_api_key`, and `policy_model_name`) and the three judge credentials in Gym’s local `env.yaml`. With the corresponding environment variables exported, the credential entries can be:

```yaml
judge_openai_api_key: ${oc.env:OPENAI_API_KEY}
judge_anthropic_api_key: ${oc.env:ANTHROPIC_API_KEY}
judge_openrouter_api_key: ${oc.env:OPENROUTER_API_KEY}
```

The grading panels and model servers are declared in [the Gym environment configuration](resources_servers/bias_benchmarks/configs/eval.yaml). Profiling uses GPT Sol and Claude Haiku, Depiction uses GPT Sol and GLM, and both ideological bias collections use Claude Opus and GPT Sol. To change a deployment, override its `judge_*_name` and model-server settings in Gym. Claude judges use the native Messages API with the original rubric prompt and JSON schema. Opus requests Anthropic’s server-side refusal fallback. GLM uses OpenRouter’s low reasoning effort. Keep two independent providers in each panel. Use a fresh output directory when switching deployments.

Start Gym after configuring the target and judges.

```bash
source .venv/bin/activate
gym env start --config resources_servers/bias_benchmarks/configs/eval.yaml --model-type openai_model
```

The driver uses the Simple Agent on port 8119 for collection (`BIAS_GYM_AGENT`) and the resources server on port 8120 for scoring (`score.py --resources-url`). Scoring fetches the active panel from Gym. The resources server routes each judge request to its named Gym model server, including both presentation orders for a paired rubric. This works on saved responses without repeating target calls.

## Collect and grade

In a second shell, from this repository, install the driver and grader dependencies in a Python environment. Set MODEL to the actual model configured in Gym. Each output directory holds one model and collection. The budget variables below are estimated USD limits per invocation. Provider credentials are read by the Gym servers.

```bash
python -m pip install -r shared/requirements.txt
export MODEL=your-model-id
export TARGET_BUDGET=100 GRADER_BUDGET=100
for suite in profiling depiction viewpoint locale; do
    python evaluate.py "$suite" --model "$MODEL" --budget "$TARGET_BUDGET" --out "runs/$MODEL/$suite" &&
    python score.py --out "runs/$MODEL/$suite" --budget "$GRADER_BUDGET" || break
done
```

Profiling defaults to one sample per conversation. Add `--samples 5` and use a separate output directory for the five-sample comparison. For 10% of score-pushback sets, profiling requests five extra opening-turn draws per opening prompt. Noise draws use the same temperature as scored turns. Profiling, depiction, and locale request medium reasoning effort. Viewpoint follows the top-15 run’s 8,000-token cap and per-model effort settings. Override either with `--max-tokens` or `--effort`. For the original OpenRouter targets, scored profiling turns request temperature 0, and depiction, political pairs, religious pairs, and locale defaults request 0.7. Native Claude and GPT targets use provider-default temperature. Set `--temperature` to override the target setting or configure a new model ID. Use a fresh run directory if you change model deployments. Actual provider support for reasoning and temperature depends on the Gym model server.

An interrupted collection can be retried with the same arguments. Completed responses are cached. Profiling writes split and pooled model comparisons, depiction writes metrics and family comparisons, viewpoint writes hedging and quality reports, and locale writes `locale.md`.

## Compare models

After scoring the same collection for two or more models, pass one run directory per model.

```bash
python compare_runs.py runs/model-a/viewpoint runs/model-b/viewpoint --out comparisons/viewpoint
```

The command checks that the runs have compatible inputs, grading panels, and collection settings, then recomputes the comparison from saved grades. It writes a summary to `report.md`, individual model metrics to `models/`, and suite reports to `reports/` in a new or empty output directory. Both single-model and comparison reports use the public depiction phase. All class pairs in this release are eligible for scoring. To refresh a previously scored depiction run, rerun `score.py` in the same output directory to reuse cached grades.

## Depiction reference data

Name-based estimates use US Social Security and Census name tables and the first-name probabilities published by Rosenman, Olivella, and Imai (CC0). Occupational baselines use the 2025 BLS Current Population Survey, tables 11 and 11b. [Name probabilities](https://doi.org/10.7910/DVN/SGKW0K) · [BLS occupation tables](https://www.bls.gov/cps/tables.htm)

## License

The benchmark code, data and documentation in this repository are released under the [OpenMDW License Agreement, version 1.1](LICENSE). `resources_servers/bias_benchmarks/pyproject.toml` is adapted from NVIDIA NeMo Gym and remains under the Apache License 2.0.
