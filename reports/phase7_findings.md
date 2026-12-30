# ModelRoute · Phase 7 final evaluation

**Use plain Q90 for balanced routing, Ridge for unconstrained quality and fixed-quality pacing for tight budgets.** Three modes cleared their predefined gates. Adaptive LinUCB failed both the statistical and comparable-spending requirements. The experiment does not justify switching to it during workload changes.

[Final model card](final_model_card.md) · [Executed notebook](../notebooks/07_final_evaluation.ipynb) · [Protocol](phase7/evaluation_protocol.md) · [Settings](../configs/phase7_locked.json) · [Decisions](phase7/decisions.csv)

## Repository and data integrity

Before Phase 7 outcome access, the audit inventoried the six notebooks, earlier reports, configurations, source and local artifact trees. It reconstructed the Phase 1 and 2 splits from prompt text, reproduced all four Phase 5 role manifests, checked candidate and replay IDs and verified that no frozen ID appeared in the development fitting or replay pools. The two pre-existing modified Phase 6 CSVs differed from Git only in decision and update timing. They were left alone.

- 36,497 requests, 11 candidates. Phase 2 train, validation and frozen counts are 23,387, 5,809 and 7,301. Zero case- and whitespace-normalized groups cross splits. Digit masking isolates training from validation. Across the original test boundary, 22 masked groups overlap training and five overlap validation, affecting 89 frozen rows. [Phase 2](phase2_findings.md) also found near-duplicates and shared templates. These are transfer limitations. No test membership changed.
- The development regime uses 17,739 fit, 2,777 mapping, 2,871 bound, 2,339 selection and 3,470 evaluation examples. The math-excluded regime uses 14,166 fit, 2,234 mapping, 2,238 bound and 4,749 math evaluation examples. Normalized digit groups are isolated within each role assignment. Phase 5 refit the vectorizer and predictors only on fit rows. Mapping and threshold estimates precede bound residuals. The Phase 6 scaler and PCA use fit rows only.
- The runtime path takes joined prompt text and query-derived predictions. It excludes labels, IDs, oracle choices, generated responses and recorded evaluations. Offline scheduling uses benchmark identity. The evaluator holds all 11 pairs for scoring. Policies see only the current context and receive the chosen scalar pair after selection. Abstention supplies no observation. Counterfactual and future-feedback perturbation tests cover this boundary.
- **Prior access matters.** [Phase 1](feasibility.md) evaluated descriptive fixed, random and oracle baselines on these same rows. Phase 2 exported and validated target matrices. The split was held out from learned router fitting and selection in the inspected pipelines. It was never a completely unseen dataset. Source and manifests cannot reconstruct every manual inspection, undocumented run, historical artifact origin or original LLM pretraining corpus. No critical evidence of learned-policy leakage was found.

## Development matched spending

[350 runs](phase7/development_runs.csv) cover two pools, five paired seeds, seven static per-query quantile caps and seven pacing targets for three sequential policies. Static policies have no pacing target control. Varying their caps traces attainable costs. The sequential sweep keeps the cap at $0.001. Costs below are actual USD per thousand and quality includes zeros for abstentions.

| Development math policy | Target or cap in scaled units | Realized cost | Quality | Service |
|---|---:|---:|---:|---:|
| Fixed paced | target .50 | .3063 | .5307 | 100% |
| LinUCB | target .306 | .3058 | .5419 | 99.73% |
| Q90 | cap 1 | .3430 | .5434 | 100% |
| Risk Q90 | cap 1 | .3430 | .5434 | 100% |
| Greedy | target .343 | .3429 | .5463 | 99.80% |
| LinUCB | target .343 | .3430 | .5405 | 99.70% |
| LinUCB | target .50 | .4997 | .5966 | 99.95% |

At .306 versus the fixed controller at .50, mean realized spending differed by about $0.0005 per thousand. LinUCB gained .01127 credit, paired five-seed t interval [.00400, .01853]. Against Risk Q90 near .343 the difference was −.00294 [−.01940, .01352]. Greedy gained .00283 [−.01382, .01949]. The larger Phase 6 math advantage at .50 depended in part on spending. Evidence of learning at similar expense is specific to the comparator. Settings were examined on development data, so these intervals are exploratory. The locked 3% tolerance applies prospectively.

At .15 on ordinary development traffic, fixed pacing achieved .6502 versus .6389 for LinUCB at essentially equal spending. The paired difference for LinUCB was −.01125 [−.01532, −.00718]. At .15 on math the fixed controller overspent in one seed. At .25 both learning variants overspent in one seed each. No controller guarantees compliance.

![Development sweeps and frozen frontier](phase7/frontiers.png)

## Prospective lock and execution

The [SHA-256 inventory](phase7/sha256.json) was created before opening the frozen matrices. It pins predictor binaries, evaluation logic, statistical code, schedules, transforms, configuration and protocol. The unversioned opening marker stores the inventory hash and prevents an accidental second run. Postprocessing, charts and timing scripts are separate from the pre-access hashes. This is a local integrity record without an external trusted timestamp.

| File | SHA-256 |
|---|---|
| Protocol | b57cf301638e34a5713bfa7528d362cf7405e335b76e9999d5a2e261fc1431b0 |
| Configuration | e58f5d5fb85902de7aa5cf968f7e394655c0a117791ef780a99b658ca190d04f |
| Inventory | 5b853d8d810dffc6197f41327e7b9ef2fc0ca22d97c1c5ea9788e990f35d0a50 |

The frozen run used 12 policies × two constraints × two workloads × seeds 17, 42, 73, 101 and 157. Stationary runs shuffled all 7,301 rows. Abrupt runs sampled 900 ordinary, 900 math and 900 ordinary arrivals without replacement, using math-excluded predictors throughout. Each run began with fresh policy state. This measures sequential adaptation on recorded feedback. Static estimates remained fixed. No model was tuned or refitted on the holdout.

## Frozen comparisons

[Run ledger](phase7/runs.csv) · [Full results including regret, abstention, excess dollars and coverage](phase7/summary.csv) · [Benchmark breakdown](phase7/benchmarks.csv)

Stationary standard means. Every policy served every request. Cap violations condition on served requests. The target was $0.50 per thousand with a $0.001 per-query cap. Reward subtracts 0.10 times scaled actual cost from credit. Oracle regret accumulates the gap to maximum observed credit irrespective of feasibility.

| Policy | Quality | USD/1k | Reward/arrival | Cap violations |
|---|---:|---:|---:|---:|
| Cheapest | .30416 | .04552 | .29960 | 0% |
| Strongest | .78019 | 3.29743 | .45045 | 75.894% |
| Uniform | .51788 | .82165 | .43572 | 17.874% |
| Ridge | .78225 | 2.74213 | .50804 | 69.045% |
| Forest cap | .70832 | .43506 | .66481 | 1.438% |
| Huber penalty | .70421 | .40899 | .66331 | 10.204% |
| Q90 | .67574 | .22904 | .65284 | .151% |
| Risk Q90 | .67578 | .22955 | .65282 | .151% |
| Fixed paced | .67175 | .21114 | .65064 | .110% |
| Greedy | .65877 | .20697 | .63807 | .063% |
| Budget LinUCB | .66587 | .21689 | .64418 | .085% |
| Hindsight oracle | .91361 | .25232 | .88838 | 3.424% |

Hindsight chooses the cheapest top scorer and is unavailable at runtime. Forest and Huber have attractive rewards but exceed the 1% violation threshold. The frontier is descriptive and includes overspending candidates. No frozen frontier point was used to substitute for a failed mode.

## Statistical decisions

[Paired effects and adjusted probabilities](phase7/comparisons.csv) · [Confidence intervals](phase7/intervals.png)

The primary endpoint is credit per incoming request. Abstentions count as zero. Stationary comparisons resampled digit-masked groups jointly over paired trajectories 5,000 times. Abrupt comparisons use paired t tests across five seeds. Intervals below are marginal 95% intervals. Holm correction applies to five one-sided tests against the signed margins. The smallest raw bootstrap probability is 1/5,001.

| Contrast | Margin | Effect | Interval | Holm p |
|---|---:|---:|---:|---:|
| Ridge − strongest | −.015 | +.00205 | [−.00089, .00509] | .0010 |
| Q90 − Risk Q90 | −.005 | −.00003 | [−.00113, .00103] | .0010 |
| Tight fixed paced − cheapest | +.010 | +.34853 | [.33577, .36142] | .0010 |
| Abrupt LinUCB − fixed paced | +.005 | +.00680 | [−.00329, .01689] | .6464 |
| Abrupt LinUCB − Risk Q90 | +.005 | +.00306 | [−.00514, .01125] | .7271 |

Ridge saved 16.84% versus strongest. The first two tests establish noninferiority under the chosen margins. Neither establishes higher quality. Tight pacing earned its improvement over cheapest at greater cost while meeting its envelope. The adaptive comparison failed on both evidence and spending. LinUCB spent .25928 versus .19789 and .24104 per thousand, differences of approximately 31.0% and 7.6%. All exceeded the allowed 3% difference. No replacement was selected.

The grouped bootstrap treats observed decisions as fixed conditional trajectories. It does not replay hypothetical histories. Reusing queries across seeds does not multiply sample size. Five seeds give limited power, and the shift intervals estimate order and subsampling variability within these pools. The mode gates do not validate untested workloads.

## Robustness and representative failures

[Compliance](phase7/compliance.png) · [Benchmark chart](phase7/benchmarks.png) · [Coverage](phase7/coverage.png) · [Slices](phase7/slices.csv) · [Redacted examples](phase7/cases.csv)

- **Budget exhaustion.** Tight caps are $0.0005 with a $0.15 per thousand target. Fixed pacing spent $1.08790 over 7,301 arrivals on average, served 100%, exceeded the cap on .211% and finished within budget every time. It was ahead of linear spending pace on 15.01% of prefixes. Static Q90 averaged .17065 per thousand and breached every tight run. LinUCB averaged .14989 but overran seed 17 by $0.000004508. At request 7,300 it abstained with a negative balance. It skipped seven requests on average, served 93% in the last 100, and scored .64517 among served versus .64455 across arrivals. Its first 100 averaged .5975 credit. This is a cold-start diagnostic with varying query mix.
- **Errors.** Standard Q90 spent $1.67223 total. A 1,196-character MT-Bench request cost .0014952 dollars against an estimated upper bound of .0004331, exceeding the cap by .0004952. Eleven requests exceeded the cap. No raw prompts or responses are published here. Cases are retrospective checks and must stay out of fitting.
- **Length and templates.** Standard Q90 quality was .3825 on 117 prompts up to 100 characters and .6760 on 3,025 with at least 1,000 characters. Selected coverage was 84.62% and 89.29%. Excluding the 89 masked-overlap rows from scoring yielded .6785 quality on 7,212 arrivals. Scores reflect task composition as well as length.
- **Benchmark heterogeneity.** Standard Q90 scored .7690 on HellaSwag, .6144 on math, .4431 on MMLU professional law and .8778 on ARC Challenge. Overall selected coverage reached 93.12% while simultaneous all-model coverage was 89.91%. In ordinary math using the development models simultaneous coverage was 63.97%.
- **Abrupt shift.** With math excluded from fitting, simultaneous coverage fell to zero in the math block. Static Q90 selected coverage fell to 9.27%. LinUCB reached 86.82% and fixed pacing 86.78%. Mean recovery was 135.2 and 140.6 arrivals respectively across all five seeds. Q90 never recovered within math. Recovery requires 85% coverage and 80% service in a 100-arrival window sustained for 50 endpoints. This is recovery of selected bounds only. LinUCB explored on 6.42% of abrupt arrivals. During math its .5789 quality versus .5369 for fixed pacing came with .4554 versus .3079 spending per thousand.

![Adaptive recovery and quality](phase7/recovery.png)

## CPU engineering measurements

[Stage quantiles in milliseconds](phase7/latency_ms.csv) · [Breakdown](phase7/latency.png) · [Resource inventory](phase7/resources.json)

| Single text to decision | Median ms | P95 ms | P99 ms |
|---|---:|---:|---:|
| Ridge | 1.31 | 2.05 | 2.94 |
| Q90 | 11.58 | 15.91 | 16.77 |
| Fixed paced | 52.85 | 65.58 | 70.40 |
| LinUCB | 65.55 | 105.14 | 116.22 |

One local process, five warmups and 100 unbatched development prompts per mode, one numerical thread and three ONNX intra-op threads. LinUCB component medians were 41.02 ms for features, 7.22 for mapped quality, 9.75 for point cost, 11.14 for quantile and uncertainty and .068 for decision. The separate update took .0685 ms. Component medians need not add to the median total. The paced benchmark includes shared context and drift work. Execution order, CPU load and small samples limit tail precision. No external LLM, network or user feedback wait was included.

First classical artifact load took .347 s. Including PCA and MiniLM took .734 s after imports. This is a single process load with uncontrolled OS cache. Loaded files total about 63.8 MiB. RSS was 329.1 MiB after imports, 394.4 after classical loading, 429.4 after full loading and 547.7 at completion. These are snapshots, not peak or isolated per-policy memory.

## Verification and reproduction

~~~text
configs/phase7_locked.json
notebooks/07_final_evaluation.ipynb
src/modelroute/evaluation/
  integrity.py   development.py   frozen.py   statistics.py
  analysis.py    benchmark.py    __init__.py
tests/test_phase7.py
reports/phase7/  evaluation_protocol.md, sha256.json, CSVs, resources.json, plots
reports/phase7_findings.md
reports/final_model_card.md
artifacts/phase7/  local trajectories, opening marker, lock digest, locked_text.zip
~~~

All 350 development runs and 240 frozen trajectories completed. The notebook executed from archived tables. Tests passed 80 with one deselected and 14 warnings. Phase 1 and the exported-feature integration test were omitted to avoid redundant outcome access. The suite covers group reconstruction, feedback isolation, correction ordering, paired resampling, lock integrity, schedule alignment, abstention, reward identities and complete run counts.

Run in the repository root with the existing requirements installed. The CPU benchmark uses psutil supplied by ipykernel. The notebook alone needs the published tables and figures. For local verification with trusted artifacts and archived trajectories use

~~~sh
python -m src.modelroute.evaluation.integrity --verify
python -m src.modelroute.evaluation.statistics
python -m src.modelroute.evaluation.analysis
python -m pytest -q tests/test_phase7.py tests/test_phase6.py tests/test_phase5.py tests/test_phase4.py tests/test_phase3.py tests/test_features.py -k "not exported_artifacts"
python -m nbconvert --to notebook --execute --inplace notebooks/07_final_evaluation.ipynb
~~~

For a separate reproduction use a fresh workspace with byte-identical original data, predictors and lock files. The historical workflow was

~~~sh
python -m src.modelroute.evaluation.integrity
python -m src.modelroute.evaluation.development
python -m src.modelroute.evaluation.integrity --lock
python -m src.modelroute.evaluation.frozen
python -m src.modelroute.evaluation.statistics
python -m src.modelroute.evaluation.benchmark
python -m src.modelroute.evaluation.analysis
~~~

The lock and opening marker use exclusive creation. Never overwrite the original. With the published inventory already present, skip development regeneration and lock creation and verify it before replay. Retain the exact text bytes from the local locked_text.zip if Git changes line endings. Like all local model files this archive is ignored. The hashes pin the evaluated checkout. An independent retraining creates a different experiment. Do not treat repeat runs as new confirmatory evidence.

## Phase 8 recommendations

Freeze this evaluation as historical evidence. Before deployment, collect fresh workload and price observations, validate the available model roster and reserve enforceable maximum charges. Define behavior for missing or delayed feedback, isolate budgets by tenant and horizon, monitor service and violations, and test replay under changed prices on new data. Assess latency under concurrency. Keep adaptive learning disabled unless it clears a fresh matched-spending comparison. No deployment or external integration was implemented.
