# ModelRoute · Phase 6 · Adaptive contextual bandits

**Keep the supervised Q90 policy as the default comparison for ordinary traffic.** Online adaptation helped on a sustained math workload with room to spend. Its reward advantage disappeared on mixed streams, and it lost on stationary traffic. The most consistent gain was better cost-bound coverage after a shift. A fixed quality model with adaptive cost control recovered just as quickly.

This is offline simulation from complete historical RouterBench observations. No live traffic, synthetic outcomes, API calls or frozen test evaluations were involved. The benchmark records one outcome per query and candidate. Reordering these observations simulates composition changes without simulating model responses.

## Data and replay boundary

The [Phase 5 assignments](phase5_findings.md) and estimators remain fixed. Development uses 17,739 fit, 2,777 mapping, 2,871 bound, 2,339 selection and 3,470 evaluation rows. The math-excluded regime uses 14,166 fit, 2,234 mapping and 2,238 bound rows with 4,749 math evaluation rows. It also scores 2,764 non-math evaluation rows from development using the **same math-excluded estimators**. There is no predictor switch at the transition.

Preparation checks IDs, candidate order and normalized prompt groups against all prior roles in each regime. Case, whitespace and digit masking cannot exclude paraphrases or shared templates. Different streams deliberately reuse observations. Earlier development analysis, including the known math failure, informed this design. These are exploratory comparisons on previously examined partitions.

Each of five seeds (17, 42, 73, 101, 157) pairs all 23 policies on the same arrivals, with fresh state for every workload and budget. No row repeats within a stream.

- **Stationary** randomly permutes the 3,470 development evaluation rows. **Grouped** permutes benchmark blocks and shuffles within them using the same rows.
- **Math** shuffles all 4,749 math rows. **Abrupt** draws 900 non-math, 900 math and 900 non-math rows in sequence.
- **Gradual** uses the same 2,700 observations as abrupt. The first and last 450 are non-math. A triangular rise and fall in sampling weights places exactly 900 math rows without replacement among the middle 1,800 positions. These schedules are artificial, with no claim about arrival times in production.

Benchmark identity determines offline scheduling only. Each decision receives a copied query vector, supervised predictions and an unfamiliarity flag. The learner knows the horizon and budget. The simulator reveals only the chosen arm's fractional quality and actual cost after selection, or no label on abstention. No generated text, IDs, categories, oracle labels or recorded outcomes enter the context. Only the evaluator can score counterfactual regret. Static policies use fixed row-wise estimates with no access to feedback.

## Decision rule

There are 11 arms. Fit-only PCA compresses MiniLM to eight coordinates. Concatenate 15 structural features, standardize on fit rows, clip to ±4, divide by √23 and prepend an intercept. The result is a 24-dimensional vector x. Each arm has its own regularized linear residual model. Start with P = (4I)⁻¹ and θ = 0. The quality estimate is b + θᵀx. Cold starts use b = 0.5. Warm starts use the Phase 5 mapped forest prediction minus 0.25 times its distance to the lower 90% quality bound. Even cold learners use supervised cost estimates.

For selected credit y, compute v = Px and g = v/(1 + xᵀv). Update only that arm with θ ← θ + g(y − b − θᵀx) and P ← P − gvᵀ. This is recursive ridge regression assuming approximately linear, persistent residuals. The model keeps old quality feedback even after shifts. It may extrapolate outside [0,1].

With point cost ĉ in USD per thousand, maximize b + θᵀx − (0.10 + λ)ĉ over affordable actions, plus an exploration term. The coefficients are experimental choices. They do not estimate a universal monetary value for quality.

- **Epsilon-greedy** samples uniformly among affordable arms with probability 0.10. **LinUCB** adds 0.35√(xᵀPx). **Linear Thompson sampling** adds 0.18 Z√(xᵀPx) with independent standard normal Z per arm and step. This samples the linear score under a Gaussian approximation. Fractional benchmark scores need not follow that likelihood. The UCB scale is heuristic.
- **warm_ucb** uses the supervised offset. **warm_fixed** keeps that offset unchanged with no bonuses. These and the three cold comparisons use raw Q90 filtering and λ = 0.
- **budget** uses warm LinUCB. For horizon H, target T, remaining funds R = HT − cumulative cost, and per-query cap C, require adjusted Q90 ≤ min(C,R). Abstain with action −1 if none pass. With h arrivals remaining including this one, scale exploration by clip(R/(hT),0,1). Update λ ← max(0, λ + 0.08(c − T)) after each decision, with zero spend on rejection.
- After at least 20 served observations, use the last 100 served cost/Q90 ratios. Divide by at least 10⁻⁸. Multiply future Q90 estimates by the empirical 90th percentile (ceiling rank) clipped to [1,4]. The pooled multiplier learns only from selected actions and can be biased for rare arms.
- An alarm multiplies exploration by 0.35. It fires for high mean forest disagreement or nearest-neighbor semantic distance above the respective Phase 5 mapping-set 95th percentile, or a raw Q90 miss rate above 20% after 20 observations in the same trailing history. No automatic cheapest fallback occurs. [Rolling diagnostics](phase6/rolling.csv) additionally track signed point-cost error, absolute error against the fixed risk score and adjusted misses every ten arrivals over the last 100 requests served within that arrival window. These diagnostics are retrospective.

## Metrics and constraints

The standard cap is $0.001 per query with a target of $0.50 per thousand arrivals. Tight uses $0.0005 and $0.15 respectively. Internally c is the historical per-query USD charge multiplied by 1,000. Reward is y − 0.10c. Abstentions contribute zero reward and quality per arrival. Quality, cost-bound coverage and cap violations condition on service. Spend, exploration (choice differs from feasible greedy), reward and regret use all arrivals. Regret sums the best observed credit minus chosen credit, with zero chosen credit on rejection. The unavailable hindsight oracle breaks quality ties by lowest cost and ignores budgets. It bounds quality only.

Coverage counts costs below or equal to the selected estimate. The forest cap and point ablation use point predictions. Unfiltered static references use raw Q90 for diagnostics only. Estimated cap failures count selected estimates above C. Prefix excess counts arrivals where cumulative spend exceeds elapsed target. Terminal breach means exceeding HT. The [run ledger](phase6/runs.csv) includes actual excess dollars and maximum pacing debt. A feasible prediction can still overdraw the budget on the next response. Enforceable limits would require a provider-side maximum charge or reservation backed by strict token and price ceilings.

## Stationary comparisons

Five-seed means under standard constraints. All policies served every request here. Cap and terminal breach columns are percentages. Fixed Mistral-7B and GPT-4 preview use fit-only mean cost and quality. Ridge uses TF-IDF, forest filters on point costs, Huber subtracts 0.10 times point cost, Q90 maximizes mapped quality under the quantile cap, and risk_q90 uses the locked Phase 5 adjustment. Earlier baselines use matched Phase 5 refits.

| Policy | Quality | USD/1k | Reward/arrival | Cap % | Breach % |
| --- | --- | --- | --- | --- | --- |
| cheapest | 0.30161 | 0.04607 | 0.29701 | 0.000 | 0 |
| strongest | 0.76971 | 3.31601 | 0.43811 | 75.908 | 100 |
| uniform | 0.51179 | 0.81162 | 0.43063 | 17.816 | 100 |
| ridge | 0.77476 | 2.74917 | 0.49984 | 68.674 | 100 |
| forest_cap | 0.70264 | 0.43832 | 0.65881 | 1.614 | 0 |
| huber_penalty | 0.70390 | 0.39177 | 0.66473 | 9.107 | 0 |
| q90 | 0.67380 | 0.22828 | 0.65098 | 0.115 | 0 |
| risk_q90 | 0.67395 | 0.22915 | 0.65103 | 0.115 | 0 |
| warm_fixed | 0.66912 | 0.21261 | 0.64786 | 0.058 | 0 |
| epsilon | 0.64077 | 0.21343 | 0.61942 | 0.098 | 0 |
| linucb | 0.65656 | 0.21933 | 0.63463 | 0.133 | 0 |
| thompson | 0.65084 | 0.21710 | 0.62913 | 0.092 | 0 |
| warm_ucb | 0.66144 | 0.20895 | 0.64054 | 0.098 | 0 |
| fixed_paced | 0.66892 | 0.21216 | 0.64770 | 0.058 | 0 |
| budget | 0.66105 | 0.20968 | 0.64008 | 0.098 | 0 |
| oracle | 0.90561 | 0.26318 | 0.87929 | 3.660 | 0 |

Huber had the best stationary reward among these runtime policies, with 9.11% of responses exceeding the cap. The Phase 5 risk policy exceeded it on 4 of 3,470 queries. Full budget-aware LinUCB was dominated on the full-service cost-quality frontier. Its mean CPU decision took 17.99 µs and update 21.66 µs. Timers cover the Python policy with cached estimates, excluding embeddings, supervised prediction, feedback delivery and logging. Static actions are vectorized and have no comparable timing here.

## Full budget-aware results

Each row averages five runs. R is cumulative reward, Q is served quality, dollars are total historical spend per stream, and regret is cumulative quality regret. Rates are percentages of the denominators defined above.

| Workload | Limit | R | Q | USD | USD/1k | Regret | Cap % | Service % | Explore % | Coverage % | Over pace % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abrupt | standard | 1676.24 | 0.6497 | 0.78071 | 0.28915 | 618.3 | 0.185 | 100.000 | 7.281 | 90.563 | 0.000 |
| abrupt | tight | 1606.86 | 0.6096 | 0.38933 | 0.14420 | 726.8 | 0.481 | 100.000 | 5.859 | 90.570 | 18.148 |
| gradual | standard | 1685.91 | 0.6543 | 0.80800 | 0.29926 | 605.9 | 0.170 | 100.000 | 4.933 | 89.778 | 0.000 |
| gradual | tight | 1616.33 | 0.6134 | 0.39750 | 0.14722 | 716.5 | 0.481 | 100.000 | 4.444 | 89.785 | 47.541 |
| grouped | standard | 2218.08 | 0.6598 | 0.71414 | 0.20580 | 853.0 | 0.075 | 100.000 | 8.115 | 93.135 | 0.000 |
| grouped | tight | 2162.66 | 0.6366 | 0.46371 | 0.13363 | 933.4 | 0.115 | 100.000 | 6.651 | 93.199 | 4.081 |
| math | standard | 2595.79 | 0.5969 | 2.37309 | 0.49970 | 722.6 | 0.287 | 99.945 | 3.394 | 88.855 | 63.218 |
| math | tight | 2151.77 | 0.4788 | 0.71230 | 0.14999 | 1332.8 | 1.065 | 97.810 | 1.984 | 88.784 | 99.979 |
| stationary | standard | 2221.08 | 0.6610 | 0.72758 | 0.20968 | 848.6 | 0.098 | 100.000 | 7.781 | 92.692 | 0.000 |
| stationary | tight | 2165.01 | 0.6392 | 0.51739 | 0.14910 | 925.7 | 0.323 | 99.948 | 8.317 | 92.757 | 47.372 |

The full policy passed every estimated cap check and ended within budget in **50 of 50 runs**. Tight math still spent above the linear pace at 99.98% of prefixes and abstained on 2.19% of arrivals. The static Phase 5 risk policy earned 0.50369 per arrival there but spent $0.32790 per thousand and exceeded the total budget in every run. Comparing reward alone favors overspending.

## Paired evidence

Full policy minus each reference in reward per arrival. Each interval uses the mean paired difference ± t(0.975, 4) times its standard error across the five seeds. The [full paired table](phase6/paired.csv) also covers quality, cost, service, cap rate and coverage. Intervals capture ordering, subsampling and exploration on these pools. They omit new-query and retraining uncertainty. Multiple comparisons are exploratory and unadjusted.

| Workload | Limit | vs fixed_paced | vs risk_q90 |
| --- | --- | --- | --- |
| abrupt | standard | +0.00159 [-0.00483, +0.00802] | -0.00063 [-0.00611, +0.00484] |
| abrupt | tight | -0.00487 [-0.01505, +0.00530] | -0.02585 [-0.03403, -0.01766] |
| gradual | standard | +0.00513 [-0.00258, +0.01284] | +0.00295 [-0.00443, +0.01033] |
| gradual | tight | -0.00340 [-0.01577, +0.00898] | -0.02234 [-0.03322, -0.01146] |
| grouped | standard | -0.00728 [-0.01695, +0.00239] | -0.01182 [-0.02135, -0.00228] |
| grouped | tight | -0.00696 [-0.01271, -0.00121] | -0.01558 [-0.02368, -0.00749] |
| math | standard | +0.04655 [+0.04103, +0.05207] | +0.03747 [+0.03205, +0.04289] |
| math | tight | +0.02615 [-0.00972, +0.06202] | -0.05059 [-0.08645, -0.01474] |
| stationary | standard | -0.00762 [-0.01450, -0.00075] | -0.01095 [-0.01781, -0.00409] |
| stationary | tight | -0.01372 [-0.02037, -0.00706] | -0.01491 [-0.02198, -0.00783] |

The fixed_paced control retains the full cost controller and freezes quality without exploration. On standard math the full learner improved quality from 0.53068 to 0.59689 while increasing spend from $0.30633 to $0.49970 per thousand. The reward gain survives the chosen penalty, but equal budgets did not produce equal actual spend. Tight math and both mixed streams give inconclusive evidence against this control. The control wins on stationary traffic under both budgets.

## Shift, calibration and ablations

[Phase 5](phase5_findings.md) saw **0% simultaneous coverage across all eleven costs** on math. The following experiment measures **selected-action coverage**. It cannot establish recovery of joint coverage from partial feedback.

| Variant | Stationary reward/arrival | Math reward/arrival | Math USD/1k | Math coverage % |
| --- | --- | --- | --- | --- |
| budget | 0.64008 | 0.54660 | 0.49970 | 88.85 |
| cold | 0.63594 | 0.55049 | 0.49973 | 88.78 |
| greedy | 0.64143 | 0.53596 | 0.46846 | 88.89 |
| point_only | 0.64912 | 0.54583 | 0.49972 | 7.27 |
| raw_q90 | 0.64008 | 0.54583 | 0.49972 | 16.04 |
| static_joint | 0.64008 | 0.54583 | 0.49972 | 17.56 |
| unmanaged | 0.64047 | 0.56361 | 0.55537 | 88.64 |
| no_detector | 0.64081 | 0.54937 | 0.49988 | 88.71 |
| fixed_paced | 0.64770 | 0.50005 | 0.30633 | 88.70 |

- **Warm start and exploration.** Relative to cold initialization the full policy gained 0.00414 stationary reward but lost 0.00389 on math. Removing exploration helped slightly on stationary traffic. Its math contribution was +0.01064 with a paired interval of [−0.00727, +0.02855]. Learning from greedy feedback alone captured much of the benefit.
- **Filtering.** Comparing raw_q90 with point_only holds online cost scaling off. Stationary violations fell from 1.043% to 0.098%, at a reward cost of 0.00904. Conservative filtering can remove good expensive choices.
- **Pacing.** Removing cumulative management increased standard math reward to 0.56361 at $0.55537 per thousand. It broke the total budget in every math run at both limits.
- **Calibration.** On standard math the raw and fixed simultaneous corrections covered 16.04% and 17.56% of chosen costs. Both exceeded total spend in three seeds, averaging roughly $0.000015 excess across five runs. Adaptive coverage reached 88.85%. Raw Q90 on the full learner's own choices covered only 15.54%. The reward difference versus raw_q90 was +0.00077 [−0.00049, +0.00203]. Better coverage did little to change utility.
- **Detection.** Removing the alarm increased mean reward slightly in both columns. The full policy's math difference was −0.00277 [−0.01156, +0.00602]. There is no clear reward case for the detector.

In the abrupt standard stream the learner served every request. Across the three 900-request segments, quality went 0.6742 → 0.5980 → 0.6770 and spending per thousand went $0.1845 → $0.5023 → $0.1806. Signed cost error rose from −0.0008 to +0.1437 and returned to −0.0001. Alarm frequency went 9.44% → 100% → 18.00%. Selected coverage went 92.02% → 86.62% → 93.04%.

Recovery requires at least 80% service and 85% coverage among served requests over 100 post-change arrivals for 50 consecutive window endpoints. Report the first qualifying endpoint, confirmed 49 arrivals later. All five full runs recovered after 126–163 arrivals (mean 148.4) and at the earliest possible 100 on return. The fixed-quality paced control averaged 143.4. Neither raw nor static joint calibration recovered during math in any seed. This measures calibration recovery only. Missing recovery times denote no qualifying run or an inapplicable workload.

## Figures and supporting data

[Reward, spending, regret and exploration](phase6/trajectories.png) · [Selection shares](phase6/actions.png) · [Full-service Pareto frontiers](phase6/frontiers.png) · [Ablation differences](phase6/ablations.png) · [Standard-budget window totals](phase6/windows.csv) · [All summaries](phase6/summary.csv)

![Quality, spending and selected bound recovery during the math shift](phase6/recovery.png)

## Reproduction and verification

Use the existing environment in the repository root. Supply trusted Phase 5 development and grade-school-math artifacts plus Phase 2 train and validation matrices, split manifest and processed queries. See the [README](../README.md) for prerequisites.

~~~sh
python -m pip install -r requirements.txt
python -m src.modelroute.bandits.prepare
python -m src.modelroute.bandits.experiment
python -m src.modelroute.bandits.analysis
python -m pytest -q tests/test_phase6.py tests/test_phase5.py tests/test_phase4.py tests/test_phase3.py tests/test_features.py -k "not exported_artifacts"
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/06_adaptive_contextual_bandits.ipynb
~~~

~~~text
configs/phase6.json
src/modelroute/bandits/
  prepare.py       context transforms and matched predictions
  environment.py   schedules and feedback boundary
  agents.py        policies and online state
  experiment.py    replay, references and scoring
  analysis.py      paired comparisons and figures
notebooks/06_adaptive_contextual_bandits.ipynb
tests/test_phase6.py
artifacts/phase6/  local caches, row orders, transforms and traces
reports/phase6/    tables and figures
reports/phase6_findings.md
~~~

All three modules ran. The [notebook](../notebooks/06_adaptive_contextual_bandits.ipynb) executed against the completed runs and regenerated summaries and plots. The development-safe test command passed 74 tests with one deselected and 14 warnings. Phase 1 and the exported-artifact integration test were excluded to avoid frozen outcomes. Checks include future and unselected feedback perturbations, fractional updates, deterministic decisions, abstentions, overruns, group and cache validation, and reconciliation of 70 saved standard abrupt traces. The suite does not verify live billing or online feedback quality.

## Final evaluation recommendation

Keep the frozen partition closed until the policy, cost units, seeds, service floor, breach tolerance, reward price, drift schedules and statistical comparisons are locked. Retain risk_q90, fixed_paced, greedy and the full learner. Predefine matched spending comparisons and report service, violations and terminal debt before ranking by reward. Evaluate the locked protocol once, resetting state per stream, with prompt-group uncertainty estimates that preserve sequential dependence. Do not tune after inspection.

RouterBench prices and model availability are historical. Immediate, complete and noise-free delivery of recorded feedback is an experimental simplification. Delayed labels, missing feedback, changing prices, correlated templates and rarely chosen arms could all change the result. A fresh workload would be needed to assess generalization beyond the repeatedly examined development benchmarks.