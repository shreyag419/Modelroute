# ModelRoute · Phase 5 reliability study

**The main reliability gain came from filtering on predicted cost quantiles.** On 3,470 development evaluation queries, the locked risk-adjusted policy served every request. Four exceeded the per-query cap, versus 56 for the refitted Phase 3 forest cap. Cost fell from $0.4383 to $0.2291 per thousand arrivals. Mean credit fell from 0.7026 to 0.6739. A plain quantile policy achieved almost the same result. Quality calibration and the shift-triggered cheapest fallback did not consistently help.

**Do not interpret the bounds as a spending guarantee.** On held-out mathematics the 90% simultaneous method covered all eleven realized costs on zero queries. Most chosen models still stayed below the spending cap. Being below a cap and being below a predicted bound are different events.

## Data boundary and reproducibility

No frozen test outcomes were loaded. The Phase 2 partition and cached features and earlier estimators were left intact. Every Phase 5 cohort has new predictors. Previously trained models had seen rows needed for calibration. Comparisons below use matched refits of earlier methods, so numbers differ from the original reports.

| Cohort | Fit | Map and thresholds | Bound residuals | Select | Evaluate |
|---|---:|---:|---:|---:|---:|
| Development | 17,739 | 2,777 | 2,871 | 2,339 | 3,470 |
| Grade-school math | 14,166 | 2,234 | 2,238 | 0 | 4,749 |
| HellaSwag | 12,820 | 2,044 | 2,067 | 0 | 6,456 |
| ARC Challenge | 17,061 | 2,685 | 2,705 | 0 | 936 |

The main split reserves 24% of Phase 2 training groups for calibration, split in half. The original validation groups supply selection (40%) and evaluation (60%). GroupShuffleSplit uses seeds 57, 58 and 59 respectively and the previous case, whitespace and digit normalization. Split sizes vary because group sizes differ. Full ID assignments are in artifacts/phase5/COHORT/roles.csv. IDs and benchmark labels serve only alignment and partitioning. Predictors use query-derived features. The holdouts remove the entire named benchmark and any matching digit groups from the fit pool inside original training. Each repeats the internal calibration split. The single development choice is reused unchanged.

All learned preprocessing, TF-IDF, regressors, normalization and neural weights were refitted on fit rows only. Three neural seeds used fixed training durations of 4, 3, 5 and 15 epochs for MSE, rank, Huber and log-cost respectively, based on the earlier study. The frozen MiniLM features retain their original batch quantization. Calibration does not train predictors. Evaluation rows were previously studied in other phases and these benchmarks informed prior design. These are exploratory results, not independent final estimates. [Configuration](../configs/phase5.json) · [Selection scores](phase5/selection.csv) · [Locked choice](phase5/locked.json)

## Calibration of fractional credit

Isotonic regression maps each candidate's forest prediction to expected fractional credit using the map subset. In ten equal-width bins per candidate, the calibration error is the cell-count-weighted mean absolute difference between observed and predicted bin means. The plot pools candidates for readability. No correctness threshold or binary relabeling is used.

| Evaluation cohort | Raw error | Isotonic error |
|---|---:|---:|
| Development | .0170 | .0191 |
| Math | .0970 | .0944 |
| HellaSwag | .1622 | .1573 |
| ARC | .1837 | .1922 |

Development MAE increased from 0.3246 to 0.3286 and RMSE from 0.3919 to 0.3926. Keep raw forest estimates as a reference. The locked policy uses the prespecified calibrated scores. This study does not attribute its gains to isotonic regression.

Symmetric intervals around mapped credit use per-candidate absolute residuals from the separate bound subset, clipped to [0,1]. Target 80%, 90% and 95% intervals covered 82.39%, 92.29% and 96.64% of evaluation cells. Their mean widths were 0.8154, 0.9127 and 0.9614. Such broad intervals provide little discrimination. They cover individual benchmark outcomes, not latent conditional means. [Quality results](phase5/development_quality.csv) · [Per-candidate bins](phase5/development_reliability.csv)

![Quality calibration, cost coverage and risk versus service](phase5/reliability.png)

## Upper cost estimates and adaptive selection

Costs throughout are historical USD per thousand, with each query cost scaled by 1,000. Point refers to the direct cost booster. Eleven histogram regressors estimate the 90th conditional percentile Q. For each bound row and candidate, the nonconformity score is

\[
r_{ij}=(c_{ij}-Q_{ij})/(\hat c_{ij}+0.05).
\]

Take the largest score in each normalized prompt group. At level p, take order statistic \(\lceil (G+1)p \rceil\) among G groups, using infinity when necessary. The one-sided interval is \([0,Q+\max(0,r_p)(\hat c+0.05)]\). Marginal corrections use separate candidate scores. Simultaneous corrections use a group maximum over all candidates. The latter addresses adaptive choice by targeting joint coverage before selection. Group exchangeability is an assumption, and coverage among served requests can differ from unconditional coverage. The tables report query-weighted observations.

| Bound | Mean width | Marginal coverage | All 11 covered | Chosen covered | Underestimate rate | Mean shortfall on misses |
|---|---:|---:|---:|---:|---:|---:|
| Point used as upper estimate | .8360 | 57.68% | 27.26% | 56.11% | 42.32% | .1126 |
| Q90 | 1.0329 | 92.97% | 78.44% | 92.59% | 7.03% | .1594 |
| Marginal 80% or 90% | 1.0329 | 92.97% | 78.44% | 92.59% | 7.03% | .1594 |
| Marginal 95% | 1.0421 | 94.90% | 81.93% | 94.87% | 5.10% | .2044 |
| Simultaneous 80% | 1.0343 | 93.40% | 79.22% | 92.88% | 6.60% | .1679 |
| Simultaneous 90% | 1.0855 | 97.92% | 90.12% | 97.72% | 2.08% | .3803 |
| Simultaneous 95% | 1.1800 | 99.09% | 94.35% | 99.08% | 0.91% | .5245 |

Chosen coverage uses the highest mapped quality among candidates affordable under each bound. Other summaries average all cells except the all-11 column. Corrections can only enlarge Q90, explaining identical lower levels. Fewer misses can leave more extreme residuals among the remaining misses. For the locked risk-adjusted Q90 rule, actual chosen-bound coverage was 92.74%. [All model and policy bounds](phase5/development_bounds.csv)

## Policy selection and replay

I used a per-query cap of $0.001 (scaled 1.00) and a separate average target of $0.50 per 1,000 arrivals, continuing the Phase 3 convention. The selection rule required at least 95% service, at most 1% realized violations among served requests and compliance with the average target. Among eligible uncertainty policies it maximized served quality then minimized average excess. Risk-adjusted Q90 tied the 90% simultaneous risk variant on those criteria and appeared first in the fixed grid. This tie offers no evidence of superiority.

For risk adjustment subtract 25% of the gap between mapped quality and its 90% lower endpoint. Use predicted bounds only to filter candidates. Choose the highest remaining score, breaking ties by cheaper estimate and stable column order. Cap policies return -1 when none qualify. Fallback policies use the lowest bound among affordable candidates when any detector fires. Soft policies subtract 0.1 times point cost without a hard affordability filter. All cap-exceedance figures compare against the same threshold, even for policies without a cap objective.

| Policy | Served quality | USD/1K | Regret | Over cap | Mean excess when over |
|---|---:|---:|---:|---:|---:|
| Cheapest fixed | .3016 | .0461 | .6040 | 0% | — |
| Strongest fixed | .7697 | 3.3160 | .1359 | 75.91% | 3.1157 |
| Best fit mean under target | .6482 | .1865 | .2574 | .06% | .2132 |
| Uniform random | .5150 | .8357 | .3906 | 18.32% | 2.5598 |
| Fixed lottery targeting .50 | .6606 | .5057 | .2450 | 7.80% | 3.0964 |
| Forest maximum | .7699 | 2.7717 | .1357 | 69.34% | 2.7007 |
| Ridge maximum | .7748 | 2.7492 | .1309 | 68.67% | 2.6174 |
| Pairwise maximum | .7749 | 2.7306 | .1307 | 69.86% | 2.6174 |
| Forest penalty | .7279 | .5463 | .1777 | 15.73% | .3090 |
| Huber penalty | .7039 | .3918 | .2017 | 9.11% | .5714 |
| Forest point cap | .7026 | .4383 | .2030 | 1.61% | .1134 |
| Isotonic point cap | .7000 | .4041 | .2056 | 1.50% | .1204 |
| Q90 | .6738 | .2283 | .2318 | .12% | .0378 |
| Simultaneous 90% | .6738 | .2283 | .2318 | .12% | .0378 |
| **Locked risk Q90** | **.6739** | **.2291** | **.2317** | **.12%** | **.0378** |
| Shift fallback Q90 | .6012 | .1818 | .3044 | .06% | .0184 |
| Hindsight oracle | .9056 | .2632 | 0 | 3.66% | 3.0761 |

All listed policies served 100% at the primary cap. Only the fallback row invoked fallback (22.54%). Locked mean spending was $0.2709 below target. Fixed choices and the lottery between the best affordable fixed model and strongest model use fit means only. Random policies use exact expectations. The infeasible oracle chooses the cheapest realized top scorer. Regret subtracts served score from that query's best observed credit. Frontier comparisons require full service and exclude the oracle. [Full policy metrics](phase5/development_policies.csv)

**Grouped uncertainty.** In 1,000 paired normalized-group bootstrap draws, locked minus forest cap quality changed by −0.0287 [−0.0381, −0.0191], cost by −$0.2092 [−0.2202, −0.1977] and violations by −1.50 percentage points [−1.96, −1.12]. Versus the fit-weighted lottery, quality increased 0.0134 [0.0020, 0.0246]. Intervals condition on fitted predictors and the locked choice. They do not cover retraining variability or benchmark dependence. [All paired comparisons](phase5/development_intervals.csv)

### Explicit abstention under a tighter cap

At $0.0001 per request, all three variants below use the same risk-adjusted quality score. Costs include zero spend on abstentions. Quality, regret and violations condition on service, so cohorts differ.

| Cost screen | Served | Abstained | Served quality | USD/1K arrivals | Served regret | Over cap |
|---|---:|---:|---:|---:|---:|---:|
| Point | 94.90% | 5.10% | .4930 | .0733 | .4192 | 5.62% |
| Q90 | 83.72% | 16.28% | .4966 | .0543 | .4369 | .79% |
| Simultaneous 90% | 78.82% | 21.18% | .5002 | .0486 | .4438 | .22% |

Higher served quality here coexists with higher regret. The remaining requests have different achievable quality. The separate [risk curve](phase5/development_risk.csv) gates the point-cap policy using calibration-only unfamiliarity thresholds. Regret was 0.1957 at 69.25% service versus 0.2054 near full service. Rejecting more requests did not monotonically improve regret. [Tighter cap results](phase5/development_stress.csv)

## Distribution shift and transfer

| Cohort | Forest cap quality / cost | Huber penalty quality / cost | Locked quality / cost | Locked over cap | Mean spend minus target |
|---|---:|---:|---:|---:|---:|
| Development | .7026 / .4383 | .7039 / .3918 | .6739 / .2291 | .12% | −.2709 |
| Math | .5225 / .2862 | .6581 / 8.5470 | .5434 / .3430 | .13% | −.1570 |
| HellaSwag | .6924 / .3068 | .5692 / .3320 | .6578 / .2533 | 0% | −.2467 |
| ARC Challenge | .8974 / .5943 | .8739 / .2168 | .8162 / .0895 | 0% | −.4105 |

The locked method served all queries in all four cohorts. Against the forest cap it lost 0.0345 quality on HellaSwag and 0.0812 on ARC but improved by 0.0209 on math. On math the forest cap had **zero** violations while the locked method had six, with mean excess $0.0429. Forest violations on HellaSwag and ARC were 0.96% and 1.50%. Huber penalty violations were 99.94% on math, 11.04% on HellaSwag and 7.26% on ARC. The soft penalty alone is unreliable for budget control. [Math replay](phase5/grade-school-math_policies.csv) · [HellaSwag](phase5/hellaswag_policies.csv) · [ARC](phase5/arc-challenge_policies.csv)

| Cohort | Joint 90% all-candidate coverage | Joint 90% adaptive coverage | Locked Q90 adaptive coverage |
|---|---:|---:|---:|
| Development | 90.12% | 97.72% | 92.74% |
| Math | 0% | 9.79% | 8.53% |
| HellaSwag | 97.77% | 99.88% | 83.35% |
| ARC | 99.89% | 99.89% | 99.15% |

The math cost estimates systematically missed realized costs. Low cap violations there reflect cheap selected models, not valid coverage. Neither conformal corrections nor quantile estimates establish safety under a changed workload.

![Development cost and quality frontiers](phase5/frontiers.png)

### Detecting unfamiliar requests

Cosine distance to the nearest fit embedding, Ledoit–Wolf regularized Mahalanobis distance and mean candidate standard deviations across trees or neural seeds were evaluated. The map subset fixes each 95th-percentile threshold. The maximum detector-to-threshold ratio controls fallback. Disagreement is an indicator, not a calibrated probability. AUROC distinguishes evaluation from the separate bound subset, with higher scores indicating unfamiliarity. The development column is an in-distribution control.

| Detector | Development | Math | HellaSwag | ARC |
|---|---:|---:|---:|---:|
| Nearest distance | .513 | .917 | .923 | .812 |
| Mahalanobis | .513 | .792 | .834 | .721 |
| Quality forest SD | .501 | .989 | .929 | .904 |
| Neural quality SD | .493 | .786 | .746 | .581 |
| Cost forest SD | .489 | .970 | .554 | .292 |
| Neural cost SD | .495 | 1.000 | .666 | .475 |

On development, quality forest flags coincided with larger calibrated absolute errors (0.3967 vs 0.3250) and larger average positive cost misses ($0.1729 vs $0.0410 per thousand). Cost forest flags caught high positive misses ($0.2364 vs $0.0364) but lower quality errors. Nearest-neighbor AUROC on math was 0.917 yet its fixed threshold flagged only 13.9%. The any-flag fallback fired on 100% of math, 73.4% of HellaSwag and 49.6% of ARC, dropping scores to 0.4134, 0.3456 and 0.6100. Do not automatically downgrade every flagged request. [Detector diagnostics](phase5/development_shift.csv)

### Length and templates

Among 971 development prompts longer than the 256-token encoder limit, the locked policy scored 0.7012 with 0.31% violations versus forest 0.7043 and 0.21%. On 2,499 shorter prompts the rates were 0.04% versus 2.16%. For the 118 evaluation queries without a detected near match or matching first or last 12 normalized words in fitting, locked score was 0.4775 versus forest 0.5013. Locked violations were zero there. The small slice, heuristic overlap detection and changing task mix limit interpretation. [Slice metrics](phase5/development_slices.csv)

## Engineering and recommendation

The four fitting runs took about 242 seconds combined including estimator serialization. [Warm timings](phase5/latency.csv) use 30 interleaved single-query measurements after three warmups on CPU, including raw-text feature extraction and decisions. They exclude artifact loading and LLM execution.

| Policy | Median ms | p95 ms |
|---|---:|---:|
| Forest cap | 39.42 | 44.35 |
| Q90 | 41.60 | 50.25 |
| Risk-adjusted Q90 | 41.98 | 47.10 |
| Full shift fallback | 207.85 | 230.22 |

The locked structural policy added about 2.56 ms over the forest cap. The full fallback also computes MiniLM, distances and ensemble disagreement. Runtimes on a shared CPU can vary.

**Phase 6 recommendation.** Retain the forest cap where quality is the priority and compare plain Q90 with risk-adjusted Q90 for spending-sensitive work. The measured difference between those two is negligible. Keep shift detectors as diagnostics. Before adaptive or online decisions, validate on fresh workload families with explicit budget accounting and an enforceable action when a request cannot be afforded. Reassess the calibration window and model-specific costs under drift. Historical costs and prior development exposure preclude a production guarantee. No later phase was implemented.
