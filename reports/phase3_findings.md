# ModelRoute · Supervised routing

**Validation supports cost-aware routing. A quality improvement over the strongest fixed model remains uncertain.** TF-IDF Ridge achieved the highest observed score, 0.7756 versus 0.7722 for GPT-4, while spending 17.8% less. The paired 95% interval for the difference includes zero. The selected budget policy reached 0.7103 for $0.4490 per 1,000 queries, beating every fixed model under the same $0.50 average spending limit. This operating point sacrifices 0.0619 score versus GPT-4.

## Evaluation boundary

The existing split is unchanged. All 23,387 training rows fit the main models. All 5,809 validation rows support comparisons and policy selection. The development loader rejects the frozen test split. IDs ensure alignment and categories define one stress test. Only pre-inference text features enter the estimators. Neither recorded costs nor quality targets, response lengths, generated text or winner labels enter the input matrices.

Quality is fractional benchmark credit on [0, 1]. Cost is historical USD per 1,000 queries throughout, including prediction errors. Each per-query recorded dollar amount is multiplied by 1,000 before fitting. No LLM calls were made. Errors average over all query-model cells with equal weight. Quality predictions are clipped to [0, 1] and costs floored at zero. Regression retains every candidate and allows tied winners.

## Predictors and feature ablations

The mean is a separate training constant for each model. Ridge uses alpha 10 and training-fitted scaling on dense inputs. Sparse TF-IDF uses Phase 2's training-only vocabulary and IDF with LSQR. Multi-target Ridge solves independent objectives. The native multi-output forest shares splits across outputs. Histogram gradient boosting fits eleven independent estimators. Tree models use the 15 structural inputs to bound CPU and memory use. Dense MiniLM has 384 columns and combined inputs have 399. The length model uses word count.

| Quality predictor | Validation MAE | RMSE | Max-quality score | Recorded cost | Math holdout RMSE |
|---|---:|---:|---:|---:|---:|
| Mean | 0.3818 | 0.4235 | 0.7722 | 3.3147 | 0.2546 |
| Ridge, structural | 0.3544 | 0.4086 | 0.7724 | 2.9447 | 0.4603 |
| Ridge, TF-IDF | 0.3323 | 0.3921 | **0.7756** | 2.7247 | 0.2717 |
| Ridge, semantic | 0.3325 | 0.3976 | 0.7685 | 2.5657 | 0.3476 |
| Ridge, combined | 0.3298 | 0.3961 | 0.7700 | 2.5131 | 0.3216 |
| Forest, structural | **0.3245** | **0.3913** | 0.7751 | 2.8405 | 0.2576 |
| Boosting, structural | 0.3278 | 0.3916 | 0.7741 | 2.8013 | 0.2351 |

| Cost predictor | Validation MAE | RMSE | Math holdout RMSE |
|---|---:|---:|---:|
| Mean | 0.5882 | 1.3432 | 2.7875 |
| Ridge, words | 0.4067 | 1.0947 | 2.4087 |
| Ridge, structural | 0.1550 | 0.6359 | 1.3431 |
| Forest, structural | 0.0931 | 0.4580 | 2.0925 |
| Boosting, structural | 0.0937 | **0.4321** | 1.9086 |
| Boosting, log1p cost | **0.0897** | 0.4588 | 1.8936 |

The direct cost booster won on RMSE. Applying expm1 after fitting log1p improved MAE but worsened RMSE, consistent with less emphasis on expensive misses. No retransformation bias correction was applied. The shared forest minimized quality prediction RMSE but TF-IDF routed slightly better. These metrics answer different questions. Comparing forests and boosters also changes the algorithm, so this experiment cannot isolate the effect of sharing tree structure.

## Validation policy replay

The forest and direct booster were selected separately by validation RMSE. The configured $0.50 limit is an illustrative average spending target. Among their 11 policies, select the highest validation score whose **recorded mean** fits that target. At decision time only predictions are available. Each penalty maximizes predicted quality minus the penalty times predicted cost. Caps maximize predicted quality among affordable candidates. Ties prefer lower predicted cost, then column order. With no feasible candidate the cheapest prediction wins and the predicted violation is counted.

Fixed choices minimize training mean cost or maximize training mean quality. They selected Mistral 7B and GPT-4 preview. Uniform random is an exact expectation. The oracle takes the least costly candidate among realized best scores, including all-zero rows. It is infeasible at decision time. Regret is oracle score minus achieved score. Optimal credits every exact top-score tie. Savings use GPT-4 as the denominator.

| Policy | Quality | Recorded cost | Savings | Regret | Optimal |
|---|---:|---:|---:|---:|---:|
| Cheapest | 0.3077 | 0.0457 | 98.62% | 0.6002 | 31.61% |
| Strongest | 0.7722 | 3.3147 | 0% | 0.1357 | 81.17% |
| Uniform | 0.5164 | 0.8356 | 74.79% | 0.3914 | 54.80% |
| Oracle | 0.9078 | 0.2710 | 91.82% | 0 | 100% |
| Forest maximum | 0.7751 | 2.8405 | 14.31% | 0.1328 | 82.46% |
| TF-IDF maximum | 0.7756 | 2.7247 | 17.80% | 0.1322 | 82.77% |
| Penalty 0.01 | 0.7657 | 1.2559 | 62.11% | 0.1421 | 81.43% |
| Penalty 0.03 | 0.7625 | 0.9325 | 71.87% | 0.1454 | 81.05% |
| Penalty 0.10 | 0.7398 | 0.5778 | 82.57% | 0.1680 | 78.76% |
| Penalty 0.30 | 0.6689 | 0.1811 | 94.54% | 0.2390 | 69.74% |
| Penalty 1.00 | 0.6483 | 0.1231 | 96.28% | 0.2596 | 66.59% |
| Selected cap 1.00 | 0.7103 | 0.4490 | 86.46% | 0.1975 | 75.90% |

| Per-query cap in scaled units | Quality | Predicted mean | Recorded mean | Predicted over cap | Actually over cap |
|---|---:|---:|---:|---:|---:|
| 0.10 | 0.4919 | 0.0797 | 0.0792 | 5.61% | 7.04% |
| 0.25 | 0.6507 | 0.1366 | 0.1366 | 0% | 1.22% |
| 0.50 | 0.6723 | 0.2085 | 0.2087 | 0% | 4.23% |
| **1.00** | **0.7103** | **0.4528** | **0.4490** | **0%** | **1.95%** |
| 2.00 | 0.7494 | 0.7181 | 0.7168 | 0% | 0.21% |

A cap of 1.00 means $0.001 for an individual query. It offers no hard guarantee. Yi 34B was the best fixed candidate below the mean spending limit (0.6468 at $0.1853). Penalty 0.30 achieved 0.6689 at $0.1811, improving both dimensions on validation. The discrete frontier compares all fixed models, uniform selection and evaluated learned policies, excluding the oracle and duplicate baseline aliases. It does not optimize randomized mixtures.

![Validation frontier](phase3/frontier.png)

A paired bootstrap resampled digit-masked prompt groups 1,000 times. TF-IDF maximum versus GPT-4 gained 0.00344 with a percentile interval of [−0.00017, 0.00728]. The forest gained 0.00288 [−0.00026, 0.00596]. These intervals condition on fitted predictors, omit model-selection uncertainty and cannot account for all template dependencies. They are exploratory. See [paired differences](phase3/paired.csv) and [all validation routes](phase3/validation_routes.csv).

## Generalization and failure modes

The Phase 2 near-pair heuristic checks blocked word-trigram Jaccard overlap at 0.85. Shared template means matching a normalized first or last 12-token span. The audit here uses training and validation only. All 34 near matches also had template overlap.

| Validation group | Rows | Forest RMSE | Selected cap score | Recorded cost | Strongest score |
|---|---:|---:|---:|---:|---:|
| Near match | 34 | 0.3952 | 0.4853 | 0.2273 | 0.4338 |
| No near match | 5,775 | 0.3913 | 0.7116 | 0.4503 | 0.7742 |
| Template overlap | 5,631 | 0.3922 | 0.7152 | 0.4525 | 0.7781 |
| Neither overlap | 178 | 0.3600 | 0.5542 | 0.3377 | 0.5865 |

TF-IDF maximum scored 0.7816 with shared templates versus GPT-4's 0.7781. On 178 unmatched prompts both scored 0.5865. Forest maximum fell to 0.5809 there. Small cohorts, different difficulty and common answer formatting limit causal interpretation. Near-duplicate detection is incomplete.

MiniLM Ridge RMSE was 0.3702 on 1,612 truncated prompts and 0.4076 on 4,197 shorter ones. The training-mean predictor also did better on long prompts (0.3879 versus 0.4364). Semantic improvement over mean was therefore smaller on truncated rows (0.0177 versus 0.0288). TF-IDF used the complete text and achieved 0.3639 and 0.4025 respectively. This comparison cannot separate lost context from task mix. A matched full-context encoding would be needed. See [all slices](phase3/slices.csv).

### Held-out benchmark within training

Withhold the 4,749 grade-school math queries, remove matching digit groups from fitting, and train on the remaining 18,638 rows. Refit TF-IDF, scalers, regressors and fixed choices on that subset. Frozen pretrained embeddings and deterministic statistics require no fitting. The evaluation uses the operating point selected on ordinary validation. Other holdout models are reported diagnostically. This is a single distribution-shift stress test. Ordinary validation contains math, so it is not an independent benchmark-blind final estimate.

| Math-only policy | Quality | Predicted cost | Recorded cost |
|---|---:|---:|---:|
| Strongest | 0.6582 | — | 8.5530 |
| Uniform | 0.5617 | — | 2.0278 |
| Oracle | 0.7487 | — | 0.5467 |
| Forest maximum | 0.6458 | 3.3646 | 7.8344 |
| TF-IDF maximum | 0.6582 | 3.6722 | 8.5530 |
| Selected cap | 0.5335 | 0.2347 | 0.3238 |

Forest quality RMSE was worse than the training mean on math. The cap lost to uniform on quality while spending less. The booster underestimated expensive math responses and lost to structural Ridge on cost RMSE. These failures are consistent with a changed relationship between input structure and generation length. Output lengths were never features. See [held-out routes](phase3/ood_routes.csv).

## Reproduction and next decision

Seed 42, Ridge alpha 10, 40 forest trees with depth limit 12 and minimum leaf size 15, and 60 histogram boosting rounds with 15 leaves and no early stopping. Full [configuration](../configs/phase3.json), [validation fit statistics](phase3/validation_regression.csv), [math fit statistics](phase3/ood_regression.csv), [per-model validation errors](phase3/validation_per_model.csv) and [math errors](phase3/ood_per_model.csv) are included. Main estimator fits totaled 24.39 seconds and 16,936,827 serialized bytes. The math fits totaled 19.83 seconds and 14,896,987 bytes. This excludes vectorization, feature generation and replay.

Warm CPU prediction for both selected regressors plus the decision took 34.38 ms median and 42.29 ms p95 for single requests over 100 trials. The decision alone took 0.28 ms median. A batch of 128 took 52.81 ms median over 20 trials. [Timings](phase3/latency.csv) exclude feature extraction, disk loading and LLM calls. Hardware and runtime affect results.

**Proceed to Phase 4 research with safeguards.** Retain the structural forest and direct booster as budget baselines and TF-IDF Ridge as the high-quality comparator. Include structural cost Ridge under shift. Prioritize budget calibration and repeated benchmark holdouts before claiming reliable savings. The frozen test set remains reserved. No production guarantee follows from these development results.
