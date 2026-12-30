# ModelRoute · Neural routing and tie-aware ranking

**Keep TF-IDF Ridge, the structural forest and the Phase 3 cost booster as reference models.** The neural ranker scored 0.7771 on validation against 0.7757 for Ridge. Its additional $0.3266 per 1,000 queries was measurable, while its quality advantage was uncertain. It tied Ridge on held-out math and ARC Challenge and lost on HellaSwag. The most important failure was the neural spending policy on math, where it spent $8.2661 per thousand after averaging $0.4309 on validation.

## Protocol and targets

This run used 23,387 training and 5,809 validation queries, preserving 11 fractional scores and 11 historical costs per query. No frozen test outcomes entered development. The loader checks IDs, model order and embedding cache integrity. Categories serve only to define stress tests. Features are computed from input text. Recorded costs, generated responses, scores and oracle decisions never enter predictors.

Each PyTorch network uses training-only column means and standard deviations, clamps standardized inputs to ±10, then applies a 64-unit ReLU layer, dropout 0.2 and eleven linear outputs. AdamW used learning rate 0.003, weight decay 0.001, batches of 512 and at most 18 epochs. Each seed retained its lowest validation objective with improvement threshold 0.00001 and patience three. Holdout runs reset weights and preprocessing and use the previously selected epoch count per seed and variant. The validation set determined both stopping and policy selection, so estimates are optimistic. [Configuration](../configs/phase4.json) and [training records](phase4/validation_training.csv) give the settings and measured times.

### How ties enter the loss

For logits \(z_i\) and scores \(y_i\), let \(d_{ij}=y_i-y_j\). The pairwise objective over the batch and all 55 unordered pairs per query is

\[
L_r=\frac{\sum_{i<j}|d_{ij}|\log(1+\exp[-\operatorname{sign}(d_{ij})(z_i-z_j)])}
{\max(10^{-8},\sum_{i<j}|d_{ij}|)}.
\]

True ties contribute zero loss and gradient. Pure ranking uses logits for ordering, including ordering within an affordable set. Their scale has no quality interpretation, so quality errors and monetary penalties are omitted for this model. Pointwise predictions use sigmoid scores with MSE or Huber loss (delta 0.25). The joint variant uses sigmoid MSE plus 0.10 times the logit pair loss. No probability calibration is claimed. Pair accuracy is micro-averaged over unequal true scores, with half credit for tied predictions. Top-choice accuracy gives full credit for any observed winner, including all-zero ties.

## Validation results

Neural rows average outputs over seeds 42, 73 and 101 before choosing. The final column gives sample standard deviation of **individual** seed routing scores. The classical rows reuse the latest local Phase 3 estimators. Their last decimals can differ from the original Phase 3 report.

| Maximum-score predictor | MAE | RMSE | Pair accuracy | Routed score | USD/1K | Optimal | Seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Structural forest | .3245 | .3913 | .7925 | .7751 | 2.8405 | .8246 | — |
| TF-IDF Ridge | .3323 | .3921 | .7925 | .7757 | 2.7238 | .8279 | — |
| Format and length MSE | .3428 | .3993 | .7912 | .7731 | 3.1755 | .8168 | .00025 |
| Structural MSE | .3350 | .3947 | .7922 | .7746 | 2.9997 | .8234 | .00050 |
| Semantic MSE | .3271 | .3927 | .7914 | .7767 | 3.0517 | .8196 | .00173 |
| Chunked semantic MSE | .3279 | .3927 | .7909 | .7768 | 3.0923 | .8199 | .00102 |
| Combined MSE | .3257 | .3915 | .7908 | .7759 | 2.8233 | .8229 | .00166 |
| Combined Huber | .2799 | .4221 | .7899 | .7725 | 2.6175 | .8230 | .00194 |
| Combined pairwise | — | — | .7908 | .7771 | 3.0504 | .8234 | .00093 |
| Combined joint | .3214 | .3923 | .7907 | .7764 | 2.8979 | .8239 | .00297 |

Huber minimized absolute error but had the largest RMSE among neural quality regressors. The joint loss had the highest seed variability. Early validation plateaus in semantic networks coincided with continuing training improvement. Ranking the top candidate well and ordering every pair correctly are distinct objectives. [Individual and ensemble metrics](phase4/validation_metrics.csv) include all runs.

![Training and validation losses](phase4/learning.png)

### Cost and operating points

The structural cost MLP predicted log1p of USD per thousand via softplus, then applied expm1. Its validation MAE/RMSE was 0.1115/0.5801 versus 0.0937/0.4321 for direct histogram boosting. All policy comparisons therefore use the Phase 3 booster or its split-specific refit.

The score-focused choice maximizes validation quality among neural maximum policies. The spending choice maximizes validation quality among neural policies with recorded mean cost at most $0.50 per thousand. Penalty policies maximize predicted quality minus λ times predicted cost. Cap policies choose within a predicted per-query limit, falling back to minimum predicted cost if infeasible. Equal predicted scores favor cheaper predictions, then stable candidate order. One scaled dollar means $0.001 per individual request. Realized violations count individual requests above that limit. The spending selection criterion and an individual cap are different constraints.

| Validation policy | Score | USD/1K | Regret | Optimal | Actual cap violations |
|---|---:|---:|---:|---:|---:|
| Cheapest fixed Mistral 7B | .3077 | .0457 | .6002 | .3161 | — |
| Strongest fixed GPT-4 preview | .7722 | 3.3147 | .1357 | .8117 | — |
| Uniform expectation | .5164 | .8356 | .3914 | .5480 | — |
| Hindsight oracle | .9078 | .2710 | 0 | 1 | — |
| Forest penalty 0.10 | .7398 | .5778 | .1680 | .7876 | — |
| Forest cap 1.00 | .7103 | .4490 | .1975 | .7590 | 1.95% |
| Ridge cap 1.00 | .7082 | .4379 | .1996 | .7547 | 1.96% |
| Ranker cap 1.00 | .7090 | .4324 | .1989 | .7583 | 1.93% |
| Selected Huber penalty 0.10 | .7151 | .4309 | .1928 | .7636 | — |
| Selected ranker maximum | .7771 | 3.0504 | .1308 | .8234 | — |

Fixed choices use training means. The infeasible oracle pays the cheapest recorded cost among top scores. Regret is the mean gap from that maximum. The [policy table](phase4/validation_routes.csv) includes all penalties, caps, predicted and observed spending, and the discrete nondominated set excluding the oracle.

For a stronger retrospective comparator, linearly interpolate **costs and scores in original units** for every pair of fixed policies. Choose the highest expected score achievable at or below each router's mean spend, allowing a single cheaper model. These are exact expectations of query-independent lotteries. The weights use aggregate outcomes solely for descriptive comparison. No held-out outcome chooses a model for a request.

- At $0.4309, a mixture with 7.85% GPT-4 and the balance Yi scored 0.6566. Allowing lotteries over classical routers as well raised the comparator to 0.7140, just below Huber's 0.7151.
- At $3.0504, 91.55% GPT-4 and the balance Yi scored 0.7616. Ridge alone scored 0.7757 at lower spend.

### Paired uncertainty

Percentile intervals resample normalized digit-masked groups with replacement 1,000 times, keeping the same paired queries and weighting by query count. Intervals condition on the fitted models. They exclude selection uncertainty, training reruns and unobserved template dependencies. Multiple comparisons are exploratory.

| Validation difference | Change in score | 95% interval |
|---|---:|---:|
| Ranker minus Ridge | +.00142 | [−.00182, +.00473] |
| Ranker minus forest maximum | +.00202 | [−.00139, +.00541] |
| Ranker minus GPT-4 | +.00491 | [+.00232, +.00758] |
| Joint minus combined MSE | +.00047 | [−.00138, +.00236] |
| Huber penalty minus forest cap | +.00478 | [−.00326, +.01253] |
| Chunked minus truncated | +.00017 | [−.00151, +.00198] |

The ranker cost $0.3266 more than Ridge [0.2933, 0.3632]. Huber saved $0.0181 relative to the selected Phase 3 cap [0.0022, 0.0340]. See [paired results](phase4/validation_intervals.csv).

## Generalization

Each benchmark stress test holds out a category inside the original training partition. The fit side excludes matching digit-masked groups. All MLPs, normalization buffers, TF-IDF vocabulary and IDF, Ridge, forest and booster were fitted afresh. Phase 2 MiniLM is frozen. Its quantized embeddings were cached within the original split, so original batch composition may slightly affect their values. The previously chosen operating points were carried forward without retuning. Ordinary validation contains these benchmark types, so this is a transfer diagnostic rather than a blind estimate for new domains.

| Cohort (fit / evaluation) | GPT-4 | Ridge max | Rank max | Forest cap score / USD | Huber penalty score / USD |
|---|---:|---:|---:|---:|---:|
| Validation (23,387 / 5,809) | .7722 | .7757 | .7771 | .7103 / .4490 | .7151 / .4309 |
| Math (18,638 / 4,749) | .6582 | .6582 | .6582 | .5335 / .3238 | .6549 / 8.2661 |
| HellaSwag (16,931 / 6,456) | .8414 | .8412 | .8389 | .6611 / .2744 | .5765 / .3592 |
| ARC Challenge (22,451 / 936) | .9626 | .9626 | .9626 | .8814 / .4078 | .8590 / .2350 |

- **Math:** Huber spent $8.2661 versus a prediction of $3.5514. It failed the illustrative average spending target by more than 16 times. The neural cost model reduced RMSE from 1.909 to 1.413 here, yet still had substantial error. [Math replay](phase4/grade-school-math_routes.csv)
- **HellaSwag:** The ranker lost 0.0023 to Ridge [−0.0037, −0.0012]. Huber lost 0.0846 to the forest cap while spending more. A fixed lottery at Huber's spend reached 0.7559. Neural cost RMSE was 0.111 versus 0.080 for boosting. [HellaSwag replay](phase4/hellaswag_routes.csv)
- **ARC:** Huber spent less than the forest cap but lost 0.0224 score. Its 0.8590 also trailed a fixed lottery at that spend (0.8736). Neural cost RMSE was 0.074 versus 0.090 for boosting. [ARC replay](phase4/arc-challenge_routes.csv)

![Development frontiers](phase4/frontiers.png)

### Formatting and truncation

The eight-column format control uses length, sentence and word statistics, punctuation, line breaks, list markers and question marks. It achieved 0.7731, close to full structural features at 0.7746. The Phase 2 edge and near-duplicate tests marked 5,631 validation queries. On these the ranker scored 0.7831 versus Ridge 0.7817. On the 178 remaining queries both scored 0.5865, matching GPT-4. Semantic MSE reached 0.6034 there versus 0.5865 for format alone. The small subset and task mix prevent separating semantic content from formatting causally. Embeddings also encode formatting.

Chunking reuses the first 254 WordPieces, encodes every remaining non-overlapping window with special tokens, weights unit vectors by content length and renormalizes. The cached extension took 119.9 seconds for training and 31.0 for validation. On 1,612 truncated validation rows, RMSE changed from 0.36543 to 0.36513 and quality from 0.7548 to 0.7573. Across all validation rows the gain was uncertain and cost rose $0.0406. The models were trained separately, so unchanged short-text inputs can still receive different predictions. [Slice results](phase4/slices.csv)

## Compute and recommendation

The 27 main neural fits used 41.11 seconds and 2,093,635 checkpoint bytes. Across four cohorts, 108 neural fits took 190.48 seconds, excluding feature preparation, classical refits, serialization and replay. The three ranker checkpoints total 336,651 bytes. [Per-fit records](phase4/validation_training.csv) include retained epochs, actual epochs, time and size.

| Warm single-query CPU policy | Median quality prediction ms | Median full ms | Full p95 ms |
|---|---:|---:|---:|
| TF-IDF maximum | .94 | 11.07 | 12.88 |
| Forest cap | 3.82 | 14.83 | 22.97 |
| Structural MLP | .74 | 12.47 | 29.85 |
| Chunked MLP | .81 | 35.33 | 94.15 |
| Huber penalty | .95 | 46.16 | 101.59 |
| Pairwise maximum | 1.78 | 98.31 | 295.26 |

[Latency samples](phase4/latency.csv) use the same 30 query strings after three warmups per policy. Full timing includes text processing, any MiniLM inference, prediction, cost booster and decision. Model loading and LLM calls are excluded. Measurements ran sequentially on a shared laptop. Ranker and Huber use the same input path, so the large difference in their observed feature times suggests substantial system variability. Single-query quantization may differ from cached batch inference.

**Phase 5 recommendation.** Keep Ridge for quality and the Phase 3 cap as the budget reference. Keep the ranker and Huber policy as challengers. Prioritize stress testing cost estimates, conservative overspend controls and repeated template-family holdouts before promoting either neural policy. No frozen test evaluation or later-phase implementation was performed.
