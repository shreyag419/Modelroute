# ModelRoute · final research model card

**Intended use** is offline comparison of routing among the eleven historical RouterBench zero-shot candidates. These are mode selections for this benchmark. There is no live service, current price validation, quality guarantee or enforceable budget cap.

## Accepted modes

| Mode | Decision | Frozen credit per arrival | USD per thousand | Conditions |
|---|---|---:|---:|---|
| Maximum quality | TF-IDF Ridge argmax | .78225 | 2.74213 | Unconstrained only |
| Balanced default | Mapped forest with Q90 filter | .67574 | .22904 | Cap $0.001, average target $0.50 per thousand |
| Budget-sensitive | Fixed-quality pacing | .65269 | .14901 | Cap $0.0005, average target $0.15 per thousand |

The [protocol](phase7/evaluation_protocol.md) defines noninferiority, spending and service gates. Maximum quality refers to the intended objective. Ridge did not establish higher quality than the strongest fixed model. Q90 served every request but exceeded the standard cap on 11 of 7,301 queries. Fixed-quality pacing met the tight terminal target in all five stationary orders. The simplest balanced mode has no cumulative controller and exceeded the tight total budget in every order.

## Inputs and state

Use the original joined prompt text. Exclude dataset IDs, benchmark names, generated answers, oracle decisions and recorded outcomes. Candidate names, order and feature order come from the locked Phase 5 development metadata. Never interpret the abstention sentinel −1 as an array index.

- **Maximum** uses the fit-only word and bigram vocabulary and eleven clipped Ridge estimates. No price filter or feedback.
- **Balanced** uses 15 query statistics, a structural quality forest and arm-specific isotonic mapping. Retain arms whose predicted 90th-percentile cost fits the cap. Maximize mapped quality and break ties by lower quantile cost. Abstain if none fit.
- **Sensitive** uses the fixed risk-adjusted forest offset and point-cost booster. Subtract a quarter of the gap to the lower quality bound and a point-cost penalty at price 0.1 plus the dual. Gate by the lower of remaining funds and the query limit. Scale cost quantiles by the clipped trailing 90th percentile of realized-to-predicted ratios from up to 100 selected calls after 20 observations. Update the nonnegative dual by .08 times scaled cost minus target inside the parentheses. Only the chosen cost is needed by this control. No online quality fitting or exploration. The shared replay path also computes MiniLM context and drift flags, which do not affect frozen quality or produce an exploration bonus here.
- Keep spend, remaining horizon, ratio history and dual separate per budget window. Reset at the start of each independent run. Rejections have zero spend, no quality observation and advance time. A last unexpected charge can overdraw the budget.

**Adaptive mode failed.** Residual LinUCB with drift-aware exploration did not clear either paired shift test and spent more than both references. Keep it for research only. Selection-specific cost scaling can recover while all-arm coverage collapses. The math-excluded stress regime had zero simultaneous coverage during the math block. A drift alarm does not authorize automatic fallback or assure safety.

## Evidence and limitations

[Final findings](phase7_findings.md) · [Candidate metrics](phase7/summary.csv) · [Benchmark slices](phase7/benchmarks.csv) · [Locked versions](phase7/sha256.json)

The development fit used 17,739 examples with separate mapping, bound and selection subsets. Evaluation used 7,301 held-out queries and five seeded replays. Phase 1 described test baselines, and prompt templates recur. The test set is now consumed. Results reflect historical prices, benchmark graders, immediate feedback and one recorded observation per action. They cannot establish safety, fairness, real user satisfaction, current provider performance or latency of external generation. Future modifications need new validation data and a fresh untouched evaluation set.
