# Phase 7 prospective lock

Created before reading Phase 7 test outcomes. Phase 1 already reported descriptive test baselines and Phase 2 exported and validated labels. This is a holdout for learned policies, with no claim of first-ever access. No signal from test outcomes may change this plan.

## Development rationale and versions

The development sweep in development.csv compares 7 static caps (0.2 to 1.5) and 7 pacing targets (0.15 to 0.50 at cap 1). Differences in mean historical USD per thousand within 3% of reference count as comparable spending. This tolerance is descriptive, chosen after development. At target .306 on excluded math, LinUCB closely matched fixed pacing at .50 with higher observed quality, but at .343 it did not reliably beat static Risk Q90. Stationary results favor static quantiles. Preserve the Phase 6 standard and tight operating conditions for the final comparison.

The immutable settings in ../../configs/phase7_locked.json and sha256.json identify exact code, Phase 2 MiniLM inputs, Phase 3 through 6 hyperparameters, Phase 5 matched refits and calibrators, Phase 6 transforms, configurations and model versions. No retraining. Candidate order follows development metadata. Use existing joined text and 256-token MiniLM first window. Static fixed arms use fit-only mean minima/maxima. Uniform uses seed + 1. Ridge maximizes TF-IDF prediction. Forest maximizes structural quality under the boosted point cap. Huber maximizes ensemble credit minus .1 times point cost. Q90 and risk_q90 maximize mapped forest quality and its .25 lower-bound adjustment under raw Q90, breaking ties by predicted expense. Oracle maximizes actual credit then minimizes cost, for hindsight only.

Sequential policies use the unchanged Phase 6 24-dimensional warm residual learner, inverse initial precision I/4 and multiplier in [1,4] from past 100 served ratios after 20 labels. Filter by adjusted Q90 and remaining funds. Price point cost at .1 plus dual, updated by .08 times excess over target and floored at zero. Fixed_paced freezes quality, greedy learns without exploration and budget adds .35 LinUCB exploration scaled by remaining pace and .35 on drift. Alarm at map-set 95th percentile forest disagreement or cosine distance, or over 20% raw misses. Abstain if no feasible action. Only chosen scalar credit and cost are revealed, immediately after selection. No state crosses trajectories.

## Population and metrics

Use all 7,301 frozen rows shuffled independently per locked seed for stationary replay with development estimators. Repeat with the unchanged Phase 6 abrupt generator, 900 non-math, 900 math and 900 non-math rows without replacement using the math-excluded regime throughout. Only offline sampling and diagnostics use benchmark labels. Run all policies at both limits. Costs in USD per thousand use cap/target 1/.5 and .5/.15. Cumulative limit is horizon times target. Report terminal overshoot with 1e-9 numerical tolerance in scaled units and prefix pacing separately.

Primary endpoint is mean fractional quality per arrival with zero on abstention. Secondary measures include served credit, actual spending and excess, service, reward (credit minus .1 times scaled cost), oracle quality regret, selected bound hits, simultaneous Phase 5 all-arm hits, exploration, CPU timings and recovery. Per-query violations and bound hits condition on service. Recovery uses the first post-change 100-arrival window with 80% service and 85% coverage sustained for 50 endpoints. Report non-recoveries. Exploratory slices include benchmark, length extremes, initial and final arrivals, errors, rejections and exclusion of digit-pattern overlaps from scoring. Preserve state on the original stream.

## Confirmation and mode gates

Five one-sided hypotheses in locked order, null mean quality difference no greater than the specified margin. Holm step-down controls the family at .05. For stationary comparisons resample digit-masked prompt groups jointly across policies and seeds, pooling all occurrences, 5,000 draws with replacement. Use percentile 95% intervals and upper-tail centered bootstrap p with plus-one correction. These are conditional on observed histories, without retraining or replaying resampled paths. For abrupt comparisons use paired seed t tests (4 df), with grouped intervals descriptive. Report paired seed intervals as order variability, not independent new data. All intervals marginal. All other comparisons exploratory.

Require adjusted p below .05. For constrained modes require every seed in the named workload and budget to serve at least 95%, exceed cap on at most 1% served and finish within budget. No substitution after failure.

1. Maximum, stationary standard, unconstrained. Accept Ridge if noninferior to strongest within .015 and spending at least 5% less. No budget promise.
2. Balanced, stationary standard. Prefer simpler Q90 if noninferior to Risk Q90 within .005 and spending at most 3% more.
3. Sensitive, stationary tight. Accept fixed_paced if better than cheapest by over .01 under tight constraints. This tests a spending envelope, not matched costs.
4. Adaptive, abrupt standard. Require LinUCB to improve by over .005 against both fixed_paced and Risk Q90, with spending within 3% of each. Otherwise leave adaptive mode unapproved.

A changed lock, group leak, misaligned ID, missing predictor or invalid outcome halts evaluation. Archive failures. Resume identical settings only for documented infrastructure failures, never replace a failing method. Preserve locked files and trajectories. No hyperparameter changes, new tests of superiority or test-driven development. Use fresh data for future changes.
