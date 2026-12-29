# ModelRoute · Phase 1 feasibility

**Proceed to a supervised experiment.** On 7,301 held-out queries, another model beat the strongest fixed model on 18.29%. The cheapest matched or beat it on 40.83%, including ties at zero. That combination suggests opportunities for both quality improvements and savings. Whether prompt text predicts them remains open.

## Held-out results

| Policy | Mean score | Estimated USD / 1,000 queries |
|---|---:|---:|
| Cheapest · mistralai/mistral-7b-chat | 0.3042 | 0.0455 |
| Uniform random · exact expectation | 0.5186 | 0.8332 |
| Strongest · gpt-4-1106-preview | 0.7802 | 3.2974 |
| Oracle · cheapest among top scorers | 0.9136 | 0.2523 |

The oracle gains 0.1334 score units over the strongest model and spends 92.35% less in hindsight. It knows every answer's score and cost and charges only for the selected inference. This is an optimistic ceiling, with no routing overhead. All models scored zero on 3.38% of queries.

Five fixed policies form the measured discrete frontier in ascending cost order — Mistral 7B, WizardLM 13B, Mixtral 8x7B, Yi 34B and GPT-4 preview. Yi scores 0.6452 at $0.1858 per thousand, beating uniform random on both axes. The strongest costs about 17.7 times as much as Yi for another 0.1350 mean score. Compare future routers with competitive fixed models and budget-matched mixtures. Test-set frontier membership is descriptive and must not drive model selection.

## Evidence and limits

- The official zero-shot snapshot contains 36,497 queries across 86 evaluation names, 11 models and 401,467 measured pairs. No null cells, duplicate rows, duplicate IDs, invalid score/cost pairs or common empty response markers were found. These checks do not certify response correctness.
- All 16 repeated prompt occurrences retain their outcomes. Grouping by case and whitespace normalized text keeps all 36,481 groups disjoint across 29,196 training and 7,301 test records. Near-duplicates, shared templates and potential benchmark exposure during LLM pretraining remain risks.
- HellaSwag and grade-school math supply 47.93% of queries. Scores include partial credit and tasks use different grading conventions. Query-weighted averages depend on this mix. Historical cost estimates and versions cannot establish current production economics, latency or variability across repeated generations.
- Every candidate has a recorded outcome, supporting supervised comparisons without imputing unseen arms. On 92.66% of test queries multiple models tie for best. A single winner label would discard useful information and reward arbitrary tie-breaking.

## Next experiment

Keep all candidates and predict per-model score and expected cost from prompt text. Start with a simple text baseline. Use grouped validation inside training for feature choices and budget tuning. Never expose IDs, benchmark names, outputs, oracle choices, realized costs or scores as query features. Report quality at fixed budgets, paired uncertainty by prompt group, macro averages across tasks and performance on unseen task families. Reserve fresh evaluation data for final claims because this test set has already informed exploration.
