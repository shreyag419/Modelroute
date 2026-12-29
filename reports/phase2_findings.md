# ModelRoute · Phase 2 findings

**The feature tables are ready for a supervised experiment.** Query length is strongly associated with historical inference cost. Similarity in MiniLM space is a less reliable guide to which model performs best when prompts use different formats.

## Data boundary

The refactored Phase 1 notebook reproduced both Parquet tables exactly and matched all four existing CSV reports. Phase 2 preserved every original test ID. GroupShuffleSplit with seed 42 sampled 20% of the original training groups for validation. Group keys collapse case and whitespace and replace each digit run with a # to keep number variants together. This can also group unrelated prompts. The training and validation counts reflect groups of unequal size.

| Split | Queries | Query-model pairs |
|---|---:|---:|
| Train | 23,387 | 257,257 |
| Validation | 5,809 | 63,899 |
| Frozen test | 7,301 | 80,311 |

Every row has 11 quality and 11 cost targets. Only joined query text enters the three representations. IDs serve alignment. The fitted TF-IDF vocabulary and IDF, PCA, correlations and neighbor comparisons use training data only. Validation and test targets were retained and checked for integrity. No predictive evaluation used either split.

## Overlap audit

No case- and whitespace-normalized duplicate crosses any split. No digit-masked group crosses training and validation. The frozen test set still contains 81 queries matching training digit patterns and 8 matching validation patterns.

For prompts with at least 12 whitespace tokens, the audit generated candidate pairs sharing a six-token window at the beginning, middle or end. It skipped buckets above 100 occurrences and counted nonidentical normalized texts with word-trigram Jaccard similarity of at least 0.85. It found 283 train–validation pairs involving 34 validation queries and 350 train–test pairs involving 43 test queries. These are possible overlaps. Short prompts, paraphrases and large template families can escape this heuristic. Generic formatting can inflate overlap.

Of the 5,809 validation rows, 2,533 share their first 12 tokens with training and 4,264 share their last 12. A common four-choice answer suffix alone occurs verbatim after whitespace normalization in 16,365 training rows. The split measures within-benchmark transfer and cannot establish generalization to unfamiliar tasks. See [cross-split counts](phase2_overlap.csv). No test records were reassigned.

## Representation and compute

The run used [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, the publisher’s AVX2 quantized ONNX export, ONNX Runtime 1.26.0 and tokenizers 0.23.1. The CPU encoder used four intra-op threads and length-sorted batches of 32, separately per split. The input was the exact Phase 1 text including double newlines between parts. No prompt was empty. Truncation keeps the first 254 content pieces and both special tokens. Attention-masked mean pooling and L2 normalization yield 384 float32 values per query.

The first pass took 1,389.06 seconds total, including tokenization, local weight checks, inference and matrix writes, excluding downloads and the separate CPU feature pipeline. The three embedding files occupy 56,059,776 bytes (53.46 MiB). The 30,000-column sparse TF-IDF files use 20,522,748 bytes compressed. There are 15 structural columns. Token counts are audit metadata stored separately. See [timings and truncation by split](phase2_embeddings.csv). CPU quantization can make embeddings sensitive to batch composition. The CUDA path uses full precision and was not tested here.

## Training observations

Median prompt length was 714 characters, 125 word runs and 164 WordPieces including special tokens. The 95th percentile was 307 WordPieces and the maximum was 1,058. The 256-token limit affected 6,594 training prompts (28.2%). The encoder may miss a final question or answer choices. Structural features and TF-IDF use the whole prompt. English keyword indicators are sensitive to language and format. Code fences are especially sparse.

Spearman correlation of word count with model-averaged cost was **0.854**, versus **−0.044** with model-averaged quality. Word count had opposite associations with quality for GPT-4 preview (−0.234) and Code Llama (+0.320). Task mix and response lengths can confound these associations. They do not establish causal effects or reliable routing decisions. See [distributions](phase2_distribution.csv) and [per-model associations](phase2_correlations.csv).

![Training PCA and token lengths](phase2_pca.png)

The first two PCA axes preserve about 21.9% of variance. Visible groups vary in length. Their separation is insufficient evidence of predictive value.

## Do neighbors agree on relative model quality?

For 2,000 training anchors sampled without replacement with seed 42, compare the closest cosine neighbor with one uniformly sampled eligible control per anchor. Subtract each prompt's mean quality across models before computing mean absolute difference over its 11 scores. This isolates relative model performance from overall prompt difficulty. Lower values mean closer profiles.

| Eligible comparisons | Nearest profile difference | Random profile difference |
|---|---:|---:|
| Different digit-masked text | 0.3414 | 0.3907 |
| Also exclude matching 12-token prefixes or suffixes | 0.4343 | 0.3857 |

Mean nearest cosine fell from 0.765 to 0.478 under the stricter rule. The profile advantage reversed. Removing shared edges changes the candidate population and can exclude entire tasks, so the reversal does not isolate a causal template effect. Uncentered score differences still favored neighbors slightly under the stricter rule (0.4484 versus 0.4653). These exploratory comparisons reuse neighbors, use one random draw and have no uncertainty estimates. See [pair statistics](phase2_neighbors.csv).

## Next experiment

Keep the test split frozen. Compare structural counts, TF-IDF and MiniLM on grouped validation at matched budgets. Report sensitivity to removing flagged near-duplicates and to holding out template families. Compare full-context or chunked encodings on long prompts. Preserve ties with all 11 candidate outcomes and estimate uncertainty by resampling prompt groups. Historical prices and benchmark grades require separate validation on current workloads. No router was trained.
