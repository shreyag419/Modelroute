# ModelRoute

An offline study of cost-aware LLM selection with RouterBench. Phase 1 establishes baseline performance. Phase 2 prepares query representations and paired targets for supervised experiments. Phase 3 fits and evaluates supervised routers using development data only. Phase 4 compares these policies with multi-output neural regression and tie-aware ranking. Phase 5 measures budget reliability and uncertainty under benchmark shift.

[Phase 1 findings](reports/feasibility.md) · [Phase 2 findings](reports/phase2_findings.md) · [Phase 3 findings](reports/phase3_findings.md) · [Phase 4 findings](reports/phase4_findings.md) · [Phase 5 findings](reports/phase5_findings.md)

![Held-out baseline trade-offs](reports/tradeoff.png)

## Phase 7 · final evaluation

Start with the [executed notebook](notebooks/07_final_evaluation.ipynb), [research report](reports/phase7_findings.md) and [model card](reports/final_model_card.md). The [prospective protocol](reports/phase7/evaluation_protocol.md) accepted TF-IDF Ridge for unconstrained quality, Q90 for balanced routing and fixed-quality pacing under the tight budget. LinUCB failed the adaptive mode criteria. The held-out queries had descriptive baselines in Phase 1.

The notebook reads archived tables without opening outcomes. For the complete local verification below, retain the original trusted artifacts and byte-identical files listed in [sha256.json](reports/phase7/sha256.json). Run from the repository root using the existing environment.

~~~sh
python -m src.modelroute.evaluation.integrity --verify
python -m src.modelroute.evaluation.statistics
python -m src.modelroute.evaluation.analysis
python -m pytest -q tests/test_phase7.py tests/test_phase6.py tests/test_phase5.py tests/test_phase4.py tests/test_phase3.py tests/test_features.py -k "not exported_artifacts"
python -m nbconvert --to notebook --execute --inplace notebooks/07_final_evaluation.ipynb
~~~

The [evaluation modules](src/modelroute/evaluation) separate the development sweep, pre-access audit, one-time frozen evaluation, statistical tests, CPU benchmark and reporting. Local trajectories and the opening marker stay in ignored artifacts/phase7. The original frozen run is guarded against accidental repetition. See the research report for reproduction in an independent workspace. Changing line endings can invalidate byte hashes.

## Phase 6 · adaptive contextual bandits

Read the [Phase 6 findings](reports/phase6_findings.md) or open the [executed notebook](notebooks/06_adaptive_contextual_bandits.ipynb). The [simulator and policies](src/modelroute/bandits) replay historical RouterBench feedback for one chosen model per arrival. In 1,150 development runs, adaptation improved reward on math at the standard budget but lost to fixed supervised routing on stationary traffic. Predicted affordability cannot guarantee the final bill.

Use the Phase 2 train and validation features, split manifest and processed queries described below. Run the Phase 5 model and routing steps first if the trusted local development and grade-school-math artifacts are missing. From the repository root with requirements installed, run

~~~sh
python -m src.modelroute.bandits.prepare
python -m src.modelroute.bandits.experiment
python -m src.modelroute.bandits.analysis
python -m pytest -q tests/test_phase6.py tests/test_phase5.py tests/test_phase4.py tests/test_phase3.py tests/test_features.py -k "not exported_artifacts"
~~~

[Settings](configs/phase6.json) include five paired seeds, exploration parameters and two pairs of per-request caps and mean spending targets, in USD per thousand. Rerun all three modules after input changes. Keep local transforms, context caches, orders and feedback traces in the ignored artifacts/phase6 directory. [Tables and figures](reports/phase6) include paired intervals, observed violations, service, recovery and CPU policy timings. For Colab, mount the project and artifacts and change to the repository root. The notebook reuses completed runs unless REBUILD is enabled. No additional packages or test outcomes are required.

## Phase 5 · uncertainty and budget reliability

Open [05_uncertainty_aware_routing.ipynb](notebooks/05_uncertainty_aware_routing.ipynb) or run the commands below in order from the project root with the virtual environment activated. See [findings](reports/phase5_findings.md), [settings](configs/phase5.json) and [locked policy](reports/phase5/locked.json).

~~~sh
python -m pip install -r requirements.txt
python -m src.modelroute.models.phase5
python -m src.modelroute.routing.phase5
python -m src.modelroute.routing.phase5_latency
python -m src.modelroute.routing.phase5_plots
python -m pytest -q tests/test_phase5.py tests/test_phase4.py tests/test_phase3.py tests/test_features.py -k "not exported_artifacts"
~~~

Use the existing Phase 2 data/processed/queries.parquet, data/features/splits.csv and train and validation feature directories. Full latency measurement also uses the pinned MiniLM tokenizer and weights from data/minilm, downloaded and checked if missing. Phase 5 refits predictors from scratch and uses no frozen test outcomes. In Colab, mount the repository with these files, change to its root and install requirements.txt before imports. Restart the runtime if package versions changed. A CPU runtime suffices. Keep artifacts/phase5 and reports/phase5 when disconnecting.

The notebook reads completed runs by default. Set REBUILD to True to retrain and refresh everything after changing data, configuration or code. Under artifacts/phase5 each cohort has a roles.csv query manifest, metadata, model checkpoints, estimators.joblib, aligned predictions and calibration.joblib. Load only trusted local artifacts. The estimate-only cap path in routing/robust.py uses index -1 to indicate abstention. Check this sentinel before indexing model names. The single-text recommend function in routing/phase5_latency.py supports the measured structural policies and an optional fallback with extra embedding and ensemble inputs.

All historical costs use USD per 1,000 requests. The default per-query limit is $0.001. The separate average target is $0.50 per 1,000 arrivals. Uncertainty bounds can fail under shift. The CSV tables separate service, quality conditional on service, and spending across all arrivals.

## Phase 4 · neural routing and ranking

Run [04_neural_routing.ipynb](notebooks/04_neural_routing.ipynb) from the same project as Phase 3, or use the following commands from the root with the environment activated. Install the updated requirements first. The verified CPU run used Python 3.13 and PyTorch 2.16.0. The notebook reuses local prediction files when present. Set REFIT to True after changes to inputs, architecture or training configuration.

~~~sh
python -m pip install -r requirements.txt
python -m src.modelroute.models.phase4
python -m src.modelroute.routing.neural_eval
python -m src.modelroute.routing.phase4_plots
python -m src.modelroute.routing.phase4_latency
python -m pytest -q tests/test_phase4.py tests/test_phase3.py tests/test_features.py -k "not exported_artifacts"
~~~

For Colab, mount the project, change into its root and open notebook 04. Use the Phase 3 development files listed below plus artifacts/phase3/validation and data/minilm. If missing, create the Phase 3 estimators with the train command below. The chunk encoder downloads verified MiniLM files if absent. Use the same package versions as the saved classical estimators. Keep the frozen test directory out of the runtime. No external LLM calls or GPU are required.

[Configuration](configs/phase4.json) controls seeds, loss weight, stopping and holdouts. Phase 4 writes checkpoints with normalization buffers, candidate order and fit settings to artifacts/phase4. Load a trusted checkpoint with modelroute.models.neural.restore when src is on the import path. All trainable neural inputs are query-derived. Validation policy comparisons use the saved Phase 3 cost booster. Pure rankers provide ordered scores only. Use them for maximum or affordability-filtered selection, never as cardinal quality estimates.

See [Phase 4 findings](reports/phase4_findings.md), [learning curves](reports/phase4/learning.png) and [cost frontiers](reports/phase4/frontiers.png). The metrics CSVs separate each seed from aggregate predictions. Training tables include fit seconds and serialized bytes. Zero fit time denotes reused Phase 3 estimators. The development test command excludes the original test-dependent checks.

## Phase 3 · supervised routing

With the existing Phase 2 artifacts, run [03_supervised_routing.ipynb](notebooks/03_supervised_routing.ipynb) or use these commands from the project root in the activated environment. Avoid rerunning the earlier notebooks during supervised development because Phase 1 evaluates the original test baselines.

~~~sh
python -m src.modelroute.models.train
python -m src.modelroute.routing.evaluate
python -m pytest -q tests/test_phase3.py tests/test_features.py -k "not exported_artifacts"
~~~

Use the same project and feature files in Colab. Copy data/processed/queries.parquet, data/features/splits.csv, data/features/tfidf.joblib and the train and validation directories under data/features. Install requirements.txt in a fresh runtime and restart the kernel if required. Match the scikit-learn version used to produce the vectorizer. Neither the test directory nor the raw pickle is needed. The Phase 3 notebook runs without downloading any models.

[Configuration](configs/phase3.json) controls the seed, regressors, penalty and cap grid, illustrative mean spending limit and held-out development category. Refit after changing settings. The training module saves fitted pipelines, vectorizers, metadata and aligned predictions in artifacts/phase3/validation and artifacts/phase3/ood. The former contains models fitted on training only. Evaluation writes summary tables and selection metadata to reports/phase3. See [findings](reports/phase3_findings.md) for units, trade-offs, CPU timings and limitations.

To replay the selected structural policy on new prompts after fitting, run this Python from the project root. Only load trusted local joblib artifacts. No LLM is called.

~~~python
from src.modelroute.features.text import extract
from src.modelroute.routing.inference import recommend

features = extract(["Explain the water cycle.", "Calculate 17 times 31."])
print(recommend({"structural": features}))
~~~

The verified selection uses structural inputs for both targets. If a changed configuration selects another representation, supply aligned embeddings or TF-IDF transformed with the saved vectorizer as required by the chosen models.

## Phases 1 and 2 · local execution

Use Python 3.11–3.13. From the project root in PowerShell run

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m notebook
~~~

On macOS or Linux use `source .venv/bin/activate` after creating the environment. Select the environment's kernel. Run [01_dataset_exploration](notebooks/01_dataset_exploration.ipynb) before [02_query_features](notebooks/02_query_features.ipynb). Skip 01 when both validated Phase 1 Parquet files already exist.

For a headless run, use the activated environment from the project root.

~~~sh
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/01_dataset_exploration.ipynb
python -m src.modelroute.features.pipeline
python -m pytest -q
~~~

The pipeline command runs the same steps as notebook 02. To execute that notebook headlessly instead, use nbconvert as above with timeout -1 and the second filename. The initial CPU embedding pass may take tens of minutes. Further runs check and reuse cached embeddings. Integration tests need the generated artifacts. Run the full suite after both phases.

## Google Colab

Upload the repository as a ZIP to a Colab runtime or clone your copy. Extract the ZIP, open the notebook through Colab's upload dialog and change into the extracted project root in a setup cell, for example `%cd /content/ModelRoute`. Both notebooks import modules from src. Uploading the notebook alone is insufficient.

Use Colab's scientific stack. For a CPU runtime install the encoder dependencies before importing them.

~~~python
%pip install -q onnxruntime==1.26.0 tokenizers==0.23.1
~~~

For a CUDA runtime use a fresh session with `onnxruntime-gpu` in place of `onnxruntime`, install tokenizers and set `config["device"] = "cuda"` before calling embed in notebook 02. If required by the runtime, import torch first to load CUDA libraries. The pipeline checks for CUDAExecutionProvider. GPU uses the full-precision ONNX export and needs more memory. Lower batch_size if necessary. CPU and CUDA caches are separate by configuration and overwrite the same output names on a device change.

Keep both notebooks in the same runtime or transfer data/processed between runtimes. Save data/features and reports before disconnecting. No API keys or external inference services are needed.

## Layout and reproducibility

- [src/modelroute/data.py](src/modelroute/data.py) downloads and verifies the [official RouterBench zero-shot snapshot](https://huggingface.co/datasets/withmartian/routerbench/tree/784021482c3f320c6619ed4b3bb3b41a21424fcb), audits its schema and constructs aligned tables. The [authors' code](https://github.com/withmartian/routerbench) and [paper](https://arxiv.org/html/2403.12031v1) describe historical costs. The first run downloads about 100 MB. Pickle can execute code. Only use the trusted, pinned artifact. The SHA-256 check also runs on a local data/raw/routerbench_0shot.pkl.
- [src/modelroute/baselines.py](src/modelroute/baselines.py) selects fixed policies using Phase 1 training means and evaluates held-out baselines. reports/models.csv and categories.csv cover all queries. baselines.csv and frontier.csv cover the frozen test set. Costs in CSVs are per query.
- data/processed/queries.parquet holds ordered parts, joined text, ID, category and original split. evaluations.parquet stores all query-model pairs. Phase 2 reads only ID, text and split from queries. No ID or split enters any feature.
- [configs/phase2.json](configs/phase2.json) controls the seed, validation fraction, device and batch size. [src/modelroute/features](src/modelroute/features) contains split, audit, extraction, caching and analysis functions. The [MiniLM revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) is fixed in embeddings.py. Downloads are checksum verified.
- data/features/splits.csv records assignment. tfidf.joblib is the fitted training vectorizer. Only load trusted local joblib files. Each split directory contains ids.npy in matrix row order, structural.parquet, sparse tfidf.npz, embeddings.npy, lengths.npy, embedding.json, quality.parquet and cost.parquet. Both target tables have query IDs as index and 11 alphabetically ordered model columns. Never concatenate targets with input features.
- reports/phase2_*.csv and phase2_pca.png are regenerated by the pipeline. Markdown reports describe the verified run. Raw data, model downloads and feature matrices are Git-ignored.

## Feature contract

Use the exact Phase 1 text, joining ordered prompt parts with two newlines without rewriting case or whitespace. Empty prompts fail validation. Structural features and TF-IDF consume full text. Structural words are Unicode word-character runs. Sentence boundaries are punctuation heuristics. English keyword counts and symbols are indicators, not calibrated measures of difficulty. TF-IDF uses lowercase word unigrams and bigrams, minimum document frequency 3, up to 30,000 features, sublinear term frequency and per-row L2 normalization. The vocabulary and IDF are fitted on training only.

The pretrained WordPiece tokenizer applies its own normalization. Full lengths include CLS and SEP. Length-sorted batches use dynamic padding, attention-masked mean pooling and L2 normalization. Overlength sequences retain CLS, the first 254 content pieces and SEP. No query is dropped. Cache validation covers ordered IDs and exact text, model revision, execution parameters, runtime versions, dimensions and file checksums. The split, category, responses, scores, oracle choices and realized costs never enter the encoder.
