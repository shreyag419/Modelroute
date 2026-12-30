# ModelRoute

## Phase 8 · local routing console

ModelRoute recommends one of eleven historical language models from the prompt alone. A larger model can cost more without earning more benchmark credit. The console compares predicted quality, expected cost and upper cost estimates before choosing a route. No provider account, paid service or generation API is involved.

[Playground](http://127.0.0.1:8080) · [API documentation](http://127.0.0.1:8080/docs) · [Model card](reports/final_model_card.md) · [Phase 7 statistical results](reports/phase7_findings.md)

![Playground with a real unlogged prompt preview](docs/playground.png)

[Overview with four browser smoke-test requests](docs/overview.png) · [Research Lab](docs/research.png) · [Mobile layout](docs/mobile.png)

### Choose a mode

| Mode | Selection rule | Phase 7 credit per arrival | Historical USD per 1,000 |
|---|---|---:|---:|
| Balanced, default | Highest mapped forest score among Q90-affordable arms | .67574 | .22904 |
| Maximum Quality | Highest clipped TF-IDF Ridge prediction | .78225 | 2.74213 |
| Budget Saver | Risk-adjusted fixed quality, Q90 gate and cumulative pacing | .65269 | .14901 |
| Adaptive Research | LinUCB under simulated feedback, Research Lab only | Rejected | Rejected |

Balanced uses a per-request predicted cap of $1 per thousand by default ($0.001 per call) with no cumulative enforcement. Maximum rejects budget and session arguments and can be expensive. Saver requires an isolated session. Its default $0.015 total for 100 arrivals targets $0.15 per thousand with a $0.50 per thousand cap. Different settings are exploratory. A zero Balanced cap can demonstrate abstention. **These are historical estimates, never a hard limit or provider invoice.** The model roster may no longer be commercially available.

On 7,301 held-out queries, Ridge saved 16.84% relative to the strongest fixed arm. Ridge and Q90 passed their specified noninferiority tests (Holm-adjusted p = .001 each). This does not prove superior quality. Balanced exceeded the cap 11 times. Offline adaptive LinUCB failed both shift comparisons (adjusted p = .6464 and .7271) and spent more than allowed by the matched-spending rule. Simultaneous conformal coverage was zero during math shift. See the [locked protocol](reports/phase7/evaluation_protocol.md). Phase 1 exposed descriptive held-out baselines. The frozen partition is consumed. Phase 8 uses published summaries and eligible development observations only. Do not rerun frozen evaluation for the app.

### Architecture

~~~mermaid
flowchart LR
    A[React + TypeScript] --> N[NGINX or Vite]
    N --> F[FastAPI]
    F --> I[Prompt features and estimators]
    B[Verified read-only bundle] --> I
    I --> P[Q90 / Ridge / fixed pacing]
    P --> S[(SQLite via SQLAlchemy)]
    T[Trusted cost feedback] --> F
    F --> R[Published research aggregates]
~~~

- **Playground** opens a real preview of an example prompt. Preview never charges a session or writes a decision. Route prompt records a recommendation. The latency is server-side feature extraction, predictions and decision including lock wait, excluding the final database insert, HTTP transit and external generation.
- **Overview and Request History** read only the current browser workspace. Inspect a timestamp, filter decisions, or export matching records to CSV. Empty workspaces contain no sample activity.
- **Model Explorer** compares the latest logged prediction with historical means. **Research Lab** displays Phase 1–7 aggregates. Its stepper replays recorded 100-request development windows from Phase 6, not live training. **Settings** manages local defaults, sessions, model hashes and privacy information.

### Prepare trusted artifacts

Use Python 3.13 and run commands from the repository root. The Git repository excludes serialized models. An ordinary clone needs the verified private archive from the research workspace. No artifacts are downloaded automatically.

~~~sh
# On the original research workstation only
python -m backend.package

# On a fresh checkout with a trusted copy of that output
python -m backend.package --restore /path/to/modelroute-p7.zip
~~~

Packaging reads estimators.joblib, calibration.joblib and metadata.json from artifacts/phase5/development plus configs/phase7_locked.json. It stages artifacts/serving and produces artifacts/modelroute-p7.zip. Both restore and startup verify the four byte-level SHA-256 values pinned in [package.py](backend/package.py) from the Phase 7 inventory. Restore reads only the exact allowed members. Never load arbitrary joblib files. Model loading happens once per worker. A missing or incompatible bundle returns HTTP 503. Keep the original binary versions and line endings. Do not relax hashes or silently train substitutes.

### Local deployment

With the bundle staged, start Docker Desktop or Docker Engine with Compose v2. No credentials are needed.

~~~sh
docker compose up --build -d --wait
docker compose ps
# Stop without deleting the named records volume
docker compose down
~~~

Open [127.0.0.1:8080](http://127.0.0.1:8080). The API runs as a non-root user behind NGINX. Only loopback is published. Copy [.env.example](.env.example) to .env for optional Compose overrides. To run without containers, activate a virtual environment, then use two terminals.

~~~sh
python -m pip install -r backend/requirements.txt pytest
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
~~~

~~~sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
~~~

Use Node 22.17 or newer in the 22 series. Open [the development console](http://127.0.0.1:5173). The development SQLite file defaults to modelroute.sqlite3. Docker keeps its own volume. Browser storage is origin-specific.

### API usage and privacy

Use a private high-entropy UUID as X-Workspace. The browser creates and stores one automatically. The database stores its hash. Treat it as a bearer secret. Clearing browser storage loses access and does not delete the records. Raw prompt logging is disabled. Application records include timing, chosen model, all predictions, artifact/policy version, session state and optional observed cost. The API limits bodies to 64 KiB and prompts to 12,000 characters.

~~~python
import httpx
import uuid

headers = {"X-Workspace": str(uuid.uuid4())}
with httpx.Client(base_url="http://127.0.0.1:8080", headers=headers) as client:
    payload = {"prompt": "Explain why binary search requires sorted input.", "policy": "balanced", "cap": 1.0}
    result = client.post("/api/compare", json=payload).raise_for_status().json()
    print(result["selected"] or result["reason"])
    session = client.post("/api/sessions", json={"horizon": 100, "total_usd": 0.015, "cap": 0.5}).json()
    decision = client.post("/api/route", json={"prompt": payload["prompt"], "policy": "saver",
                           "session_id": session["id"]}).raise_for_status().json()
    print(decision["session"])
~~~

| Methods | Paths |
|---|---|
| GET | /health, /api/models, /api/policies, /api/versions, /api/card, /api/research/results |
| POST | /api/compare, /api/route, /api/feedback |
| GET | /api/history?limit=100&offset=0, /api/analytics |
| GET and POST | /api/sessions |
| GET | /api/sessions/{session_id} |
| POST | /api/sessions/{session_id}/reset |

The original estimator pipeline computes quality and boosted point and quantile costs. The fixed controller has no linear residual updates or exploration, so serving skips the unused MiniLM coordinates. A forest disagreement warning uses the existing calibration threshold. Risk adjustment, decision scores and chosen-price corrections follow the Phase 6 fixed policy. SQLite BEGIN IMMEDIATE serializes budget changes. Each affordable or rejected arrival within an open window advances the horizon. Exhausted sessions abstain. Reset starts a new window and retains earlier decisions.

Pacing uses point estimates as simulated costs until trusted reconciliation. This differs from the immediate actual-cost feedback in the offline study. The controller never receives invented quality. POST /api/feedback accepts decision_id and cost_usd once for a served decision, with the same workspace and an additional Authorization bearer token matching server-only FEEDBACK_TOKEN. Disabled by default. Only an operator with reliable, comparable charge records should set it. Corrections rebuild the current ledger in order without changing past choices. Observed totals cover reported calls only. A decision's session snapshot reflects routing time. GET the session for its latest balance.

### Verification and repository map

~~~sh
python -m pytest -q tests/test_phase8.py
cd frontend
npm test
npm run build
# Running Compose and installed Chrome required
npm run smoke
~~~

Local model tests require the trusted bundle. Development parity additionally needs the original research dependencies and Phase 6 development cache. [CI](.github/workflows/phase8.yml) checks artifact-free behavior, components, build and Compose. The main branch can run integrated checks with a private HTTPS archive URL in MODELROUTE_BUNDLE_URL. No bundle or secret is committed.

~~~text
backend/             API, inference, artifact verification, schemas, SQLite and Dockerfile
frontend/            React, Vite, Tailwind, Recharts, component and Chrome tests, NGINX
src/modelroute/      unchanged ML and evaluation modules
configs/ notebooks/  research settings and executed notebooks
reports/ docs/       historical findings and application screenshots
tests/               Python research and serving tests
compose.yaml         local two-service deployment
~~~

This is a local deployment. Before exposing it publicly, add authenticated accounts and authorization, TLS, request quotas, secret rotation, backups and data retention controls. SQLite serializes writes and dashboard history scales with the workspace. Test concurrency and move to a managed transactional database before scaling. Future provider integration requires explicit consent, current pricing, enforceable reservations and fresh workload evaluation. No live provider integration or public cloud deployment is included.

## Research archive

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
