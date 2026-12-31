# ModelRoute

### Intelligent LLM Routing & Inference Optimization

A machine learning-powered routing platform that intelligently selects large language models based on predicted response quality, inference cost, uncertainty and budget constraints.


## Phase 10 · Optional free AI answers

In the Playground, **Route prompt** records a historical recommendation. **Route & Generate** computes a fresh preview and streams an answer from [OpenRouter's free pool](https://openrouter.ai/docs/guides/routing/routers/free-router) only if the router selects a candidate. The pool selects the execution model independently. The answer panel shows the reported execution model, elapsed generation time and available token counts. Historical scores and cost estimates apply only to the recommendation.

### Enable answers locally on Windows

After [preparing the serving bundle](#prepare-model-artifacts), start Docker Desktop. From the project folder run the following command. On first launch paste a private [OpenRouter key](https://openrouter.ai/keys) at the hidden terminal prompt. The launcher saves it in %LOCALAPPDATA%/ModelRoute/openrouter_key.txt by default, starts the generation overlay and checks that the API loaded the secret.

```powershell
python enable_answers.py
```

Use the same command for future launches. To rotate the key run `python enable_answers.py --replace`.

Open [Playground](http://localhost:8080/#Playground), choose Maximum Quality and try “Explain binary search in two sentences.” Click **Route & Generate**. Check the execution model and use **Copy**, **Regenerate** or **Stop**. A zero Balanced cap should cause abstention without sending anything. To return to routing alone run `docker compose up -d --force-recreate --wait`. For repeated launches save OPENROUTER_KEY_PATH in a local .env file or use the default extensionless secrets/openrouter_key filename.

Generating and regenerating send your prompt to OpenRouter and a provider. Use non-sensitive examples. Answers remain in page memory and never update history, budget sessions, feedback or training data. The free pool can be unavailable. There is no paid fallback. See the [operator guide](deploy/README.md#optional-free-generation) for quotas, private deployment and testing.

## Deployment

**ModelRoute recommends one of 11 historical candidates or abstains.** Generation is an opt-in step after a recommendation. The research, thresholds and selected policies remain frozen. See the [final model card](reports/final_model_card.md) and [deployment guide](deploy/README.md).

| Use | Start from the repository root | Prerequisite |
|---|---|---|
| Full local dashboard | `docker compose up --build -d --wait` | Verified files in artifacts/serving |
| Stateless demo | `docker compose -f compose.production.yaml up --build -d --wait` | Trusted ZIP in release/modelroute-p7.zip or private HTTPS source |
| Operator dashboard | Add the [private overlay](deploy/README.md#private-workspace) | Dedicated secret, hostname and storage |

For a local walkthrough visit [the playground](http://127.0.0.1:8080/#Playground) after startup. Preview an example, lower the Balanced cap to zero, then select Maximum Quality and inspect the prediction table. All costs are historical estimates.

## Overview

Not every query requires the most powerful or expensive language model.

While complex reasoning tasks may benefit from stronger LLMs, simpler requests can often be handled by less expensive alternatives. Selecting a single model for every request leads to unnecessary inference expenditure, inefficient resource utilization and limited control over operational budgets.

**ModelRoute addresses this problem through learned, query-dependent LLM selection.**

Instead of relying on static rules or external LLMs to make routing decisions, ModelRoute uses trained machine learning models to estimate candidate-level response quality and inference costs before selecting an appropriate model.

The platform combines predictive modeling, uncertainty-aware optimization, budget management and experimental adaptive learning within a complete full-stack application.

The core routing engine operates independently of external LLM APIs and does not require paid API keys.

---

## Key Results

| Metric | Result |
|---|---:|
| Balanced-mode inference cost reduction | **93.05%** |
| Maximum-quality inference cost reduction | **16.84%** |
| Balanced-mode budget violation rate | **0.151%** |
| Balanced-mode service rate | **100%** |
| Median balanced routing latency | **11.58 ms** |
| Held-out evaluation queries | **7,301** |
| Candidate LLMs | **11** |
| Sequential bandit experiments | **1,150** |
| Passing automated tests | **83** |

Cost reductions are measured against the strongest fixed-model baseline using historical RouterBench costs.

Maximum-quality routing achieved statistically noninferior quality, while balanced routing achieved greater cost savings with a measurable quality trade-off.

---

## Features

### Intelligent Model Routing

- Query-dependent LLM selection using trained ML predictors.
- Candidate-level quality and inference cost estimation.
- Multiple optimization strategies.
- Conservative cost estimation through quantile regression.
- Explicit abstention when estimated budget requirements cannot be satisfied.
- Candidate comparisons and model-derived decision factors.

### Budget Management

- Persistent, isolated budget sessions.
- Cumulative spending tracking.
- Configurable spending limits and request horizons.
- Budget-aware model selection.
- Dynamic spending allocation through fixed-quality pacing.
- Separate tracking of estimated and observed expenditure.

### Uncertainty and Reliability

- Fractional quality calibration.
- Quantile-based cost prediction.
- Conformal prediction bounds.
- Ensemble disagreement analysis.
- Distribution-shift detection.
- Adaptive cost recalibration.
- Coverage and budget violation monitoring.

### Research and Experimentation

- Contextual bandit algorithms.
- Sequential feedback simulation.
- Cost-quality Pareto analysis.
- Distribution-shift experiments.
- Ablation studies.
- Grouped bootstrap confidence intervals.
- Statistical hypothesis testing.
- Multiple-comparison correction.

### Full-Stack Application

- Interactive routing playground.
- Real-time ML inference.
- Model comparison dashboard.
- Request history and CSV export.
- Research visualization lab.
- Persistent budget sessions.
- REST API with interactive documentation.
- Responsive frontend.
- Docker-based local deployment.

---

## Application Preview

### Overview Dashboard

Monitor routing activity, estimated expenditure, model-selection distributions, budget utilization and inference latency.

![Overview Dashboard](docs/overview.png)

### Routing Playground

Enter a query, configure a routing strategy and inspect the selected LLM alongside predicted quality, estimated inference cost and candidate comparisons.

### Model Explorer

Explore all eleven benchmark models, compare historical performance and inspect candidate-level predictions.

### Research Lab

Explore experimental findings, statistical comparisons, calibration behavior, contextual bandit experiments and workload-shift simulations.

![Research Lab](docs/research.png)

### Request History

Inspect previous routing decisions, filter requests, analyze budget feasibility and export routing records.

### Responsive Interface

![Mobile Interface](docs/mobile.png)

---

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[React Frontend]
    B --> C[FastAPI Backend]
    C --> D[Input Validation]
    D --> E[Feature Extraction]

    E --> F[Quality Prediction]
    E --> G[Expected Cost Prediction]
    E --> H[Conservative Cost Prediction]

    F --> I[Routing Decision Engine]
    G --> I
    H --> I

    J[Routing Strategy] --> I
    K[Budget Session State] --> I

    I --> L{Routing Decision}
    L --> M[Selected LLM]
    L --> N[Explicit Abstention]

    M --> O[Routing Response]
    N --> O

    O --> P[Frontend Visualization]
    O --> Q[Request Logs and Analytics]

    Q --> R[(SQLite Database)]
    R --> K
```

The architecture separates feature extraction, predictive modeling, routing optimization and application serving.

Trained artifacts are loaded during backend initialization, allowing the inference service to execute routing decisions without retraining models for individual requests.

---

## Routing Strategies

ModelRoute provides three validated routing strategies.

| Strategy | Selected Policy | Objective |
|---|---|---|
| Maximum Quality | TF-IDF Ridge | Maximize predicted response quality |
| Balanced | Quantile Q90 | Balance quality with conservative cost estimation |
| Budget Saver | Fixed-quality pacing | Optimize quality under cumulative spending constraints |

### Maximum Quality

Selects the candidate model with the highest predicted response quality.

This strategy prioritizes quality over spending and does not enforce user spending constraints.

### Balanced

The default routing strategy.

Uses conservative quantile-based cost estimates to filter candidate models before selecting an appropriate model based on predicted quality.

Designed for workloads where both inference quality and spending reliability matter.

### Budget Saver

Maintains session-level budget state and dynamically manages spending across incoming requests.

Uses fixed-quality pacing, estimated affordability, remaining budget and workload horizon to guide routing decisions.

### Adaptive Research

Contextual bandit policies are available as experimental research components.

Although adaptive learning demonstrated benefits under certain distribution shifts, it failed the predefined final acceptance criteria for a validated application routing mode.

Consequently, adaptive LinUCB is not enabled as a standard routing strategy.

---

## Machine Learning Methodology

### Dataset

ModelRoute uses the official [RouterBench dataset](https://github.com/withmartian/routerbench), a benchmark designed for evaluating multi-LLM routing systems.

The dataset provides query-level observations across candidate language models, including benchmark quality and inference cost information.

The implementation retains fractional quality scores rather than converting all outcomes into binary correctness labels.

Dataset preparation includes:

- Query normalization.
- Missing-value handling.
- Feature extraction.
- Candidate-level target construction.
- Group-aware data partitioning.
- Training and calibration isolation.
- Leakage prevention.
- Held-out evaluation.

Generated responses, recorded outcomes and benchmark category labels are excluded from runtime routing features.

### Feature Engineering

The routing system represents incoming queries through textual and structural features.

These include TF-IDF representations and query-derived structural characteristics.

Feature preprocessing is fitted on eligible training partitions and reused during inference.

### Predictive Modeling

Multiple supervised learning approaches were implemented and evaluated.

| Model | Responsibility |
|---|---|
| TF-IDF Ridge Regression | Quality prediction and maximum-quality routing |
| Random Forest | Fractional quality estimation |
| Histogram Gradient Boosting | Expected inference cost prediction |
| Quantile Regression | Conservative inference cost prediction |
| Neural Ranking Models | Experimental candidate ranking |
| Ensemble Models | Prediction disagreement and uncertainty analysis |

Model selection is based on empirical evaluation rather than algorithmic complexity.

### Cost-Aware Routing

For a query \(x\) and candidate model \(m\), the routing system estimates:

- Predicted response quality.
- Expected inference cost.
- Conservative inference cost.
- Estimated affordability.

The balanced routing objective can be expressed as:

```text
Select the candidate with maximum predicted quality
subject to its conservative estimated cost
satisfying the configured per-request budget.
```

If no candidate satisfies the estimated affordability requirement, the router can explicitly abstain.

Predicted affordability is not equivalent to a guaranteed provider spending limit.

### Uncertainty Estimation

ModelRoute investigates several approaches for estimating predictive uncertainty:

- Isotonic regression.
- Marginal conformal prediction.
- Simultaneous conformal prediction.
- Quantile regression.
- Random Forest disagreement.
- Neural ensemble disagreement.
- Semantic unfamiliarity detection.

Conservative cost estimation substantially reduced observed budget violations.

However, quality calibration did not consistently improve prediction accuracy, and simultaneous conformal coverage proved unreliable under certain distribution shifts.

These negative findings are retained as part of the research.

### Adaptive Learning

The experimental adaptive routing environment uses contextual bandits to investigate sequential learning from selected-model feedback.

Implemented approaches include:

- Epsilon-greedy contextual routing.
- LinUCB.
- Linear Thompson Sampling.
- Supervised warm-start bandits.
- Budget-aware contextual bandits.

The simulator exposes only the selected candidate's observed quality and cost after each decision.

Experiments use actual RouterBench observations rather than fabricated benchmark outcomes.

Adaptive learning improved selected-action cost calibration under sustained distribution shift, but did not establish consistent superiority over simpler static policies at comparable spending.

---

## Experimental Evaluation

The final evaluation uses a locked evaluation protocol and a held-out partition containing 7,301 queries.

### Baseline Comparison

| Routing Policy | Quality | Cost / 1K Requests | Budget Violations |
|---|---:|---:|---:|
| Cheapest Fixed | 0.3042 | $0.0455 | 0.000% |
| Strongest Fixed | 0.7802 | $3.2974 | 75.894% |
| Uniform Random | 0.5179 | $0.8217 | 17.874% |
| **TF-IDF Ridge** | **0.7823** | **$2.7421** | 69.045% |
| Forest Budget Router | 0.7083 | $0.4351 | 1.438% |
| Huber Penalty Router | 0.7042 | $0.4090 | 10.204% |
| **Quantile Q90** | **0.6757** | **$0.2290** | **0.151%** |
| Risk-adjusted Q90 | 0.6758 | $0.2296 | 0.151% |
| Fixed-quality Pacing | 0.6718 | $0.2111 | 0.110% |
| Greedy Adaptive | 0.6588 | $0.2070 | 0.063% |
| Budget-aware LinUCB | 0.6659 | $0.2169 | 0.085% |
| Hindsight Oracle | 0.9136 | $0.2523 | 3.424% |

Results correspond to the standard evaluation setting.

The hindsight oracle uses recorded outcomes unavailable at runtime and is included only as a research reference.

Maximum-quality routing does not enforce spending constraints.

### Final Operating Points

| Operating Mode | Quality | Cost / 1K Requests |
|---|---:|---:|
| Maximum Quality | 0.7823 | $2.7421 |
| Balanced | 0.6757 | $0.2290 |
| Budget Saver | 0.6527 | $0.1490 |

Budget Saver is evaluated under the tighter cumulative spending target.

### Cost-Quality Trade-off

Compared with the strongest fixed-model baseline:

- Maximum-quality routing reduced inference expenditure by **16.84%**, with statistically noninferior quality.
- Balanced routing reduced inference expenditure by **93.05%**, with a lower mean quality score.
- Balanced routing served every held-out request and exceeded the standard per-query cap on only 11 of 7,301 requests.

### Statistical Validation

The evaluation includes:

- 5,000 grouped bootstrap resamples.
- Paired confidence intervals.
- Prespecified noninferiority tests.
- Holm multiple-comparison correction.
- Effect-size analysis.
- Multiple random seeds.
- Spending-comparability analysis.
- Sensitivity analysis.

| Comparison | Quality Difference | 95% Confidence Interval |
|---|---:|---|
| Ridge vs Strongest Fixed | +0.00205 | [-0.00089, 0.00509] |
| Q90 vs Risk-adjusted Q90 | -0.00003 | [-0.00113, 0.00103] |
| Tight Pacing vs Cheapest Fixed | +0.34853 | [0.33577, 0.36142] |

The Ridge and Q90 comparisons established noninferiority under predefined margins, not superior quality.

---

## Distribution-Shift Analysis

The research evaluates routing behavior under stationary workloads, unfamiliar benchmark groups and changing workload compositions.

Adaptive recalibration substantially improved selected-action cost-bound coverage during mathematics distribution shift.

| Cost Estimation Approach | Selected-action Coverage |
|---|---:|
| Static Q90 | 9.27% |
| Fixed-quality Pacing | 86.78% |
| Adaptive LinUCB | 86.82% |

Despite these improvements, simultaneous coverage across all eleven candidates fell to 0% during the mathematics shift.

This demonstrates the limitations of applying calibrated prediction bounds to unfamiliar distributions.

Adaptive LinUCB also failed final spending-comparability and statistical acceptance criteria. The simpler validated policies were therefore retained for application routing.

---

## Performance Benchmarks

End-to-end CPU routing latency includes feature extraction, prediction and policy execution.

These benchmarks exclude external generation latency.

| Routing Policy | Median | P95 | P99 |
|---|---:|---:|---:|
| TF-IDF Ridge | 1.31 ms | 2.05 ms | 2.94 ms |
| Quantile Q90 | 11.58 ms | 15.91 ms | 16.77 ms |
| Fixed-quality Pacing | 52.85 ms | 65.58 ms | 70.40 ms |
| Budget-aware LinUCB | 65.55 ms | 105.14 ms | 116.22 ms |

Additional measurements:

- Loaded model artifact size: 63.8 MiB.
- Classical artifact loading time: 0.347 seconds.
- Complete artifact loading time: 0.734 seconds.
- Median LinUCB feedback update time: 0.0685 ms.

Performance measurements are hardware-dependent.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Machine Learning | Python, Scikit-learn, NumPy, Pandas |
| Predictive Modeling | Ridge Regression, Random Forest, Gradient Boosting, Quantile Regression |
| Adaptive Learning | LinUCB, Thompson Sampling, Epsilon-greedy |
| Statistical Analysis | Bootstrap, Conformal Prediction, Holm Correction |
| Backend | FastAPI, Pydantic |
| Database | SQLite, SQLAlchemy |
| Frontend | React, TypeScript, Vite |
| Styling | Tailwind CSS |
| Visualization | Recharts |
| Infrastructure | Docker, Docker Compose, NGINX |
| Testing | Pytest, Frontend Component Tests |
| CI | GitHub Actions |
| Research | Jupyter Notebooks |

---

## Repository Structure

```text
Modelroute/
├── backend/
│   ├── main.py
│   ├── inference.py
│   ├── schemas.py
│   ├── generation.py
│   ├── operations.py
│   ├── retention.py
│   ├── storage.py
│   ├── research.py
│   ├── package.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── src/
│   ├── package.json
│   ├── deploy-smoke.mjs
│   ├── smoke.mjs
│   ├── nginx.conf
│   └── Dockerfile
│
├── src/
│   └── modelroute/
│       ├── models/
│       ├── routing/
│       ├── bandits/
│       └── evaluation/
│
├── notebooks/
├── configs/
├── reports/
│   └── final_model_card.md
├── artifacts/
├── tests/
├── docs/
│   ├── overview.png
│   ├── research.png
│   └── mobile.png
│
├── .github/
│   └── workflows/
├── .env.example
├── .dockerignore
├── .gitignore
├── deploy/
├── compose.production.yaml
├── compose.private.yaml
├── compose.generation.yaml
├── compose.yaml
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python environment compatible with the repository dependencies.
- Docker.
- Docker Compose.
- Git.
- Trained ModelRoute inference artifacts.

Routing alone requires no external API key.

### Clone the Repository

```bash
git clone https://github.com/shreyag419/Modelroute.git                     
cd Modelroute
```

### Set Up the Python Environment

```bash
python -m venv .venv
```

Activate the environment.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install serving dependencies for Python 3.13. Docker-only runs can skip the virtual environment. The root requirements file is for research.

```bash
python -m pip install -r backend/requirements.txt pytest
```

### Prepare Model Artifacts

Trained artifacts are excluded from Git because of their size.

Place the private release at artifacts/modelroute-p7.zip for local use, or supply MODELROUTE_BUNDLE_URL through a trusted environment. The following commands reuse a valid cache or install the pinned files.

```bash
python -m backend.package --ensure
python -m backend.package --verify
```

Only maintainers with the original Phase 5 development artifacts can recreate this ZIP with `python -m backend.package`. Do not retrain the router to start the application.

The serving pipeline verifies the original model artifact hashes before deserialization.

Do not load model artifacts from untrusted sources.

### Start the Application

```bash
docker compose up --build -d --wait
```

Access the application:

| Service | URL |
|---|---|
| Web Application | http://127.0.0.1:8080 |


### Stop the Application

```bash
docker compose down
```

The application database is retained when stopping the containers without removing their persistent volumes.

---

## API Reference

The backend exposes a REST API for model inference, budget management, research results and application analytics.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health and readiness |
| GET | `/api/models` | Available benchmark model metadata |
| GET | `/api/policies` | Supported routing strategies |
| POST | `/api/route` | Execute ML-based routing |
| POST | `/api/compare` | Compare candidate models |
| GET | `/api/analytics` | Routing analytics |
| GET | `/api/history` | Request history |
| POST | `/api/sessions` | Create a budget session |
| GET | `/api/sessions/{session_id}` | Retrieve session information |
| POST | `/api/feedback` | Submit feedback |
| GET | `/api/research/results` | Historical experimental results |
| GET | `/api/card` | Model card |
| GET | `/api/versions` | Artifact and policy version information |

Interactive API documentation, request schemas and response definitions are available at:

```text
http://localhost:8080/docs
```

---

## Testing and Verification

Phase 9 and 10 checks focus on serving and deployment. No held-out evaluation is rerun.

```bash
python -m pytest tests/test_phase8.py tests/test_phase9.py tests/test_phase10.py -q -rs
npm --prefix frontend ci
npm --prefix frontend test
npm --prefix frontend run build
```

For browser checks use the [staging instructions](deploy/README.md). Local smoke testing with `npm --prefix frontend run smoke` writes synthetic records and refreshes screenshots. Set SKIP_SCREENSHOTS=1 to preserve images. Use a separate Compose project for these tests.

| Local verification with frozen artifacts | Result |
|---|---|
| Phase 8–10 Python tests | 19 passed, including 72 development-only parity comparisons |
| Frontend component tests | 6 passed |
| Production frontend build | Passed |
| Chrome on local Docker | Six pages, three policies and mobile workflow passed |
| Chrome on demo HTTPS | Preview, isolation, navigation and throttling passed |
| Chrome on private HTTPS | Operator authentication, logged route, history and metrics passed |

Missing private inputs cause dependent tests to skip. Check the skip reasons before certifying a release.

GitHub Actions configuration is included for continuous integration. Remote CI execution has not yet been verified.

---

## Reproducibility and Data Integrity

ModelRoute prioritizes reproducible experimentation and transparent reporting.

Research artifacts include:

- Executed Jupyter notebooks.
- Experiment configurations.
- Training and calibration split definitions.
- Baseline comparisons.
- Statistical evaluation results.
- Ablation studies.
- Artifact integrity hashes.
- Locked evaluation protocol.
- Final model card.

Normalized prompt groups are separated across relevant partitions.

Earlier descriptive held-out baseline results and test-target exports were identified during the integrity audit. No evidence was found that learned-router training or policy-selection pipelines used the held-out outcomes.

The audit also identified 89 held-out queries sharing digit-masked patterns with development observations. Exact normalized prompts remained isolated.

The final held-out partition is considered consumed and must not be reused for future model tuning.

See the [Final Model Card](reports/final_model_card.md) for additional details.

---

## Privacy and Security

- Raw user prompts are excluded from persistent request logs.
- Routing decisions and application metrics are stored separately from historical research results.
- Budget sessions maintain isolated state.
- Trained artifacts are integrity-verified before loading.
- External LLM generation is disabled by default.
- The core routing engine does not require third-party API credentials.

Keep the local profile on loopback. The Phase 9 demo supports stateless HTTPS previews with ingress limits. The private profile adds operator authentication and automatic expiry. See [operational limits and rollback](deploy/README.md#operate-and-recover) before exposing a host.

---

## Limitations

- Predictions are based on historical RouterBench observations and model versions.
- Historical inference costs may differ from current provider pricing.
- Recommended historical models may no longer be available through current APIs.
- Estimated affordability does not guarantee actual provider charges.
- Predicted quality represents estimated benchmark performance, not guaranteed correctness.
- Adaptive learning experiments use offline sequential feedback simulation.
- Conformal prediction coverage can fail under substantial distribution shift.
- Budget pacing relies on estimated costs until trusted feedback becomes available.
- The historical model selected by the router may differ from the free execution model.
- Deployment has been verified locally, not on a public cloud platform.

These limitations are explicitly documented to distinguish experimental findings from production guarantees.

---

## Future Work

- Evaluation on fresh and contemporary LLM workloads.
- Updated candidate models and provider pricing.
- Evaluate the available execution models on fresh data.
- Real-world delayed-feedback evaluation.
- Improved uncertainty estimation under distribution shift.
- Enforceable provider-side spending controls.
- Verify public DNS, certificate issuance and monitoring on the chosen host.

---

## Research Reference

ModelRoute uses the RouterBench benchmark for model routing research and evaluation.

> RouterBench: A Benchmark for Multi-LLM Routing System.

- [RouterBench Repository](https://github.com/withmartian/routerbench)
- [RouterBench Research Paper](https://arxiv.org/abs/2403.12031)

---

## Author

**Shreya Goel**

B.Tech — Computer Science and Engineering  
Jaypee Institute of Information Technology

Interested in Machine Learning, Artificial Intelligence and ML Systems Engineering.

