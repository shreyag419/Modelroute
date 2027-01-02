# ModelRoute

### Intelligent LLM Routing & Inference Gateway

**The right model. The right cost. Every query.**

An ML-powered LLM routing platform that optimizes model selection based on predicted response quality, inference cost, uncertainty and budget constraints.


## Overview

Not every query requires the most powerful or expensive language model.

Using a single LLM for every request creates unnecessary inference expenditure, inefficient resource utilization and limited control over operational budgets.

**ModelRoute solves this problem through learned, query-dependent model selection.**

Rather than relying on static routing rules or another LLM to make decisions, ModelRoute uses independently trained machine learning models to predict candidate-level response quality and inference costs.

The system combines supervised learning, quantile regression, uncertainty estimation, constrained optimization and experimental contextual bandits within a complete full-stack application.

Its core routing engine operates independently of external LLM APIs, requiring no paid API keys.

---

## Performance Highlights

| Metric | Result |
|---|---:|
| Balanced-mode inference cost reduction | **93.05%** |
| Maximum-quality inference cost reduction | **16.84%** |
| Balanced-mode budget violation rate | **0.151%** |
| Balanced-mode service rate | **100%** |
| Median balanced routing latency | **11.58 ms** |
| Candidate LLMs | **11** |
| Held-out evaluation queries | **7,301** |
| Sequential bandit experiments | **1,150** |
| Experimental routing policies | **23** |
| Passing automated tests | **83** |

Cost reductions are measured against the strongest fixed-model baseline using historical RouterBench observations.

Maximum-quality routing achieved statistically noninferior quality, while balanced routing achieved substantially greater cost savings with a documented quality trade-off.

---

## Application Preview

### Overview Dashboard

Monitor routing activity, model-selection distributions, estimated expenditure, budget utilization and inference latency.

![Overview Dashboard](docs/overview.png)

### Routing Playground

Submit custom prompts, configure optimization strategies and inspect ML-generated routing recommendations with candidate-level quality and cost predictions.

### Research Lab

Explore experimental results, cost-quality trade-offs, statistical comparisons, calibration behavior and adaptive routing simulations.

![Research Lab](docs/research.png)

### Responsive Interface

![Mobile Interface](docs/mobile.png)

---

## Core Features

### Intelligent LLM Routing

- Query-dependent model selection across 11 candidate LLMs.
- Independently trained quality and cost predictors.
- Multiple routing strategies.
- Conservative cost estimation through quantile regression.
- Candidate-level comparison and decision factors.
- Explicit abstention when estimated budget constraints cannot be satisfied.

### Budget Optimization

- Configurable per-request spending constraints.
- Persistent cumulative budget sessions.
- Dynamic spending allocation.
- Request horizon tracking.
- Budget exhaustion handling.
- Separate estimated and observed expenditure tracking.

### Uncertainty and Reliability

- Fractional quality calibration.
- Quantile-based cost prediction.
- Conformal prediction.
- Ensemble disagreement analysis.
- Distribution-shift detection.
- Adaptive cost recalibration.
- Coverage and budget violation monitoring.

### Research and Experimentation

- Contextual bandit algorithms.
- Sequential feedback simulation.
- Cost-quality Pareto frontiers.
- Distribution-shift experiments.
- Ablation studies.
- Grouped bootstrap confidence intervals.
- Statistical hypothesis testing.
- Multiple-comparison correction.

### Full-Stack Application

- Interactive routing playground.
- Model explorer.
- Research visualization lab.
- Routing analytics dashboard.
- Searchable request history.
- CSV export.
- Persistent budget management.
- REST API with interactive documentation.
- Responsive frontend.
- Docker-based local deployment.

---

## System Architecture

```mermaid
flowchart TD
    A[User Prompt] --> B[React Frontend]
    B --> C[FastAPI Backend]
    C --> D[Feature Extraction]

    D --> E[Quality Prediction]
    D --> F[Expected Cost Prediction]
    D --> G[Quantile Cost Prediction]

    E --> H[Routing Decision Engine]
    F --> H
    G --> H

    I[Routing Strategy] --> H
    J[Budget Session State] --> H

    H --> K{Routing Decision}
    K --> L[Recommended LLM]
    K --> M[Abstention]

    L --> N[Routing Response]
    M --> N

    N --> O[Frontend Visualization]
    N --> P[Request Analytics]
    P --> Q[(SQLite Database)]
    Q --> J

    L -. Planned Extension .-> R[Model Availability Resolver]
    R -.-> S[Optional LLM Execution]
    S -.-> T[Generated Response and Usage Metrics]
```

The architecture separates feature extraction, predictive modeling, routing optimization, application serving and optional external inference.

Trained model artifacts are loaded during backend initialization, enabling real-time routing without retraining models for individual requests.

The dashed components show optional answer generation.

---

## Routing Strategies

| Strategy | Algorithm | Objective |
|---|---|---|
| Maximum Quality | TF-IDF Ridge Regression | Maximize predicted response quality |
| Balanced | Quantile Q90 | Balance quality and conservative cost estimation |
| Budget Saver | Fixed-quality pacing | Manage cumulative inference expenditure |
| Adaptive Research | Budget-aware LinUCB | Investigate sequential learning under changing workloads |

### Maximum Quality

Selects the candidate model with the highest predicted response quality.

This strategy prioritizes quality and does not enforce spending constraints.

### Balanced

The default routing strategy.

Filters candidate models using conservative cost predictions before selecting an appropriate model based on predicted quality.

Designed for workloads where both response quality and spending reliability matter.

### Budget Saver

Uses persistent session state, remaining budget, workload horizon and estimated affordability to manage cumulative spending.

### Adaptive Research

Investigates contextual bandit-based routing and sequential adaptation.

Adaptive LinUCB demonstrated benefits under certain distribution shifts but failed predefined final acceptance criteria. It remains an experimental research component rather than a standard application routing mode.

---

## Machine Learning Methodology

### Dataset

ModelRoute uses the official [RouterBench dataset](https://github.com/withmartian/routerbench), a benchmark for evaluating multi-LLM routing systems.

The dataset provides query-level observations across candidate language models, including benchmark quality and inference cost information.

The preprocessing pipeline includes:

- Query normalization.
- Missing-value handling.
- Textual and structural feature extraction.
- Candidate-level target construction.
- Group-aware dataset partitioning.
- Training and calibration isolation.
- Leakage prevention.
- Held-out evaluation.

Fractional benchmark quality scores are preserved instead of converting all observations into binary correctness labels.

Generated responses, recorded outcomes and benchmark category labels are excluded from runtime routing features.

### Feature Engineering

Incoming queries are represented through textual and structural features, including TF-IDF representations and query-derived characteristics.

Feature preprocessing is fitted on eligible training partitions and reused during inference.

### Predictive Models

| Model | Purpose |
|---|---|
| TF-IDF Ridge Regression | Response quality prediction |
| Random Forest | Fractional quality estimation |
| Histogram Gradient Boosting | Expected inference cost prediction |
| Quantile Regression | Conservative cost prediction |
| Neural Ranking Models | Experimental candidate ranking |
| Ensemble Models | Uncertainty and disagreement estimation |

Multiple predictive approaches were implemented and evaluated. Final model selection is based on measured performance rather than algorithmic complexity.

### Cost-Constrained Optimization

For an incoming query, ModelRoute estimates the expected quality and inference cost of each candidate model.

The balanced routing objective is:

$$
m^*(x)=\arg\max_{m\in\mathcal{M}}\hat{q}(x,m)
$$

subject to:

$$
\hat{c}_{0.90}(x,m)\leq B
$$

Where:

- $x$ represents the incoming query.
- $\mathcal{M}$ represents the candidate model set.
- $\hat{q}(x,m)$ represents predicted response quality.
- $\hat{c}_{0.90}(x,m)$ represents the conservative Q90 cost estimate.
- $B$ represents the configured spending constraint.

If no candidate satisfies the estimated affordability requirement, the system can explicitly abstain.

Estimated affordability is not a guarantee of actual provider charges.

### Uncertainty Estimation

The research investigates several uncertainty estimation approaches:

- Isotonic regression.
- Marginal conformal prediction.
- Simultaneous conformal prediction.
- Quantile regression.
- Random Forest disagreement.
- Semantic unfamiliarity detection.

Conservative cost estimation substantially reduced observed budget violations.

However, quality calibration did not consistently improve predictive accuracy, and simultaneous conformal coverage proved unreliable under substantial distribution shift.

### Contextual Bandits

The adaptive routing environment investigates sequential learning from selected-model feedback.

Implemented approaches include:

- Contextual epsilon-greedy.
- LinUCB.
- Linear Thompson Sampling.
- Supervised warm-start bandits.
- Budget-aware contextual bandits.

The simulator reveals only the selected model's observed quality and cost after each routing decision.

A total of **1,150 sequential experiments** were conducted across 23 policies, five workloads, two spending constraints and five random seeds.

Experiments use actual RouterBench observations rather than synthetic benchmark outcomes.

---

## Experimental Results

### Baseline Comparison

The final evaluation was conducted using a locked evaluation protocol on 7,301 held-out queries across 11 candidate LLMs.

| Routing Policy | Quality | Cost / 1K Requests | Cap Violations |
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

The hindsight oracle uses recorded outcomes unavailable at runtime and is included exclusively as a research reference.

### Final Operating Points

| Operating Mode | Quality | Cost / 1K Requests |
|---|---:|---:|
| Maximum Quality | 0.7823 | $2.7421 |
| Balanced | 0.6757 | $0.2290 |
| Budget Saver | 0.6527 | $0.1490 |

Budget Saver results correspond to the tighter cumulative spending target.

### Key Findings

- Maximum-quality routing reduced inference expenditure by **16.84%** with statistically noninferior quality relative to the strongest fixed model.
- Balanced routing reduced inference expenditure by **93.05%** with a measurable quality trade-off.
- Balanced routing served every held-out request.
- Only 11 out of 7,301 balanced-mode requests exceeded the standard per-query spending cap.
- Adaptive routing did not establish consistent superiority over simpler static policies at comparable spending.

---

## Statistical Validation

The evaluation methodology includes:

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

The Ridge and Q90 comparisons establish noninferiority under predefined margins, not statistically superior quality.

---

## Distribution-Shift Analysis

ModelRoute evaluates routing behavior under stationary workloads, unfamiliar benchmark groups and changing workload compositions.

Adaptive recalibration substantially improved selected-action cost-bound coverage during mathematics distribution shift.

| Method | Selected-action Coverage |
|---|---:|
| Static Q90 | 9.27% |
| Fixed-quality Pacing | 86.78% |
| Adaptive LinUCB | 86.82% |

Adaptive LinUCB recovered after approximately 135 requests on average.

However, simultaneous coverage across all eleven candidate models fell to 0% during the mathematics shift.

The findings demonstrate that uncertainty estimates calibrated on one distribution may become unreliable under unfamiliar workloads.

Adaptive LinUCB also failed final spending-comparability and statistical acceptance criteria. Simpler validated policies were therefore retained for application routing.

---

## Inference Performance

End-to-end CPU routing latency includes feature extraction, predictive inference and policy execution.

These benchmarks exclude external LLM generation latency.

| Routing Policy | Median | P95 | P99 |
|---|---:|---:|---:|
| TF-IDF Ridge | 1.31 ms | 2.05 ms | 2.94 ms |
| Quantile Q90 | 11.58 ms | 15.91 ms | 16.77 ms |
| Fixed-quality Pacing | 52.85 ms | 65.58 ms | 70.40 ms |
| Budget-aware LinUCB | 65.55 ms | 105.14 ms | 116.22 ms |

Additional measurements:

| Metric | Result |
|---|---:|
| Loaded model artifact size | 63.8 MiB |
| Classical artifact loading time | 0.347 s |
| Complete artifact loading time | 0.734 s |
| Median LinUCB feedback update | 0.0685 ms |

Performance measurements are hardware-dependent.

---

## Application Modules

| Module | Description |
|---|---|
| Overview | Routing analytics, spending, latency and model-selection distributions |
| Playground | Interactive ML inference and candidate comparison |
| Model Explorer | Historical model performance and candidate-level predictions |
| Research Lab | Experimental results, statistical comparisons and workload simulation |
| Request History | Searchable routing logs, decision inspection and CSV export |
| Settings | Budget sessions, routing preferences, privacy and artifact versions |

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
│   ├── storage.py
│   ├── research.py
│   ├── package.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── src/
│   ├── package.json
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
├── artifacts/
├── tests/
├── docs/
├── .github/
│   └── workflows/
├── .env.example
├── .dockerignore
├── .gitignore
├── compose.yaml
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python
- Git
- Docker
- Docker Compose
- Verified trained ModelRoute inference artifacts

No external LLM API key is required for the core routing application.

### Clone the Repository

```bash
git clone https://github.com/shreyag419/Modelroute.git
cd Modelroute
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Prepare Model Artifacts

Trained inference artifacts are excluded from Git due to their size.

A fresh repository clone requires the verified trained artifact bundle or the corresponding artifact reproduction process.

Once the required artifacts are available, prepare the serving package:

```bash
python -m backend.package
```

The serving pipeline verifies artifact integrity before deserialization.

Only load model artifacts from trusted sources.

### Start the Application

```bash
docker compose up --build -d --wait
```

| Service | URL |
|---|---|
| Web Application | http://localhost:8080 |
| Interactive API Documentation | http://localhost:8080/docs |
| Backend Health Check | http://localhost:8080/health |

### Stop the Application

```bash
docker compose down
```

Persistent database volumes are retained unless explicitly removed.

---

## API Reference

ModelRoute exposes a REST API for routing inference, budget management, application analytics and research results.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application readiness |
| GET | `/api/generation` | Generation availability and public quotas when enabled |
| POST | `/api/generate` | Explicitly request a preview and streamed free answer |
| GET | `/api/models` | Candidate model metadata |
| GET | `/api/policies` | Supported routing strategies |
| POST | `/api/route` | Execute ML-based routing |
| POST | `/api/compare` | Compare candidate models |
| GET | `/api/analytics` | Routing analytics |
| GET | `/api/history` | Request history |
| POST | `/api/sessions` | Create budget session |
| GET | `/api/sessions/{session_id}` | Retrieve session information |
| POST | `/api/feedback` | Submit feedback |
| GET | `/api/research/results` | Historical experimental results |
| GET | `/api/card` | Model card |
| GET | `/api/versions` | Artifact and policy versions |

Interactive request schemas and response documentation are available at `/docs` when the application is running.

---

## Deploy on Render Free

The root Dockerfile builds React and serves it alongside FastAPI on one origin. Render terminates HTTPS and supplies `PORT` (default 10000). The existing Docker Compose profiles are separate.

1. Push the deployment files to the branch you want Render to build. In Render choose **New → Blueprint**, connect the Git repository, select that branch and use `render.yaml`. For manual setup, use the equivalent settings below. See [Render Blueprints](https://render.com/docs/blueprint-spec).
2. Make the verified `release/modelroute-p7.zip` available at a direct HTTPS download URL. For private distribution, upload just that ZIP to storage you control and create a read-only signed GET URL. Keep the URL valid through future cold starts and replace it in Render before expiry. If redistribution is authorized, a release asset URL also works. The ZIP and signed URL stay out of Git and image layers. The startup command downloads the ZIP and checks all four file hashes before loading the frozen router. HTML share pages and expired links fail startup.
3. Set `MODELROUTE_BUNDLE_URL` in the service's **Environment** settings and deploy. Open the provided `onrender.com` address and check `/health` for `status: ready` and `mode: demo`, then try Compare models. Expect 11 candidates and access to Model Explorer and Research Lab.

For a private GitHub release, attach the verified ZIP to a published release in a private repository. Set `MODELROUTE_BUNDLE_URL` to `https://api.github.com/repos/OWNER/REPO/releases/assets/ASSET_ID` for the attached ZIP. Set `MODELROUTE_BUNDLE_GITHUB_TOKEN` in Render to a fine-grained GitHub token restricted to that repository with **Contents: Read-only**. Rotate the token before it expires so future cold starts can still download the bundle.

| Render dashboard field | Value |
|---|---|
| Service | Web Service |
| Source | Your Git repository and deployment branch |
| Runtime | Docker |
| Instance type | Free |
| Root directory | Repository root (leave blank) |
| Dockerfile path | `./Dockerfile` |
| Docker build context | `.` |
| Docker command | Leave blank to use the image command |
| Health check path | `/health` |
| Persistent disk | None |
| Environment | `MODELROUTE_BUNDLE_URL` and, for a private GitHub release, `MODELROUTE_BUNDLE_GITHUB_TOKEN` |

Public demo mode runs read-only comparisons. The process-wide limit is 60 comparison or other API POST attempts per minute and 30 requests per second overall, excluding health probes. It does not use client-supplied forwarding headers, write to SQLite or call an LLM provider. Leave provider keys unset.

To enable public answers on Render, set `PUBLIC_GENERATION=1`, `OPENROUTER_API_KEY`, `UPSTASH_REDIS_REST_URL`, and `UPSTASH_REDIS_REST_TOKEN` in the service environment. Use a dedicated OpenRouter key and a private Upstash Redis database. Render uses the Cloudflare-injected client IP on public requests, and Redis keeps the daily limits across deploys and cold starts. No prompts, answers, or raw client IPs are stored in Redis.

For a password-protected workspace, set `RENDER_ACCESS=private` and set `OPERATOR_PASSWORD` to a random secret of at least 32 characters in Render. Sign in as `operator`. This mode enables the existing workspace pages and routing APIs, with generation disabled and session/history data held in `/tmp/modelroute.sqlite3`. Treat it as disposable. Free services lose local filesystem changes on restart, redeploy and idle spin-down. See [Render Free limits](https://render.com/docs/free).

For the same memory cap locally, run this from the project root in PowerShell.

```powershell
docker build -t modelroute-render .
docker run --rm -p 127.0.0.1:10000:10000 --memory=512m --memory-swap=512m --cpus=0.1 -e BUNDLE_ARCHIVE=/input/bundle.zip --mount "type=bind,source=$PWD\release\modelroute-p7.zip,target=/input/bundle.zip,readonly" modelroute-render
```

Open [the local Render build](http://127.0.0.1:10000/). In the capped Linux container, startup and 16 comparisons in batches of four peaked at about 286 MiB, with no OOM events. This includes container file cache. Confirm the remote service stays healthy after a cold start with your artifact URL. Hosting quota, artifact URL availability and Render-side memory still need monitoring after deployment.

## Testing and Verification

To test the application without rerunning the frozen research, run the commands below with the serving bundle and frontend dependencies installed.

```bash
python -m pytest tests/test_phase8.py tests/test_phase9.py tests/test_phase10.py tests/test_public.py -q -rs
npm --prefix frontend test
npm --prefix frontend run build
```

Public HTTPS browser tests use a simulated provider. See the [operator guide](deploy/README.md#public-answers) for the release checks.

### Earlier verification results

| Verification | Status |
|---|---|
| Python automated tests | 80 passed |
| Backend integration tests | 6 passed, included in Python total |
| Frontend component tests | 3 passed |
| Development routing parity | 72 comparisons passed |
| Browser end-to-end smoke test | Passed |
| Application page verification | Passed |
| Responsive layout verification | Passed |
| Frontend production build | Passed |
| Docker backend build | Passed |
| Docker frontend build | Passed |
| Docker Compose startup | Passed |
| Backend health endpoint | Ready |

One integration test was deselected to avoid unnecessary access to consumed evaluation data.

GitHub Actions configuration is included. Remote CI execution has not yet been verified.

---

## Optional AI answers

**Compare models** runs the frozen router alone. **Route & Generate** sends the prompt to [OpenRouter's free pool](https://openrouter.ai/docs/guides/routing/routers/free-router) after the router selects a candidate. The pool independently chooses an execution model. The interface distinguishes its answer, latency and reported token usage from the historical recommendation and estimates. There is no paid fallback. Generation leaves budget sessions and routing history unchanged.

For local use, run `python enable_answers.py` with Docker Desktop running. For public use, follow the [public deployment guide](deploy/README.md#public-answers). The owner configures a single server-side secret. Visitors need no key or login.

| Public safeguard | Limit |
|---|---|
| Daily attempts per visitor network | 5 per IPv4 or IPv6 /64 |
| Daily attempts across the site | 40 |
| Reset | Midnight UTC |
| Requested output per attempt | 1,024 tokens |
| Active generations | One at a time per API process |

The public Playground shows both daily balances. Shared networks share an allowance. Failed or stopped attempts count after reservation. Comparisons remain available when the quota runs out. The base demo stays comparison-only unless the operator adds `compose.public.yaml`.

---

## Reproducibility and Data Integrity

ModelRoute prioritizes reproducible experimentation and transparent reporting.

The repository includes:

- Executed research notebooks.
- Experiment configurations.
- Training and calibration definitions.
- Baseline comparisons.
- Statistical evaluation results.
- Ablation studies.
- Artifact integrity hashes.
- Locked evaluation protocol.
- Final model card.

Exact normalized prompt groups are isolated across relevant partitions.

The integrity audit identified earlier descriptive held-out baseline exposure and test-target exports. No evidence was found that learned-router training or policy-selection pipelines used held-out outcomes.

Additionally, 89 held-out queries shared digit-masked patterns with development observations.

The final held-out partition is considered consumed and must not be reused for future model tuning.

For additional information, refer to the [Final Model Card](reports/final_model_card.md).

---

## Privacy and Security

- Raw user prompts are excluded from persistent request logs.
- Historical research metrics remain separate from application-generated activity.
- Budget sessions maintain isolated state.
- Model artifacts are integrity-verified before loading.
- Core routing inference requires no third-party API credentials.
- External generation requires explicit opt-in. Avoid sensitive prompts.

The application has been verified through local Docker deployment.

See the [operator guide](deploy/README.md) for TLS, ingress limits, secrets and deployment checks.

---

## Limitations

- Predictions are based on historical RouterBench observations and model versions.
- Historical inference costs may differ from current provider pricing.
- Some benchmark LLMs may no longer be available through their original APIs.
- Predicted quality is an estimate of benchmark performance, not guaranteed correctness.
- Estimated affordability does not guarantee actual provider charges.
- Adaptive learning experiments use offline sequential feedback simulation.
- Conformal coverage can fail under substantial distribution shift.
- Budget pacing relies on estimated costs until trusted feedback becomes available.
- Authenticated provider responses and public hosting require verification on the target deployment.


## Research Reference

ModelRoute builds upon the RouterBench benchmark for multi-LLM routing research.

**RouterBench: A Benchmark for Multi-LLM Routing System**

- [Research Paper](https://arxiv.org/abs/2403.12031)
- [RouterBench Repository](https://github.com/withmartian/routerbench)

---

## Author

**Shreya Goel**

B.Tech — Computer Science and Engineering  
Jaypee Institute of Information Technology

Machine Learning · Artificial Intelligence · ML Systems Engineering
