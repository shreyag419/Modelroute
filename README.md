# ModelRoute

Phase 1 investigates the cost and quality of choosing among 11 LLMs. No router is trained. Read the [feasibility report](reports/feasibility.md) or open the [executed notebook](phase1.ipynb).

![Held-out cost and quality](reports/tradeoff.png)

## Run

**Google Colab** — Upload phase1.ipynb to [Colab](https://colab.research.google.com/). Choose a standard CPU runtime and Run all. The notebook uses preinstalled scientific packages and writes to the runtime working directory. Download any outputs you want to keep before disconnecting.

**Local** — Use Python 3.11–3.13. From this folder in Windows PowerShell run

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook phase1.ipynb
~~~

Select the environment's Python kernel and run all cells. On macOS/Linux use .venv/bin/python instead. For a headless refresh run the following in the activated environment.

~~~sh
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 phase1.ipynb
~~~

## Data and reproducibility

The [authors' repository](https://github.com/withmartian/routerbench) links to [RouterBench on Hugging Face](https://huggingface.co/datasets/withmartian/routerbench/tree/784021482c3f320c6619ed4b3bb3b41a21424fcb). The first run needs internet for the approximately 100 MB zero-shot pickle. Only run if you trust the publisher. The notebook checks SHA-256 before each load. If offline, place the same file under data/raw/routerbench_0shot.pkl. Raw and processed files are ignored by Git.

- data/processed/queries.parquet stores query_id, category, ordered parts, text and split. Join to data/processed/evaluations.parquet on query_id for model, quality and cost. The notebook verifies the long table against every source score and cost.
- reports/categories.csv and models.csv describe the full dataset. reports/baselines.csv and frontier.csv cover only the grouped holdout (seed 42). CSV costs are per query. The chart scales them to 1,000 queries using [historical benchmark estimates](https://arxiv.org/html/2403.12031v1#A1.SS1).
- The notebook refreshes the tables and chart. The written report summarizes the pinned run. The fixed policies use training means only. The oracle uses held-out outcomes solely to measure headroom.
