# TableRAG

Research project focused on table retrieval and natural language to SQL query
generation (*Text-to-SQL*), using the **WikiTableQuestions (WTQ)** and
**OTT-QA** datasets.

This repository is the code and results artifact for:

> Eduardo Da Paz Rodrigues and Luciana Bencke.
> **Evaluating Quantized Small Language Models in a TableRAG Pipeline for Table
> Question Answering.** ENIAC 2026.
> [doi:10.5753/eniac.2026.31544](https://doi.org/10.5753/eniac.2026.31544)

```bibtex
@inproceedings{rodrigues2026tablerag,
  author    = {Rodrigues, Eduardo Da Paz and Bencke, Luciana},
  title     = {Evaluating Quantized Small Language Models in a {TableRAG}
               Pipeline for Table Question Answering},
  booktitle = {Anais do XXII Encontro Nacional de Intelig\^encia Artificial
               e Computacional (ENIAC)},
  year      = {2026},
  doi       = {10.5753/eniac.2026.31544}
}
```

> **⚠️ Environment notice:** This project was developed and tested on **Linux (Ubuntu)**. All setup instructions below assume a Linux environment. If you are using Windows or macOS, some steps — particularly Ollama installation, SQLite setup, and Conda paths — may require adjustments.

---

## Overview

The project currently supports two main pipelines:

- **OTT-QA pipeline** — retrieves relevant tables given a natural language question
- **WTQ pipeline** — generates SQL from a natural language question and a table (*Text-to-SQL*)

Evaluated models include local SLMs via Ollama and larger LLMs via Together AI.

---

## Environment Setup

### 1. Create the Conda virtual environment

```bash
conda env create -f environment.yml
conda activate tablerag
```

### 2. Install SQLite3 (Ubuntu)

```bash
sudo apt-get install sqlite3
```

### 3. Download the datasets

The datasets are not redistributed in this repository. Fetch them from their
original sources (about 250 MB):

```bash
bash scripts/download_data.sh
```

### 4. Build the WikiTableQuestions database

The script below processes the dataset CSVs and generates the `wikitablequestions.db` file:

```bash
python -m src.preprocessing.build_wtq_database
```

> To rebuild the database from scratch, simply run the same command again.

---

## Models

### Local SLMs — Ollama

Install Ollama and pull the desired models:

```bash
curl -fsSL https://ollama.com/install.sh | sh

ollama pull llama3.2:3b
ollama pull deepseek-coder:6.7b
ollama pull qwen2.5-coder:7b
ollama pull gemma4:e4b
```

### LLMs via Together AI

Install the client and configure your API key in the `.env` file at the project root:

```bash
pip install together
```

Create a `.env` file at the project root if it doesn't exist yet:

```bash
cp .env.example .env
# then edit .env and paste your key
```

> **⚠️ Never commit `.env`.** It is listed in `.gitignore`. A key that reaches
> a commit is compromised even if removed later, because it stays in the Git
> history — rotate it at the provider instead of trying to scrub it.

> The pipeline reads this key automatically via `python-dotenv`. Without it, Together AI models will not work.

Available models via Together AI:

- `openai/gpt-oss-120b`
- `meta-llama/Llama-3.3-70B-Instruct-Turbo`

---

## Running the Pipelines

### Table retrieval pipeline (OTT-QA)

```bash
python -m src.pipeline.run_ottqa_pipeline
```

### Text-to-SQL pipeline (WTQ)

```bash
python -m src.pipeline.run_wtq_pipeline                     # full benchmark
python -m src.pipeline.run_wtq_pipeline --max-samples 20     # quick smoke run
python -m src.pipeline.run_wtq_pipeline \
    --models openai/gpt-oss-120b                            # one model only
```

The run is resumable: results are written after every question, and a
re-invocation skips what is already in the CSV while retrying rows flagged
`api_failure`.

### Scoring with the official WTQ metric (required)

The pipeline records a cheap inline correctness check (first result cell,
exact string match). **Do not report it.** It marks `3.0` as different from
`3`, `8754` as different from `8,754`, and cannot represent the multi-value
gold answers. Score the CSV with the official denotation metric instead:

```bash
python -m scripts.reevaluate_wtq
```

This re-executes the stored SQL read-only, compares full result sets against
the official `targetCanon` denotations, excludes API failures from the
denominator, and writes `results/summary_wtq_official.csv`.

### Running generated SQL queries (optional)

To manually inspect or execute the generated SQL queries against the database:

```bash
sqlite3 data/databases/wikitablequestions.db
```

Then run any SQL query directly in the SQLite shell:

```sql
SELECT * FROM some_table WHERE condition;
```

To exit:

```bash
.quit
```

---

## Results and Analysis

Analysis notebooks and generated results are available in the repository. The
analyses cover retrieval metrics and SQL execution accuracy across models and
prompting methods.

Reported accuracy comes from `results/summary_wtq_official.csv`
(official WTQ metric), not from the `correct` column of the raw benchmark CSV.

> **⚠️ Latency is not comparable across serving modes.** Local SLMs run
> through Ollama on the development machine; `gpt-oss-120b` and
> `llama-3.3-70b` are served by Together AI and their timings include network
> round-trip and datacenter hardware. A 70B model appearing "faster" than a
> 4B model is an artifact of where each one runs, not of model size. Compare
> latency only within a serving mode.

See [docs/AUDITORIA.md](docs/AUDITORIA.md) for the full audit of the project
and the record of what was corrected.

---

## Repository layout

```
src/            pipelines, retrieval, Text-to-SQL and evaluation code
scripts/        dataset download, re-scoring and statistical analysis
notebooks/      exploration and result analysis
results/        result tables backing the paper
docs/           project audit and resubmission notes
data/           datasets (not versioned — see scripts/download_data.sh)
```

The raw per-run dump of every model/method combination is large, so it is
tracked compressed. The analysis scripts and notebooks expect the plain CSVs,
so decompress them once after cloning:

```bash
gunzip -k results/final_benchmark.csv.gz results/error_analysis.csv.gz
```

---

## License

Code in this repository is released under the [MIT License](LICENSE). The
datasets are not redistributed and keep their own licenses — see
[scripts/download_data.sh](scripts/download_data.sh).

---

## Future Work

- Abstract the retrieval and Text-to-SQL model execution into a unified interface
- Support end-to-end execution (retrieval → SQL) for a full dataset in a single command