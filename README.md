# SA-RAG

An asynchronous retrieval-augmented generation project that ingests benchmark
corpora into a Neo4j knowledge graph, answers multi-hop questions, and evaluates
the answers. The repository includes dataset adapters for TwoWikiMultiHop and
MuSiQuE, graph ingestion, several retrieval pipelines, evaluation metrics, and an
Optuna tuning script.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (or pip)
- A running [Neo4j](https://neo4j.com/) 5.x database with the APOC and Graph
  Data Science plugins enabled
- An [Ollama](https://ollama.com/) server reachable through its
  OpenAI-compatible API
- The benchmark data files listed under [Datasets](#datasets)

The current `src/configs.py` defaults to the Ollama models `gemma3:27b` for
generation and `qwen3-embedding:0.6b` for embeddings. Pull the models configured
for your run before starting:

```bash
ollama pull gemma3:27b
ollama pull qwen3-embedding:0.6b
```

## Configure

`src/configs.py` reads these environment variables when it is imported:

| Variable | Purpose | Example |
| --- | --- | --- |
| `LLM_BASE_URL` | OpenAI-compatible Ollama endpoint | `http://localhost:11434/v1` |
| `LLM_API_KEY` | API key expected by the endpoint | `not-needed` |
| `NEO4J_NEW_URL` | Neo4j Bolt URL used by the current pipeline | `bolt://localhost:7687` |
| `NEO4J_USER` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | Set your own value |

For example, export them in your shell:

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_API_KEY="not-needed"
export NEO4J_NEW_URL="bolt://localhost:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="your-password"
```

The application does not automatically load `.env` files. If you keep these
exports in a root-level `.env` file, load it into your shell before launching:

```bash
set -a
source ../.env  # when your current directory is src/
set +a
```

Do not commit real credentials. The Docker Compose configuration supplies
container-oriented defaults; update them for your environment.

## Datasets

The standard evaluation configuration supports:

- `datasets/2wikimultihop_data.json` (`TwoWikiMultiHop`)
- `datasets/musique_data.jsonl` (`MuSiQuE`)

The tuning script uses the corresponding tuning files:

- `datasets/2wikimultihop_tuning.json`
- `datasets/musique_tuning.jsonl`

These files must be present locally. Dataset paths and benchmark selection for
standard runs are set by `RunConfigs` in `src/configs.py`.

## Install

From the repository root:

```bash
uv sync
```

Alternatively, install dependencies with pip:

```bash
pip install -r requirements.txt
```

## Run evaluation

Start Neo4j and Ollama, then run the evaluation script from `src/`:

```bash
cd src
uv run python run_eval.py
```

`RunConfigs` in `src/configs.py` controls the benchmark, question count,
concurrency, models, metrics, and pipeline list. The defaults select
TwoWikiMultiHop with 500 questions. `sample_data` and `ingest_corpus` default to
`False`, while answering and evaluation default to `True`. Before a first run,
either enable sampling and ingestion in `RunConfigs` or provide the expected
sample files under `results/corpus/` and `results/questions/`; the knowledge
graph must also be ingested into the configured Neo4j database before retrieval.

The active pipeline list is `RAG_PIPELINES` in `src/configs.py`. It currently
contains one spreading-activation pipeline; add or enable other pipeline
instances there to compare retrieval strategies.

Answer files, evaluation metrics, and HTML dashboards are written under
`results/answers/` and `results/evaluation/`. The sample corpus and QA file paths
are also configured in `RunConfigs`.

## Run with Docker Compose

The Compose stack starts two Neo4j databases and the application container. It
uses the second database URL (`NEO4J_NEW_URL`) for the active pipeline and points
the container at Ollama on the Docker host.

1. Start Ollama on the host and pull the required models (see
   [Requirements](#requirements)).
2. Review and update the service URLs, Neo4j credentials, and model endpoint in
   `docker-compose.yml`.
3. From the repository root, build and start the stack:

```bash
docker compose up --build
```

The application image runs `run_eval.py` from `/app/src`, and the source,
prompts, datasets, and results are mounted from the repository. Compose exposes
Neo4j's browser and Bolt ports on `7474` and `7687` for the first database, and
`7475` and `7688` for the second.

## Tune spreading-activation parameters

The Optuna script is `src/run_tunning.py` (filename as committed). It loads a
complete tuning dataset, optionally ingests it, and searches activation
parameters while maximizing DeepEval correctness. It writes the study summary
to `results/tunning/params.txt`.

Before running it, inspect and update the script's local configuration constants
for the dataset, Ollama endpoint and models, Neo4j connection, trial count, and
`RUN_INGESTION`. Do not use or commit real credentials in source code. Run it
from `src/`:

```bash
cd src
uv run python run_tunning.py
```

## Repository layout

```text
src/
  configs.py                 Standard run configuration
  run_eval.py                Sampling, ingestion, answering, and evaluation
  run_tunning.py             Optuna parameter tuning
  dataset_adapters/          TwoWikiMultiHop and MuSiQuE loaders
  ingestion/                 Chunking and Neo4j knowledge-graph ingestion
  retrieval_generation/      Retrieval and generation pipelines
  evaluation/                Answer metrics and dashboard generation
prompts/                     Extraction and answering prompts
datasets/                    Benchmark data (provide locally)
results/                     Samples, answers, metrics, and dashboards
```
