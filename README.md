# SA-RAG

This repository contains the code used for the experiments in [“SA-RAG: Leveraging Spreading Activation for Improved Document Retrieval in Knowledge-Graph-Based RAG Systems”](#citation). It includes tools to prepare benchmark datasets, ingest their documents into a Neo4j knowledge graph, answer multi-hop questions with retrieval-augmented generation (RAG), and evaluate the answers.

The project supports the TwoWikiMultiHop and MuSiQuE datasets. It includes graph-ingestion tools, multiple retrieval and generation pipelines, evaluation metrics, and an Optuna script for tuning spreading-activation parameters.

- **Experiment data:** [Download the datasets](https://drive.google.com/drive/folders/13YKPHAS8j-MNee75selV8-WE00Fd_O8K?usp=sharing).
- **Motivational example:** [Open the analysis and visualization notebook](https://colab.research.google.com/drive/1NC20qYLiuYTmUOUEOWybwBMyu66IIGLR?usp=sharing).

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A running [Neo4j](https://neo4j.com/) 5.x database with the APOC and Graph Data Science plugins enabled
- An [Ollama](https://ollama.com/) server that provides an OpenAI-compatible API
- The benchmark and tuning data files described under [Datasets](#datasets)

By default, `src/configs.py` uses `gemma3:27b` for generation and `qwen3-embedding:0.6b` for embeddings. Pull these models into Ollama before running the evaluation:

```bash
ollama pull gemma3:27b
ollama pull qwen3-embedding:0.6b
```

The tuning script has its own model settings. By default, it uses `phi4:latest` for generation and evaluation, and `qwen3-embedding:0.6b` for embeddings. Pull those models into Ollama before tuning:

```bash
ollama pull phi4:latest
ollama pull qwen3-embedding:0.6b
```

See [Tune spreading-activation parameters](#tune-spreading-activation-parameters) for the script's configuration.

## Install

From the repository root, install the project dependencies:

```bash
uv sync
```

Or use pip:

```bash
pip install -r requirements.txt
```

## Configure

The standard evaluation script reads the following environment variables when `src/configs.py` is imported:

| Variable | Purpose | Example |
| --- | --- | --- |
| `LLM_BASE_URL` | OpenAI-compatible Ollama endpoint | `http://localhost:11434/v1` |
| `LLM_API_KEY` | API key expected by the endpoint | `not-needed` |
| `NEO4J_NEW_URL` | Neo4j Bolt URL used by the active pipeline | `bolt://localhost:7687` |
| `NEO4J_USER` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | Set this to your password |

For example, export the variables in your shell:

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_API_KEY="not-needed"
export NEO4J_NEW_URL="bolt://localhost:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="your-password"
```

The application does not load `.env` files automatically. If you store these settings in a root-level `.env` file, load it before launching the script. For example, from `src/`:

```bash
set -a
source ../.env
set +a
```

Never commit real credentials. Update any example credentials in `docker-compose.yml` before using it outside a local test environment.

## Datasets

Place the dataset files in the repository's `datasets/` directory. Standard evaluation uses:

- `datasets/2wikimultihop_data.json` — TwoWikiMultiHop
- `datasets/musique_data.jsonl` — MuSiQuE

Parameter tuning uses the corresponding tuning files:

- `datasets/2wikimultihop_tuning.json`
- `datasets/musique_tuning.jsonl`

The dataset paths and benchmark for standard runs are selected through `RunConfigs` in `src/configs.py`. The experiment data is available from the [Google Drive folder](https://drive.google.com/drive/folders/13YKPHAS8j-MNee75selV8-WE00Fd_O8K?usp=sharing).

## Run evaluation

Configure the environment, start Neo4j and Ollama, then run the evaluation script from `src/`:

```bash
cd src
uv run python run_eval.py
```

`RunConfigs` in `src/configs.py` controls the benchmark, number of questions, concurrency, models, metrics, and data-processing steps. The defaults select TwoWikiMultiHop with 500 questions. By default, sampling and graph ingestion are disabled, while answering and evaluation are enabled.

For a first run, set `sample_data=True` and `ingest_corpus=True` in `RunConfigs`. Sampling creates the question and corpus files; ingestion loads those files and adds the corpus to Neo4j. Alternatively, provide the expected sample files under `results/corpus/` and `results/questions/`, and make sure the corresponding knowledge graph is already in the configured Neo4j database.

The active pipeline list is `RAG_PIPELINES` in `src/configs.py`. It currently enables one spreading-activation pipeline. Other pipeline implementations are available under `src/retrieval_generation/` and can be added to the list for comparison.

Answer files are written to `results/answers/`. Evaluation metrics and HTML dashboards are written to `results/evaluation/metrics/` and `results/evaluation/dashboards/`, respectively.

## Run with Docker Compose

The Compose stack starts two Neo4j databases and the application container. The active pipeline uses the second database through `NEO4J_NEW_URL`. The container is configured to connect to Ollama running on the Docker host.

1. Start Ollama on the host and pull the required models (see [Requirements](#requirements)).
2. Review `docker-compose.yml` and update the Neo4j credentials, service URLs, and Ollama endpoint for your environment.
3. From the repository root, build and start the services:

   ```bash
   docker compose up --build
   ```

The application container runs `run_eval.py` from `/app/src`. The source code, prompts, datasets, and results are mounted from the repository. Neo4j Browser and Bolt ports are exposed as `7474`/`7687` for the first database and `7475`/`7688` for the second.

## Tune spreading-activation parameters

The Optuna tuning script is named `src/run_tunning.py` (spelled this way in the repository). It loads the complete tuning dataset, optionally ingests it into Neo4j, and searches spreading-activation parameters to maximize DeepEval correctness. The study summary is saved to `results/tunning/params.txt`.

The tuning script has a separate, local configuration at the top of `src/run_tunning.py`; it does not read the environment variables used by the standard evaluation script. A Neo4j instance created through [Neo4j Sandbox](https://sandbox.neo4j.com/) was used for tuning. To run the script yourself, create or select an instance, then replace the placeholder values for `NEO4J_URL`, `NEO4J_USER`, and `NEO4J_PW` in the script with that instance's connection URL, username, and password.

Also set the following Ollama connection and model variables in `src/run_tunning.py`:

```python
LLM_ENDPOINT = "..."       # Your Ollama OpenAI-compatible endpoint
LLM_API_KEY = "..."        # API key required by the endpoint
LLM_MODEL = "..."          # Generation and evaluation model
EMBEDDING_MODEL = "..."    # Embedding model
```

Review the dataset and `RUN_INGESTION` settings in the same file as well. Set `RUN_INGESTION = False` if the required graph is already ingested. Do not commit credentials. From `src/`, run:

```bash
uv run python run_tunning.py
```

## Repository layout

```text
src/
  configs.py                 Standard evaluation configuration
  run_eval.py                Dataset sampling, ingestion, answering, and evaluation
  run_tunning.py             Optuna parameter tuning
  dataset_adapters/          TwoWikiMultiHop and MuSiQuE dataset loaders
  ingestion/                 Chunking and Neo4j knowledge-graph ingestion
  retrieval_generation/      Retrieval and generation pipelines
  evaluation/                Answer metrics and dashboard generation
prompts/                     Extraction, reasoning, and answering prompts
datasets/                    Benchmark and tuning data
results/                     Samples, answers, metrics, and dashboards
```

## Citation

If you use this code in your research, please cite the paper:

```bibtex
@article{pavlovic2025leveraging,
  title   = {Leveraging Spreading Activation for Improved Document Retrieval in Knowledge-Graph-Based RAG Systems},
  author  = {Pavlovi{\'c}, Jovan and Kr{\'e}sz, Mikl{\'o}s and Hajdu, L{\'a}szl{\'o}},
  journal = {arXiv preprint arXiv:2512.15922},
  year    = {2025}
}
```
