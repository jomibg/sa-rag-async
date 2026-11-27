import asyncio
import time
from pathlib import Path
from typing import List

import optuna

from deepeval.models import OllamaModel

from ingestion import run_ingestion
from dataset_adapters import load_corpus
from retrieval_generation import SaPipelineCot, retrieve_generate
from evaluation import execute_evaluation

# =====================================================================
# LOCAL CONFIGURATION (no configs.py / env vars / Docker assumptions)
# =====================================================================
N_TRIALS = 50
TOP_K_RESULTS = 10
CONCURRENCY = 4
DATASET = "TwoWikiMultiHop" # Choose "MuSiQuE" or "TwoWikiMultiHop"

# LLM / embeddings (local Ollama, OpenAI-compatible endpoint)
LLM_ENDPOINT = "http://172.17.0.1:11434/v1"
LLM_API_KEY = "not-needed"
LLM_MODEL = "phi4:latest"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

# Neo4j (reachable without Docker)
NEO4J_URL = "...."
NEO4J_USER = "...."
NEO4J_PW = "...."

# Prompt paths (relative to src/)
ANSWERING_PROMPT = "../prompts/answering.txt"
REASONING_PROMPT_COT = "../prompts/reasoning_cot.txt"
TEMPLATE_RE_LOC = "../prompts/re.txt"
TEMPLATE_NER_LOC = "../prompts/ner.txt"
DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"

# Whether to (re)ingest the knowledge graph; set to False when the KG is
# already present in Neo4j to skip the lengthy ingestion step.
RUN_INGESTION = True

# Fixed SA pipeline params (not tuned here)
ACTIVATION_THRESHOLD = 0.5

# =====================================================================
# Helpers
# =====================================================================
def _build_eval_model() -> OllamaModel:
    return OllamaModel(
        model=LLM_MODEL,
        base_url=LLM_ENDPOINT.rstrip("/").removesuffix("/v1"),
        temperature=0.0,
    )


def _safe_answer(a):
    if isinstance(a, Exception):
        return {"answer": "", "error": repr(a)}
    return a


def _build_pipeline(
    normalization_parameter: float,
    pruning_threshold: float,
    shared_k: int,
    k_hop: int,
) -> SaPipelineCot:
    return SaPipelineCot(
        name="sa_cot_tuning",
        neo4j_url=NEO4J_URL,
        neo4j_user=NEO4J_USER,
        neo4j_password=NEO4J_PW,
        llm_endpoint_url=LLM_ENDPOINT,
        llm_api_key=LLM_API_KEY,
        llm_model=LLM_MODEL,
        embedding_model=EMBEDDING_MODEL,
        answering_prompt=ANSWERING_PROMPT,
        reasoning_enabled=False,
        reasoning_prompt=REASONING_PROMPT_COT,
        reasoning_steps=0,
        retrieve_k=shared_k,
        activating_descriptions=shared_k,
        normalization_parameter=normalization_parameter,
        activation_threshold=ACTIVATION_THRESHOLD,
        pruning_threshold=pruning_threshold,
        k_hop=k_hop,
    )


# =====================================================================
# Performance function: evaluate the complete tuning datasets
# =====================================================================
async def performance_function(
    pipeline: SaPipelineCot,
    questions: List[str],
    golden_answers: List[str],
    eval_model: OllamaModel,
) -> float:
    answers = await retrieve_generate(
        pipeline=pipeline,
        questions=questions,
        max_concurrency=CONCURRENCY,
        show_progress=False,
        return_exceptions=True,
    )
    produced = [_safe_answer(answer).get("answer") or "" for answer in answers]
    results = await execute_evaluation(
        questions,
        produced,
        golden_answers,
        evaluator_metrics=["correctness"],
        eval_model=eval_model,
        max_concurrency=CONCURRENCY,
    )
    scores = [result["metrics"]["correctness"]["score"] or 0.0 for result in results]
    return sum(scores) / len(questions) if questions else 0.0


# =====================================================================
# Async setup: load complete datasets + ingest knowledge graph
# =====================================================================
async def setup():
    datasets = {
        "MuSiQuE": DATASETS_DIR / "musique_tuning.jsonl",
        "TwoWikiMultiHop": DATASETS_DIR / "2wikimultihop_tuning.json",
    }
    if DATASET not in datasets:
        raise ValueError(
            f"Unknown DATASET {DATASET!r}; choose one of {', '.join(datasets)}"
        )

    dataset_path = datasets[DATASET]
    print(f"Loading complete {DATASET} tuning dataset from '{dataset_path}'...")
    corpus_list, qa_pairs = await load_corpus(
        adapter_name=DATASET,
        embedding_model=EMBEDDING_MODEL,
        embedding_endpoint_url=LLM_ENDPOINT,
        embedding_api_key=LLM_API_KEY,
        dataset_path=str(dataset_path),
    )

    questions = [item["question"] for item in qa_pairs]
    golden_answers = [item["answer"] for item in qa_pairs]
    print(f"Loaded {len(questions)} questions, {len(corpus_list)} corpus docs.")

    if not RUN_INGESTION:
        print("RUN_INGESTION=False — skipping knowledge graph ingestion.")
        return questions, golden_answers

    print("Ingesting knowledge graph...")
    await run_ingestion(
        corpus_list,
        neo4j_url=NEO4J_URL,
        neo4j_user=NEO4J_USER,
        neo4j_password=NEO4J_PW,
        ner_model=LLM_MODEL,
        re_model=LLM_MODEL,
        llm_endpoint_url=LLM_ENDPOINT,
        llm_api_key=LLM_API_KEY,
        template_re_loc=TEMPLATE_RE_LOC,
        template_ner_loc=TEMPLATE_NER_LOC,
        embedding_model=EMBEDDING_MODEL,
        concurrency=CONCURRENCY,
    )
    print("Ingestion complete.")
    return questions, golden_answers


# =====================================================================
# Per-trial async run (fresh pipeline + driver within its own event loop)
# =====================================================================
async def trial_run(
    normalization_parameter: float,
    pruning_threshold: float,
    shared_k: int,
    k_hop: int,
    questions: List[str],
    golden_answers: List[str],
    eval_model: OllamaModel,
) -> float:
    pipeline = _build_pipeline(
        normalization_parameter, pruning_threshold, shared_k, k_hop
    )
    try:
        return await performance_function(
            pipeline, questions, golden_answers, eval_model
        )
    finally:
        await pipeline.driver.close()


# =====================================================================
# Optuna objective (sync; launches its own event loop per trial)
# =====================================================================
def make_objective(questions, golden_answers, eval_model):
    def objective(trial: optuna.Trial) -> float:
        normalization_parameter = trial.suggest_float(
            "normalization_parameter", 0.1, 0.9, step=0.05
        )
        pruning_threshold = trial.suggest_float(
            "pruning_threshold", 0.1, 0.5, step=0.05
        )
        # retrieve_k and activating_descriptions share the same value
        shared_k = trial.suggest_int(
            "retrieve_k_activating_descriptions", 2, 10, step=1
        )
        k_hop = trial.suggest_int("k_hop", 2, 5, step=1)

        print(
            f"[trial {trial.number}] "
            f"normalization={normalization_parameter:.2f} "
            f"pruning={pruning_threshold:.2f} "
            f"retrieve_k=activating_descriptions={shared_k} "
            f"k_hop={k_hop}"
        )
        score = asyncio.run(
            trial_run(
                normalization_parameter,
                pruning_threshold,
                shared_k,
                k_hop,
                questions,
                golden_answers,
                eval_model,
            )
        )
        print(f"[trial {trial.number}] mean correctness: {score:.4f}")
        return score

    return objective


# =====================================================================
# Main
# =====================================================================
def main():
    start_time = time.perf_counter()

    # Load all tuning examples and ingest their combined knowledge graph.
    questions, golden_answers = asyncio.run(setup())

    eval_model = _build_eval_model()

    # Tune parameters by maximizing correctness.
    objective = make_objective(questions, golden_answers, eval_model)

    study = optuna.create_study(direction="maximize", study_name="sa_cot_tuning")
    study.optimize(
        objective,
        n_trials=N_TRIALS,
        show_progress_bar=True,
        catch=(Exception,),
    )

    completed = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    ranked = sorted(
        completed,
        key=lambda t: t.value if t.value is not None else 0.0,
        reverse=True,
    )
    top = ranked[:TOP_K_RESULTS]

    summary_lines = [
        "==================== STUDY SUMMARY ====================",
        f"Number of trials: {len(study.trials)}",
        f"Best score: {study.best_value:.4f}",
        f"Best params: {study.best_params}",
        "",
        f"==================== TOP {TOP_K_RESULTS} TRIALS ====================",
    ]
    for rank, t in enumerate(top, start=1):
        summary_lines.append(
            f"{rank}. trial {t.number} | score={t.value:.4f} | "
            f"normalization={t.params['normalization_parameter']:.2f} "
            f"pruning={t.params['pruning_threshold']:.2f} "
            f"retrieve_k=activating_descriptions="
            f"{t.params['retrieve_k_activating_descriptions']} "
            f"k_hop={t.params['k_hop']}"
        )

    summary = "\n".join(summary_lines)
    print(summary)

    duration = time.perf_counter() - start_time
    print(f"\nScript finished in {duration:.4f} seconds")

    out_path = Path(__file__).resolve().parent.parent / "results/tunning/params.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()
