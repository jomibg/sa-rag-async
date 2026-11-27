import asyncio
from typing import Any, Dict, List, Optional, Sequence

from .metrics import METRIC_REGISTRY
from deepeval.test_case import LLMTestCase, SingleTurnParams


METRIC_KWARGS: Dict[str, Dict[str, Any]] = {
    "correctness": {
        "criteria": "Determine whether the actual output is factually correct based on the expected output.",
        "evaluation_steps": [
        "Check whether the facts in 'actual output' contradicts any facts in 'expected output'; Answers are considered correct as long as they convey the same factual information as the expected output.",
        "Presence of extra information in actual output that is not contained in the expected output is allowed.",
        "If the 'actual output' does not contradict the 'expected output' but does not convey any/all information that is present in the 'expected output', it is considered completely/partialy incorrect.",
        "Note: using acronyms, surnames or nicknames instead of full names is okay, and is considered to corresspond to complete answer as long as both labels point to the same entity."
        "Differences in capitalization, or small differences in the formatting of the answer are not conisdered as mistakes and the answers should be conisdered as completely correct."
        ],
        "evaluation_params": [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    },
}


async def execute_evaluation(
    questions: Sequence[str],
    answers: Sequence[str],
    golden_answers: Sequence[str],
    evaluator_metrics: Sequence[str],
    eval_model: Optional[Any] = None,
    max_concurrency: int = 8,
) -> List[Dict[str, Any]]:
    """Evaluate a batch of produced answers against golden answers.

    All three input sequences must have the same length and are aligned
    positionally: `answers[i]` is the system's output for `questions[i]`,
    judged against `golden_answers[i]`.

    `evaluator_metrics` is a list of registry keys, e.g. ["EM", "f1"].
    Items are evaluated concurrently, with at most `max_concurrency` items in
    flight at once.
    Returns one dict per item, in input order:
        {"question": ..., "answer": ..., "golden_answer": ...,
         "metrics": {metric_name: {"score": float, "reason": str}}}
    """
    n = len(questions)
    if not (len(answers) == len(golden_answers) == n):
        raise ValueError(
            "questions, answers, and golden_answers must have the same length "
            f"(got {n}, {len(answers)}, {len(golden_answers)})"
        )

    for metric in evaluator_metrics:
        if metric not in METRIC_REGISTRY:
            raise ValueError(f"Unsupported metric: {metric}")

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _evaluate_item(q: str, a: str, gold: str) -> Dict[str, Any]:
        if not a or not a.strip():
            return {
                "question": q,
                "answer": a,
                "golden_answer": gold,
                "metrics": {
                    name: {"score": 0.0, "reason": "No answer produced (empty output)."}
                    for name in evaluator_metrics
                },
            }
        async with semaphore:
            test_case = LLMTestCase(input=q, actual_output=a, expected_output=gold)

            metric_results: Dict[str, Dict[str, Any]] = {}
            for name in evaluator_metrics:
                # Built per item: GEval stores score/reason on the instance, which
                # would be overwritten when items run concurrently.
                kwargs = dict(METRIC_KWARGS.get(name, {}))
                if name == "correctness":
                    kwargs["model"] = eval_model
                metric = METRIC_REGISTRY[name](**kwargs)
                if name == "correctness":
                    await metric.a_measure(test_case)
                else:
                    metric.measure(test_case)
                metric_results[name] = {
                    "score": metric.score,
                    "reason": metric.reason,
                }

        return {
            "question": q,
            "answer": a,
            "golden_answer": gold,
            "metrics": metric_results,
        }

    return list(await asyncio.gather(
        *(_evaluate_item(q, a, gold) for q, a, gold in zip(questions, answers, golden_answers))
    ))