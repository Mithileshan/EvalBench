import json
import os
import re


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def score(case, output, judge=False):
    actual, target = words(output.answer), words(case.reference)
    overlap = len(actual & target)
    metrics = {"correctness": float(bool(target) and " ".join(output.answer.lower().split()) ==
                                    " ".join(case.reference.lower().split())),
               "relevance": 2 * overlap / max(1, len(actual) + len(target)),
               "completion": float(output.completed and bool(actual))}
    if case.citations or output.citations:
        metrics["citations"] = float(set(case.citations) == set(output.citations))
    if case.tools or output.tools:
        metrics["tools"] = float(case.tools == output.tools)
    if case.arguments is not None:
        metrics["arguments"] = float(case.tools == output.tools and
                                     json.dumps(case.arguments, sort_keys=True) ==
                                     json.dumps(output.arguments, sort_keys=True))
    context = output.context or case.context
    if context or case.kind == "rag":
        metrics["grounding"] = len(actual & words(" ".join(context))) / max(1, len(actual))
    if judge:
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
        from deepeval.test_case import LLMTestCase

        options = {}
        if os.getenv("EVALBENCH_JUDGE_JSON") == "1":
            from app.evaluation.local_judge import StructuredJudge
            options["model"] = StructuredJudge()
        sample = LLMTestCase(input=case.question, actual_output=output.answer,
                             expected_output=case.reference, retrieval_context=context)
        metrics["answer_relevancy"] = AnswerRelevancyMetric(**options).measure(sample)
        if context:
            metrics["faithfulness"] = FaithfulnessMetric(**options).measure(sample)
    return metrics
