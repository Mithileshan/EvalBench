import json
import os
import re


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def deep_eval_tools(case, output, model=None):
    """DeepEval tool-call accuracy: exact names, order and supplied arguments."""
    from deepeval.metrics import ToolCorrectnessMetric
    from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

    def calls(names, arguments):
        return [
            ToolCall(
                name=name,
                input_parameters=(
                    arguments[i] if arguments and i < len(arguments) else None
                ),
            )
            for i, name in enumerate(names)
        ]

    sample = LLMTestCase(
        input=case.question,
        actual_output=output.answer,
        tools_called=calls(output.tools, output.arguments),
        expected_tools=calls(case.tools, case.arguments),
    )
    params = [ToolCallParams.INPUT_PARAMETERS] if case.arguments is not None else []
    metric = ToolCorrectnessMetric(
        model=model,
        should_exact_match=True,
        evaluation_params=params,
        async_mode=False,
    )
    return metric.measure(sample, _show_indicator=False)


def score(case, output):
    """Deterministic, reproducible metrics that never call a model."""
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
    return metrics


def judge_scores(case, output, model=None):
    """Optional model-judge metrics. Kept separate from deterministic scores.

    Unsupported-claim verdicts ('idk') are penalized so that a claim the model
    cannot tie to the context does not count as faithful.
    """
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    options = {}
    if model is None and os.getenv("EVALBENCH_JUDGE_JSON") == "1":
        from app.evaluation.local_judge import StructuredJudge
        model = StructuredJudge()
    if model is not None:
        options["model"] = model
    context = output.context or case.context
    sample = LLMTestCase(input=case.question, actual_output=output.answer,
                         expected_output=case.reference, retrieval_context=context)
    metrics = {"answer_relevancy": float(AnswerRelevancyMetric(**options).measure(sample))}
    if context:
        metrics["faithfulness"] = float(FaithfulnessMetric(
            penalize_ambiguous_claims=True, **options).measure(sample))
    if case.tools or output.tools:
        metrics["tool_correctness"] = float(deep_eval_tools(case, output, model))
    return metrics
