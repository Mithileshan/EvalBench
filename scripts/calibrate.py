import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from app.evaluation.metrics import judge_scores, score
from app.schemas import Case, Result


def bucket(value):
    if value is None:
        return "error"
    if value >= 0.999:
        return "faithful"
    if value <= 0.001:
        return "unfaithful"
    return "partial"


def commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def compare_deterministic(metrics, expected):
    checks = {}
    for name in ("correctness", "citations", "tools", "arguments"):
        target = expected.get(name)
        if target is None:
            continue
        checks[name] = {
            "expected": target,
            "actual": metrics.get(name),
            "agree": metrics.get(name) == target,
        }
    return checks


def main():
    parser = argparse.ArgumentParser(description="Run the versioned judge calibration set")
    parser.add_argument("--dataset", default="datasets/calibration/judge_calibration_v1.json")
    parser.add_argument("--output", default="benchmarks/judge_calibration_results.json")
    parser.add_argument("--limit", type=int, default=0, help="only run the first N cases")
    args = parser.parse_args()

    path = Path(args.dataset)
    raw = path.read_bytes()
    dataset = json.loads(raw)
    cases = dataset["cases"][: args.limit] if args.limit else dataset["cases"]
    records = []
    for item in cases:
        case = Case.model_validate({k: item[k] for k in (
            "id", "kind", "question", "reference", "citations", "context",
            "tools", "arguments") if k in item})
        result = Result.model_validate(item["candidate"])
        deterministic = score(case, result)
        det_checks = compare_deterministic(deterministic, item["expected"])
        started = perf_counter()
        judged, error = {}, None
        try:
            judged = judge_scores(case, result)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        elapsed = perf_counter() - started
        records.append({
            "id": item["id"],
            "category": item["category"],
            "expected": item["expected"],
            "deterministic": deterministic,
            "deterministic_checks": det_checks,
            "judge": judged,
            "judge_error": error,
            "latency_ms": round(elapsed * 1000, 1),
        })
        print(f"{item['id']}: det_ok={all(c['agree'] for c in det_checks.values())} "
              f"judge={ {k: round(v, 3) for k, v in judged.items()} } error={error} "
              f"{elapsed:.1f}s", flush=True)

    det_total = sum(len(r["deterministic_checks"]) for r in records)
    det_agree = sum(1 for r in records for c in r["deterministic_checks"].values() if c["agree"])

    faithfulness = []
    tool_cases = []
    for r in records:
        expected = r["expected"]
        scores = r["judge"]
        if expected["faithfulness_expected"] != "not_applicable":
            predicted = scores.get("faithfulness")
            label = {
                "faithful": 1.0, "partial": 0.5, "unfaithful": 0.0,
            }[expected["faithfulness_expected"]]
            faithfulness.append({
                "id": r["id"],
                "expected_bucket": expected["faithfulness_expected"],
                "predicted_bucket": bucket(predicted),
                "predicted_score": predicted,
                "bucket_agree": bucket(predicted) == expected["faithfulness_expected"],
                "absolute_error": abs(predicted - label) if predicted is not None else None,
                "positive_expected": expected["faithfulness_expected"] == "faithful",
                "positive_predicted": bucket(predicted) == "faithful",
            })
        if expected["tool_correctness_expected"] is not None:
            predicted = scores.get("tool_correctness")
            tool_cases.append({
                "id": r["id"],
                "expected": expected["tool_correctness_expected"],
                "actual": predicted,
                "agree": predicted == expected["tool_correctness_expected"],
            })

    def confusion(rows, positive_expected_key="positive_expected"):
        tp = sum(1 for r in rows if r[positive_expected_key] and r["positive_predicted"])
        fp = sum(1 for r in rows if not r[positive_expected_key] and r["positive_predicted"])
        fn = sum(1 for r in rows if r[positive_expected_key] and not r["positive_predicted"])
        tn = sum(1 for r in rows if not r[positive_expected_key] and not r["positive_predicted"])
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}

    latencies = [r["latency_ms"] for r in records]
    errors = [{"id": r["id"], "error": r["judge_error"]} for r in records if r["judge_error"]]
    summary = {
        "cases": len(records),
        "deterministic_checks": det_total,
        "deterministic_agreements": det_agree,
        "deterministic_agreement_rate": round(det_agree / det_total, 4) if det_total else None,
        "faithfulness_cases": len(faithfulness),
        "faithfulness_bucket_agreements": sum(1 for r in faithfulness if r["bucket_agree"]),
        "faithfulness_bucket_agreement_rate": (
            round(sum(1 for r in faithfulness if r["bucket_agree"]) / len(faithfulness), 4)
            if faithfulness else None),
        "faithfulness_binary_confusion": confusion(faithfulness),
        "faithfulness_mae": (
            round(mean(r["absolute_error"] for r in faithfulness
                        if r["absolute_error"] is not None), 4)
            if any(r["absolute_error"] is not None for r in faithfulness) else None),
        "faithfulness_scores": {
            r["id"]: r["predicted_score"] for r in faithfulness
        },
        "tool_cases": len(tool_cases),
        "tool_agreements": sum(1 for r in tool_cases if r["agree"]),
        "tool_agreement_rate": (
            round(sum(1 for r in tool_cases if r["agree"]) / len(tool_cases), 4)
            if tool_cases else None),
        "answer_relevancy_distribution": [
            r["judge"].get("answer_relevancy") for r in records
        ],
        "judge_errors": errors,
        "parsing_failures": len(errors),
        "latency_ms": {
            "mean": round(mean(latencies), 1),
            "median": round(median(latencies), 1),
            "max": max(latencies) if latencies else None,
        },
    }
    output = {
        "dataset": {
            "version": dataset["version"],
            "date": dataset.get("date"),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "cases": len(records),
        },
        "commit": commit_hash(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "deepeval": _version("deepeval"),
            "judge_mode": "native Ollama structured JSON" if os.getenv(
                "LOCAL_MODEL_BASE_URL", "").rstrip("/").endswith("/api") else "local OpenAI-compatible",
            "model": os.getenv("LOCAL_MODEL_NAME", "unset"),
            "judge_base_url": os.getenv("LOCAL_MODEL_BASE_URL", "unset"),
        },
        "summary": summary,
        "faithfulness": faithfulness,
        "tool_cases": tool_cases,
        "records": records,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
