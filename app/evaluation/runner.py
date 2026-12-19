import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
import os
import math
from time import perf_counter
from uuid import uuid4

from app.core.config import ADAPTERS, configs
from app.database.store import save
from app.evaluation.metrics import judge_scores, score
from app.evaluation.regression import compare
from app.observability.tracing import record_failure, trace


def evaluate(key, case, config):
    row = dict(metrics={}, judge_metrics={}, score=0, judge_score=None, judge_status="disabled",
               tokens=None, error=None, adapter=config["adapter"])
    with trace(key, case.id, config["adapter"]) as span:
        started = perf_counter()
        try:
            result = ADAPTERS[config["adapter"]](case, config)
            row["latency_ms"] = (perf_counter() - started) * 1000
            row.update(result.model_dump())
            metrics = score(case, result)
            if not metrics or any(not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
                raise ValueError("Invalid metric")
            row.update(metrics=metrics, score=sum(metrics.values()) / len(metrics))
            if os.getenv("EVALBENCH_JUDGE") == "1":
                row["judge_status"] = "failed"
                judged = judge_scores(case, result)
                if not judged or any(not math.isfinite(v) or not 0 <= v <= 1 for v in judged.values()):
                    raise ValueError("Invalid judge metric")
                row["judge_metrics"] = judged
                row["judge_score"] = sum(judged.values()) / len(judged)
                row["judge_status"] = "evaluated"
        except Exception as exc:
            row.setdefault("latency_ms", (perf_counter() - started) * 1000)
            row["error"] = type(exc).__name__
        if span is not None:
            try:
                output = {k: row[k] for k in ("score", "latency_ms", "error", "tokens")}
                if row["judge_score"] is not None:
                    output["judge_score"] = row["judge_score"]
                span.update(output=output)
            except Exception as exc:
                record_failure("update", exc)
    return row


def judge_authoritative():
    return os.getenv("EVALBENCH_JUDGE_GATE") == "1"


def run(request):
    choices = configs()
    if any(name not in choices for name in (request.baseline, request.candidate)):
        raise ValueError("Unknown configuration")
    key = uuid4().hex
    judge = os.getenv("EVALBENCH_JUDGE") == "1"
    authoritative = judge and judge_authoritative()
    rows = []
    for case in request.cases:
        before, after = [evaluate(key, case, choices[name]) for name in
                         (request.baseline, request.candidate)]
        # A side with neither expected nor actual calls/sources satisfies absence.
        for name in ("citations", "tools"):
            if any(name in side["metrics"] for side in (before, after)):
                for side in (before, after):
                    if not side["error"]:
                        side["metrics"].setdefault(name, 1.0)
                        values = side["metrics"].values()
                        side["score"] = sum(values) / len(values)
        # Judge metrics are advisory unless EVALBENCH_JUDGE_GATE=1 is set.
        if authoritative:
            for side in (before, after):
                if side["judge_metrics"]:
                    side["judge_metrics"].setdefault("citations", side["metrics"].get("citations", 1.0))
                    side["judge_metrics"].setdefault("tools", side["metrics"].get("tools", 1.0))
                    side["metrics"] = {**side["metrics"], **side["judge_metrics"]}
                    values = side["metrics"].values()
                    side["score"] = sum(values) / len(values)
        reasons = compare(before, after, request)
        rows.append(dict(case=case.id, passed=not reasons,
                         decision=", ".join(reasons) or "Within case thresholds and budgets", baseline=before, candidate=after, failures=reasons,
                         score_delta=after["score"] - before["score"],
                         judge_score_delta=(after["judge_score"] - before["judge_score"]
                                            if after["judge_score"] is not None and before["judge_score"] is not None else None),
                         latency_delta_ms=after["latency_ms"] - before["latency_ms"]))
    means = {name: sum(r[name]["score"] for r in rows) / len(rows)
             for name in ("baseline", "candidate")}
    failures = []
    if means["candidate"] < request.min_average:
        failures.append("below minimum average")
    if means["baseline"] - means["candidate"] > request.max_average_drop + 1e-12:
        failures.append("average regression")
    failed = [r["case"] for r in rows if r["failures"]]
    if failed:
        failures.append("failed cases: " + ", ".join(failed))
    report = dict(aggregate=means, failures=failures,
                  decision=", ".join(failures) or "All cases and aggregate thresholds passed", id=key, created=datetime.now(timezone.utc).isoformat(), rows=rows,
                  passed=not failures, request=request.model_dump(mode="json"),
                  judge=dict(enabled=judge, authoritative=authoritative,
                             advisory=judge and not authoritative,
                             policy=("included in gate" if authoritative else
                                     "advisory only; deterministic metrics decide the gate")),
                  config_hash=sha256(json.dumps(choices, sort_keys=True).encode()).hexdigest())
    save(report)
    return report


def export_csv(report):
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(["case", "side", "score", "latency_ms", "tokens", "error", "failures",
                     "judge_status", "judge_score", "judge_metrics"])
    for row in report["rows"]:
        for side in ("baseline", "candidate"):
            data = row[side]
            label = row["case"]
            if label.lstrip().startswith(("=", "+", "-", "@")):
                label = "'" + label
            writer.writerow([label, side, data["score"], data["latency_ms"], data["tokens"],
                             data["error"], ", ".join(row["failures"]), data["judge_status"],
                             data["judge_score"], json.dumps(data["judge_metrics"], sort_keys=True)])
    return stream.getvalue()
