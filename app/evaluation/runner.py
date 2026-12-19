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
from app.evaluation.metrics import score
from app.evaluation.regression import compare
from app.observability.tracing import record_failure, trace


def evaluate(key, case, config):
    row = dict(metrics={}, score=0, tokens=None, error=None, adapter=config["adapter"])
    with trace(key, case.id, config["adapter"]) as span:
        started = perf_counter()
        try:
            result = ADAPTERS[config["adapter"]](case, config)
            row["latency_ms"] = (perf_counter() - started) * 1000
            row.update(result.model_dump())
            metrics = score(case, result, os.getenv("EVALBENCH_JUDGE") == "1")
            if not metrics or any(not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
                raise ValueError("Invalid metric")
            row.update(metrics=metrics, score=sum(metrics.values()) / len(metrics))
        except Exception as exc:
            row.setdefault("latency_ms", (perf_counter() - started) * 1000)
            row["error"] = type(exc).__name__
        if span is not None:
            try:
                span.update(output={k: row[k] for k in ("score", "latency_ms", "error", "tokens")})
            except Exception as exc:
                record_failure("update", exc)
    return row


def run(request):
    choices = configs()
    if any(name not in choices for name in (request.baseline, request.candidate)):
        raise ValueError("Unknown configuration")
    key = uuid4().hex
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
        reasons = compare(before, after, request)
        rows.append(dict(case=case.id, passed=not reasons,
                         decision=", ".join(reasons) or "Within case thresholds and budgets", baseline=before, candidate=after, failures=reasons,
                         score_delta=after["score"] - before["score"],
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
                  config_hash=sha256(json.dumps(choices, sort_keys=True).encode()).hexdigest())
    save(report)
    return report


def export_csv(report):
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(["case", "side", "score", "latency_ms", "tokens", "error", "failures"])
    for row in report["rows"]:
        for side in ("baseline", "candidate"):
            data = row[side]
            label = row["case"]
            if label.lstrip().startswith(("=", "+", "-", "@")):
                label = "'" + label
            writer.writerow([label, side, data["score"], data["latency_ms"], data["tokens"],
                             data["error"], ", ".join(row["failures"])])
    return stream.getvalue()
