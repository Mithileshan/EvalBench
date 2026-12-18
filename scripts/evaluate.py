import argparse
import json
from pathlib import Path
from app.evaluation.runner import export_csv, run
from app.schemas import Comparison
from app.services.datasets import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--candidate", default="candidate")
    parser.add_argument("--min-score", type=float, default=.8)
    parser.add_argument("--max-drop", type=float, default=0)
    parser.add_argument("--max-latency-ms", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-latency-increase-ms", type=float)
    parser.add_argument("--max-token-increase", type=int)
    params = vars(parser.parse_args())
    cases = [case for path in params.pop("datasets") for case in load(path)]
    report = run(Comparison(cases=cases, **params))
    root = Path("reports")
    root.mkdir(exist_ok=True)
    prefix = root / report["id"]
    prefix.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    prefix.with_suffix(".csv").write_text(export_csv(report), encoding="utf-8", newline="")
    print(prefix, "PASS" if report["passed"] else "FAIL")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
