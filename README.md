# EvalBench

Compare two configurations against the same JSON or JSONL dataset. Inspect answer quality, evidence, tool execution, latency and reported token use before deployment.

```mermaid
flowchart LR
  Dataset --> Runner
  FastAPI --> Runner
  Runner --> Adapters[DocuMind / AgentPulse / Ollama / fixtures]
  Adapters --> Metrics[Deterministic checks and optional DeepEval]
  Metrics --> Gate
  Gate --> SQLite
  Gate --> Reports[JSON and CSV with separate deterministic and judge fields]
  SQLite --> FastAPI
  FastAPI --> Streamlit
  Runner --> Langfuse
```

## Local demo

Use Python 3.10 or 3.11. From the repository root, run the following in a virtual environment.

```sh
python -m pip install -e ".[test,dashboard]"
python -m pytest -q
python -m scripts.evaluate datasets/rag/example.jsonl datasets/agents/example.json datasets/llm/example.json --candidate baseline
python -m scripts.evaluate datasets/rag/example.jsonl datasets/agents/example.json datasets/llm/example.json
```

The first command with --candidate baseline is a control. The second compares synthetic responses containing a deliberate policy regression. Exit code 1 indicates a failed gate. Both runs write reports/{id}.json, reports/{id}.csv and SQLite history. Launch the services in separate terminals.

```sh
python -m uvicorn app.main:app --port 8000
python -m streamlit run dashboard/streamlit_app.py
```

Open http://localhost:8501 and select the failed run. The leave case should show a wrong citation and fewer grounded words. Alternatively run docker compose up --build and use docker compose exec api python -m scripts.evaluate datasets/rag/example.jsonl to populate the shared history.

## API

Open /docs on the API port for the request schema. GET /health reports API availability. POST /runs accepts a comparison and executes synchronously. GET /runs lists recent IDs. GET /runs/{id} returns the report. Append ?csv=true to download CSV.

```json
{"baseline":"baseline","candidate":"candidate","min_score":0.8,"max_drop":0,"cases":[{"id":"leave","kind":"rag","question":"How much leave?","reference":"22 days","citations":["policy.txt"],"context":["Staff receive 22 days of leave."]}]}
```

## Configurations and gates

Edit configs/models.json locally. Use --baseline and --candidate to select named configurations. The API accepts only configured names. Point DocuMind at its /query route or /workspaces/{id}/query and set token_env to the name of the workspace token environment variable. AgentPulse accepts /agent or /agent/live. Ollama and external models use OpenAI-compatible chat completions. Set the external URL, model and key_env before use. The default external URL is deliberately inert.

Use --min-score, --max-drop, --max-latency-ms, --max-latency-increase-ms, --max-tokens and --max-token-increase for deployment gates. See [metric definitions](docs/metrics.md). Keep the API private. It can invoke configured models and expose report data.

For optional integrations install ".[observability]". Export LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY for remote spans. SQLite remains the local record. Enable EVALBENCH_JUDGE=1 only after configuring a DeepEval judge provider and approving any inference costs. The default offline run needs no credentials. Environment variables must be exported by the shell.

## Local verification

The original seven tests and `pip check` passed with the dashboard and observability extras installed. DeepEval 3.9.9 uses a profiling option removed in Sentry SDK 3, so the observability extra selects Sentry SDK 2.

- The synthetic baseline control passed. The example candidate regressed on leave from 1.0 to 0.4.
- AgentPulse offline simulation scored 1.0 on both sides of the frameworks comparison.
- For authenticated DocuMind queries, set `EVALBENCH_DOCUMIND_QUERY_URL` to the workspace query endpoint and `EVALBENCH_DOCUMIND_TOKEN` to its bearer token. On the loaner display case, `documind_dense` and `documind` both scored 1.0 with a local Qwen3 4B provider. Chromium displayed the report and downloaded its CSV.
- The same small local model on both sides scored 1.0 on capital and arithmetic but 0.5 on extraction. The gate failed because the response included surrounding words along with the requested code.

![Authenticated DocuMind comparison in Streamlit](docs/dashboard.png)

The comparisons above use deterministic metrics. A separate check confirmed that the Langfuse SDK exported run and case metadata to a local OTLP receiver. Delivery to a hosted project was not tested. Suppressed trace start, update and close errors increment a failure counter returned by `tracing.trace_failures()` and emit a warning.

### Optional local judge

Install the observability extra and export the following settings for a running llama.cpp server that supports OpenAI JSON schemas. Use the alias and address of your own service. The placeholder key below is for a loopback server without authentication.

```sh
export EVALBENCH_JUDGE=1 EVALBENCH_JUDGE_JSON=1
export LOCAL_MODEL_NAME=documind-local LOCAL_MODEL_BASE_URL=http://127.0.0.1:18082/v1
export LOCAL_MODEL_API_KEY=local-no-key
python -m scripts.evaluate datasets/rag/example.jsonl --candidate baseline
```

The JSON option passes each metric's schema to the local server. Leave it disabled for other DeepEval providers. In a Qwen3 4B check, unconstrained generation produced invalid JSON twice during faithfulness scoring. Schema-constrained generation returned valid scores, but the judge gave the reference answer `22 days` a faithfulness score of 0 and answer relevancy of 1. That zero was a model-verdict disagreement, not a parsing error: DeepEval's verdict parser accepted the JSON. In addition, DeepEval counts `idk` verdicts as faithful unless `penalize_ambiguous_claims=True`; EvalBench now enables that option so unsupported claims are penalized. See [judge investigation and calibration](docs/judge_calibration.md).

## Gate contract

Each report includes per-case decisions and baseline and candidate means. The default requires a score of at least 0.8 with zero metric regression. Critical correctness, completion, citation-set equality, ordered successful tool names and supplied arguments must each pass when applicable. Sources are checked against dataset identifiers. This cannot establish semantic entailment. An extra source fails even when the expected list is empty. Supply an ordered arguments array of JSON objects to check inputs. DeepEval optionally measures faithfulness and answer relevancy, and tool-call correctness (exact tool names, order and supplied argument objects) when tools are expected or returned. Deterministic tool and argument checks always run without the judge. When `EVALBENCH_JUDGE=1`, judge metrics are stored separately in `judge_metrics`, `judge_score` and `judge_status` and are **advisory only**; they do not decide the pass/fail gate unless `EVALBENCH_JUDGE_GATE=1` is also set. A judge error sets the case error and fails the run.

POST /runs accepts critical (use [] to disable), minimums (metric to floor), min_score, max_drop, min_average and max_average_drop. Floors are inclusive. Explicit floors require the metric on every case. Empty suites are rejected. Errors and missing comparisons fail closed. A passing mean cannot override a case failure.

The expanded suite includes the extra-citation regression, aggregate boundary checks and a Langfuse SDK test that verifies quality, latency and token fields received by a loopback OTLP server using a synthetic case. No hosted account is required.

For reasoning models served by Ollama locally, use the same JSON judge settings with LOCAL_MODEL_BASE_URL=http://127.0.0.1:11434/api and an installed LOCAL_MODEL_NAME. This path requests structured output with thinking disabled and validates the returned schema. Only loopback hosts are accepted in native mode. A valid schema does not guarantee an accurate judge.

A versioned 12-case human-labelled calibration set (`datasets/calibration/judge_calibration_v1.json`) was run with Qwen3.5 9B IQ2_M via native Ollama using `python scripts/calibrate.py`: deterministic checks 31/31 agree, faithfulness 7/7 bucket agreement (binary TP 4, TN 3, FP 0, FN 0), tool correctness 4/4, zero parsing failures, mean judge latency 44.4 s per case. Answer relevancy and judge reason text are not calibrated; the local model is too slow and the sample too small to treat judge scores as authoritative. Results and limitations are in [docs/judge_calibration.md](docs/judge_calibration.md) and `benchmarks/judge_calibration_results.json`. The OpenAI-compatible judge attempt timed out on the same host.
