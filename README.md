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
  Gate --> Reports[JSON and CSV]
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

Six pytest tests passed. The three-case synthetic control passed. The candidate failed one case, with the leave score declining from 1.0 to 0.4. The offline AgentPulse API also returned three completed tool calls through the adapter. These observations describe fixture and protocol behavior. Live model quality, optional judges, remote traces, Docker and dashboard rendering remain unverified.

## Local integration verification

Six tests passed using a shared Python environment. The dataset loader accepted one RAG case, three language model cases and one agent case. A live HTTP comparison through POST /runs used `agentpulse` on both sides with `datasets/agents/agentpulse.json`. Both scored 1.0 in offline simulation. Report retrieval and CSV export passed. This checks repeatability for one fixture.

For authenticated DocuMind queries, set `EVALBENCH_DOCUMIND_QUERY_URL` to the workspace query endpoint and `EVALBENCH_DOCUMIND_TOKEN` to its bearer token. The `documind_dense` configuration selects dense retrieval. Ingestion failed before the comparison could run.

DeepEval scoring and Langfuse trace delivery remain unverified. Neither SDK was installed, and the local report alone cannot confirm remote delivery.
