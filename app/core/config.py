import json
import os
from pathlib import Path
from app.adapters import agentpulse, documind, mock, ollama

ADAPTERS = {"agentpulse": agentpulse.run, "documind": documind.run, "mock": mock.run,
            "ollama": ollama.run, "external": ollama.run}


def configs():
    settings = json.loads(Path("configs/models.json").read_text(encoding="utf-8"))
    if url := os.getenv("EVALBENCH_DOCUMIND_QUERY_URL"):
        settings["documind"].update(url=url, token_env="EVALBENCH_DOCUMIND_TOKEN")
    settings["documind_dense"] = {**settings["documind"], "filters": {"mode": "dense"}}
    return settings
