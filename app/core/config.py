import json
from pathlib import Path
from app.adapters import agentpulse, documind, mock, ollama

ADAPTERS = {"agentpulse": agentpulse.run, "documind": documind.run, "mock": mock.run,
            "ollama": ollama.run, "external": ollama.run}


def configs():
    return json.loads(Path("configs/models.json").read_text(encoding="utf-8"))
