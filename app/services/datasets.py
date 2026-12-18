import json
from pathlib import Path
from app.schemas import Case


def load(path):
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    items = ([json.loads(line) for line in raw.splitlines() if line.strip()]
             if path.suffix == ".jsonl" else json.loads(raw))
    return [Case.model_validate(item) for item in items]
