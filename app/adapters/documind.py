import os
import httpx
from app.schemas import Result


def run(case, config):
    headers = {}
    if config.get("token_env"):
        headers["Authorization"] = "Bearer " + os.environ[config["token_env"]]
    response = httpx.post(config["url"], json={"question": case.question, **config.get("filters", {})},
                          headers=headers, timeout=100)
    response.raise_for_status()
    data = response.json()
    return Result(answer=data["answer"], completed=data["status"] == "answered",
                  citations=[c["filename"] for c in data["citations"]],
                  context=[c["excerpt"] for c in data["citations"]])
