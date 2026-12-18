import os
import httpx
from app.schemas import Result


def run(case, config):
    headers = {}
    if config.get("key_env"):
        headers["Authorization"] = "Bearer " + os.environ[config["key_env"]]
    messages = [{"role": "system", "content": config.get("prompt", "Answer concisely.")},
                {"role": "user", "content": case.question}]
    response = httpx.post(config["url"], headers=headers, timeout=120,
                          json=dict(model=config["model"], messages=messages, stream=False))
    response.raise_for_status()
    data = response.json()
    return Result(answer=data["choices"][0]["message"]["content"],
                  tokens=data.get("usage", {}).get("total_tokens"))
