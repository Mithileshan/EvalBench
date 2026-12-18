import json
from uuid import uuid4
import httpx
from app.schemas import Result


def run(case, config):
    key = uuid4().hex
    payload = dict(threadId=key, runId=key, state={}, context=[], tools=[], forwardedProps={},
                   messages=[dict(id=key, role="user", content=case.question)])
    res = httpx.post(config["url"], json=payload, headers={"Accept": "text/event-stream"}, timeout=310)
    res.raise_for_status()
    events = [json.loads(line[5:]) for line in res.text.splitlines() if line.startswith("data:")]
    calls = [e for e in events if e["type"] == "TOOL_CALL_START"]
    results = set()
    for event in events:
        if event["type"] != "TOOL_CALL_RESULT":
            continue
        content = event.get("content")
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except ValueError:
                pass
        if isinstance(content, dict) and (content.get("error") or content.get("status") == "error"):
            continue
        results.add(event["toolCallId"])
    return Result(answer="".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"),
                  tools=[e["toolCallName"] for e in calls if e["toolCallId"] in results],
                  completed=bool(events and events[-1]["type"] == "RUN_FINISHED"
                                 and all(e["toolCallId"] in results for e in calls)))
