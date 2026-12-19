import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import secrets
import threading

import pytest


def test_local_export(monkeypatch):
    pytest.importorskip("langfuse")
    from langfuse import get_client
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from app.evaluation.runner import evaluate
    from app.schemas import Case

    outputs = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            data = ExportTraceServiceRequest.FromString(body)
            for resource in data.resource_spans:
                for scope in resource.scope_spans:
                    for span in scope.spans:
                        for attr in span.attributes:
                            if attr.key == "langfuse.observation.output":
                                outputs.append(json.loads(attr.value.string_value))
            self.send_response(200)
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Receiver) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        for key in ["LANGFUSE_HOST", "LANGFUSE_BASE_URL"]:
            monkeypatch.setenv(key, url)
        for key in ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"]:
            monkeypatch.setenv(key, secrets.token_hex(16))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            row = evaluate("trace", Case(id="a", question="Capital?", reference="Paris", kind="llm"),
                           dict(adapter="mock", responses={"a": {"answer": "Paris", "tokens": 5}}))
            get_client().flush()
            assert row["score"] == 1
            assert outputs == [dict(score=1, tokens=5, latency_ms=row["latency_ms"], error=None)]
        finally:
            server.shutdown()
            thread.join()
