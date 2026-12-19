"""Request the metric schema from a compatible local OpenAI server."""
import asyncio
from copy import copy
from urllib.parse import urlsplit

import httpx

from deepeval.models import LocalModel


class StructuredJudge(LocalModel):
    def _request(self, schema):
        # DeepEval can run several different prompts concurrently on one judge.
        model = copy(self)
        if schema is not None:
            model.generation_kwargs = {
                **self.generation_kwargs,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
                },
            }
        return model

    def _native(self, prompt, schema):
        endpoint = urlsplit(str(self.base_url))
        if endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Native Ollama judge requires loopback")
        response = httpx.post(str(self.base_url).rstrip("/") + "/chat", timeout=180,
                              json={"model": self.name, "stream": False, "think": False,
                                    "messages": [{"role": "user", "content": prompt}],
                                    "format": schema.model_json_schema() if schema else "json",
                                    "options": {"temperature": 0, "num_predict": 768}})
        text = response.raise_for_status().json()["message"]["content"]
        return (schema.model_validate_json(text) if schema else text), 0.0

    def generate(self, prompt, schema=None):
        if str(self.base_url).rstrip("/").endswith("/api"):
            return self._native(prompt, schema)
        return LocalModel.generate(self._request(schema), prompt, schema)

    async def a_generate(self, prompt, schema=None):
        if str(self.base_url).rstrip("/").endswith("/api"):
            return await asyncio.to_thread(self._native, prompt, schema)
        return await LocalModel.a_generate(self._request(schema), prompt, schema)
