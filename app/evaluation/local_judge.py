"""Request the metric schema from a compatible local OpenAI server."""
from copy import copy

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

    def generate(self, prompt, schema=None):
        return LocalModel.generate(self._request(schema), prompt, schema)

    async def a_generate(self, prompt, schema=None):
        return await LocalModel.a_generate(self._request(schema), prompt, schema)
