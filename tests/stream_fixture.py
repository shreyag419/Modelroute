"""Chrome integration fixture. Mounted exclusively in the isolated test stack."""

import asyncio
import json
from functools import partial

import httpx

from backend import generation
from backend.main import app  # noqa: F401 - uvicorn entry point


class Stream(httpx.AsyncByteStream):
    async def __aiter__(self):
        for text in ["**Stream started**", "\n\n```python\nprint(42)\n```"]:
            chunk = {
                "model": "fixture/mock:free",
                "choices": [{"delta": {"content": text}}],
            }
            yield ("data: " + json.dumps(chunk) + "\n\n").encode()
            await asyncio.sleep(1)
        yield b'data: {"choices":[{"finish_reason":"stop"}],"usage":{"completion_tokens":9}}\n\ndata: [DONE]\n\n'


def respond(req):
    assert json.loads(req.content)["model"] == "openrouter/free"
    return httpx.Response(200, stream=Stream())


generation.provider = partial(
    generation.provider, transport=httpx.MockTransport(respond)
)
