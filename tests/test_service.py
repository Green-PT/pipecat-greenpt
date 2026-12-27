"""Network-free smoke tests against the installed framework and real HTTP client."""
import json
import os
import unittest
from unittest.mock import patch

import httpx2 as httpx

MODELS = ("deepseek-v4.1-flash-1214", "glm-5.4")
URL = "https://api.greenpt.ai/v1/chat/completions"


async def reply(transport, request):
    assert str(request.url) == URL
    assert request.method == "POST"
    payload = json.loads(request.content)
    assert request.headers["Authorization"] == "Bearer test-only"
    assert payload["messages"][-1]["role"] == "user"
    base = {"id": "test", "created": 1234, "model": payload["model"]}
    usage = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
    message = {"role": "assistant", "content": "Ready"}
    if not payload.get("stream"):
        return httpx.Response(200, json={
            **base, "object": "chat.completion", "usage": usage,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        })
    base["object"] = "chat.completion.chunk"
    chunks = [
        {**base, "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {**base, "choices": [], "usage": usage},
    ]
    text = "".join(f"data: {json.dumps(item)}\n\n" for item in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=text, headers={"Content-Type": "text/event-stream"})


class TestGreenPTService(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for target in ("socket.socket.connect", "socket.socket.connect_ex", "socket.getaddrinfo"):
            guard = patch(target, side_effect=AssertionError("Network disabled"))
            guard.start()
            self.addCleanup(guard.stop)

    async def test_pipeline(self):
        import asyncio
        import io
        import runpy
        from contextlib import redirect_stdout
        from pathlib import Path

        example = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "chat.py"))
        for model, effort in zip(MODELS, ("none", "low")):
            with self.subTest(model=model), patch.object(httpx.AsyncHTTPTransport, "handle_async_request", autospec=True, side_effect=reply) as route:
                output = io.StringIO()
                with patch.dict(os.environ, GREENPT_API_KEY="test-only", GREENPT_MODEL=model):
                    with redirect_stdout(output):
                        await asyncio.wait_for(example["main"](), timeout=12)
                self.assertIn("Ready", output.getvalue())
                self.assertEqual(route.call_count, 1)
                body = json.loads(route.call_args.args[1].content)
                self.assertEqual(body["model"], model)
                self.assertEqual(body["reasoning_effort"], effort)
                self.assertTrue(body["stream"])

    async def test_settings_override(self):
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat_greenpt import GreenPTLLMService

        with self.assertRaises(ValueError):
            GreenPTLLMService(api_key="")
        with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", autospec=True, side_effect=reply) as route:
            service = GreenPTLLMService(
                api_key="test-only",
                settings=GreenPTLLMService.Settings(extra={"reasoning_effort": "high"}),
            )
            try:
                result = await service.run_inference(LLMContext([{"role": "user", "content": "Hi"}]))
                self.assertEqual(result, "Ready")
                body = json.loads(route.call_args.args[1].content)
                self.assertEqual(body["model"], MODELS[0])
                self.assertEqual(body["reasoning_effort"], "high")
            finally:
                await service.cleanup()
