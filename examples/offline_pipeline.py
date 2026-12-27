"""Show streaming, interruption and recovery with a scripted transport and no API key."""
import asyncio
import json
from unittest.mock import patch

import httpx2 as httpx
from pipecat.frames.frames import (
    EndFrame, InterruptionFrame, LLMContextFrame, LLMFullResponseStartFrame, LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from pipecat_greenpt import DEFAULT_MODEL, GreenPTLLMService


class ScriptedStream(httpx.AsyncByteStream):
    """Provide deterministic local events in the Chat Completions wire format."""

    def __init__(self, model, interrupt):
        self.model = model
        self.interrupt = interrupt

    async def __aiter__(self):
        parts = ("Welcome", " back.") if self.interrupt else ("Good morning.", " How may I help?")
        for i, part in enumerate(parts):
            chunk = {
                "id": "test", "object": "chat.completion.chunk", "created": 1234,
                "model": self.model,
                "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            if self.interrupt and i == 0:
                await asyncio.sleep(10)
        yield b"data: [DONE]\n\n"


async def scripted_reply(transport, request):
    """Intercept the HTTP transport and report the settings selected by the service."""
    assert str(request.url) == "https://api.greenpt.ai/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer offline"
    body = json.loads(request.content)
    assert body["stream"]
    print(f"Request     {body['model']}   effort={body['reasoning_effort']}")
    return httpx.Response(
        200, headers={"Content-Type": "text/event-stream"},
        stream=ScriptedStream(body["model"], body["messages"][-1]["content"] == "Greet me"),
    )


class Capture(FrameProcessor):
    """Observe actual Pipecat frames at the service output."""

    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()
        self.interrupted = asyncio.Event()
        self.parts = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            print("Pipecat     LLMFullResponseStartFrame")
        elif isinstance(frame, LLMTextFrame):
            print(f"Text frame  {frame.text!r}")
            self.parts.append(frame.text)
            self.started.set()
        elif isinstance(frame, InterruptionFrame):
            print("Pipecat     InterruptionFrame received")
            self.interrupted.set()
        await self.push_frame(frame, direction)


def prompt(text):
    return LLMContextFrame(LLMContext([{"role": "user", "content": text}]))


async def run(model):
    """Interrupt the first response and then complete a fresh turn."""
    capture = Capture()
    service = GreenPTLLMService(api_key="offline", settings=GreenPTLLMService.Settings(model=model))
    worker = PipelineWorker(Pipeline([service, capture]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await worker.queue_frame(prompt("Greet me"))

    async def interrupt():
        await asyncio.wait_for(capture.started.wait(), timeout=4)
        await worker.queue_frame(InterruptionFrame())
        await asyncio.wait_for(capture.interrupted.wait(), timeout=4)
        await worker.queue_frames([prompt("Give a shorter greeting"), EndFrame()])

    await asyncio.wait_for(asyncio.gather(runner.run(), interrupt()), timeout=12)
    assert capture.parts == ["Welcome", "Good morning.", " How may I help?"]
    print("Verified    No stale text after interruption")


async def main():
    """Run both models without sending traffic to any server."""
    with (
        patch("socket.getaddrinfo", side_effect=AssertionError("Network disabled")),
        patch("socket.socket.connect", side_effect=AssertionError("Network disabled")),
        patch("socket.socket.connect_ex", side_effect=AssertionError("Network disabled")),
        patch.object(httpx.AsyncHTTPTransport, "handle_async_request", autospec=True, side_effect=scripted_reply),
    ):
        for model in (DEFAULT_MODEL, "glm-5.4"):
            await run(model)


if __name__ == "__main__":
    asyncio.run(main())
