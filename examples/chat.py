"""Run one text turn through a Pipecat pipeline without an audio device."""
import asyncio
import os

from pipecat.frames.frames import EndFrame, LLMContextFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from pipecat_greenpt import DEFAULT_MODEL, GreenPTLLMService


class Console(FrameProcessor):
    """Print each generated text frame as it arrives."""

    async def process_frame(self, frame, direction):
        """Forward control frames unchanged."""
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            print(frame.text, end="", flush=True)
        await self.push_frame(frame, direction)


async def main():
    """Run a single streaming chat completion."""
    service = GreenPTLLMService(
        api_key=os.environ["GREENPT_API_KEY"],
        settings=GreenPTLLMService.Settings(model=os.getenv("GREENPT_MODEL", DEFAULT_MODEL)),
    )
    context = LLMContext([{"role": "user", "content": "Give one tip for a clear phone greeting."}])
    worker = PipelineWorker(Pipeline([service, Console()]), enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await worker.queue_frames([LLMContextFrame(context), EndFrame()])
    await runner.run()
    print()


if __name__ == "__main__":
    asyncio.run(main())
