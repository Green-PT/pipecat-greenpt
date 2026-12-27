"""Exercise text, interruption and tool history with Pipecat and a synthetic flight."""
import asyncio

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    EndFrame, FunctionCallResultProperties, InterruptionFrame, LLMContextFrame,
    LLMFullResponseEndFrame, LLMMessagesAppendFrame, LLMRunFrame, LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner
from pipecat_greenpt import DEFAULT_MODEL, GreenPTLLMService

MODELS = (DEFAULT_MODEL, "glm-5.4")
ROLE = "You are an airport assistant. Answer briefly. Use the gate tool when asked."
PROMPTS = (
    "Which city does Schiphol Airport serve? One short sentence.",
    "Give me 15 numbered tips for a flight, with one full sentence for each tip.",
    "Actually, just tell me what to have ready at boarding. One short sentence.",
    "Call get_gate once for flight GP27. Wait for the result.",
    "What gate did you find for my flight? Reply in one short sentence.",
)
TOOL = FunctionSchema(name="get_gate", description="Look up the departure gate.",
                      properties={"flight": {"type": "string", "enum": ["GP27"]}},
                      required=["flight"])


def messages(turn):
    return [{"role": "developer", "content": ROLE}, {"role": "user", "content": PROMPTS[turn]}]


class Monitor(FrameProcessor):
    def __init__(self, record):
        super().__init__()
        self.record = record
        self.partial = asyncio.Event()
        self.stopped = asyncio.Event()
        self.finished = asyncio.Event()
        self.text = ""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self.text += frame.text
            self.record("text", frame.text)
            if len(self.text.strip()) >= 32:
                self.partial.set()
        elif isinstance(frame, InterruptionFrame):
            self.record("interrupt", "InterruptionFrame")
            self.stopped.set()
        elif isinstance(frame, LLMFullResponseEndFrame):
            self.finished.set()
        await self.push_frame(frame, direction)


async def session(model, key, *, tools, record):
    monitor = Monitor(record)
    settings = GreenPTLLMService.Settings(model=model, max_tokens=512)
    if tools:
        settings = GreenPTLLMService.Settings(
            model=model, max_tokens=1536, extra={"reasoning_effort": "high"}
        )
    service = GreenPTLLMService(api_key=key, settings=settings)
    ready = asyncio.Event()

    async def on_result():
        ready.set()

    async def get_gate(params):
        if params.arguments != {"flight": "GP27"} or ready.is_set():
            raise ValueError("Unexpected tool call")
        record("tool", 'get_gate(flight="GP27")')
        result = {"gate": "B4"}
        record("result", result)
        await params.result_callback(result, properties=FunctionCallResultProperties(
            run_llm=False, on_context_updated=on_result
        ))

    if tools:
        service.register_function("get_gate", get_gate)
        context = LLMContext(messages(3), tools=[TOOL])
        pair = LLMContextAggregatorPair(context)
        pipeline = Pipeline([pair.user(), service, monitor, pair.assistant()])
    else:
        pipeline = Pipeline([service, monitor])
    worker = PipelineWorker(pipeline, enable_rtvi=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def send():
        for i in (range(3, 5) if tools else range(3)):
            monitor.text = ""
            monitor.partial.clear()
            monitor.finished.clear()
            record("user", PROMPTS[i])
            if i == 3:
                await worker.queue_frame(LLMRunFrame())
                await ready.wait()
                await monitor.finished.wait()
                continue
            if i == 4:
                await worker.queue_frame(LLMMessagesAppendFrame(
                    messages=[messages(4)[1]], run_llm=True
                ))
            else:
                await worker.queue_frame(LLMContextFrame(LLMContext(messages(i))))
            if i == 1:
                await monitor.partial.wait()
                if monitor.finished.is_set():
                    raise RuntimeError("The response finished before the interruption")
                await worker.queue_frame(InterruptionFrame())
                await monitor.stopped.wait()
            else:
                await monitor.finished.wait()
                if not monitor.text.strip() or (i == 4 and "B4" not in monitor.text):
                    raise RuntimeError("Unexpected reply")
                record("end", i)
        await worker.queue_frame(EndFrame())

    await asyncio.wait_for(asyncio.gather(runner.run(), send()), timeout=95)


def display(kind, value):
    if kind == "text":
        print(value, end="", flush=True)
    elif kind != "end":
        print(f"\n{kind}: {value}")


async def main():
    """Run one model against the EU API. Both sessions use billable requests."""
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Allow billable EU API calls")
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    key = os.environ["GREENPT_API_KEY"]
    for tools in (False, True):
        await session(args.model, key, tools=tools, record=display)
    print()


if __name__ == "__main__":
    asyncio.run(main())
