# GreenPT for Pipecat

`GreenPTLLMService` adds GreenPT chat completions to Pipecat's text LLM stage. It uses the EU API at `https://api.greenpt.ai/v1`. Pipecat handles message formatting, response frames, interruption and client cleanup. The GreenPT team maintains this integration. We used AI assistance for development and testing.

[Watch the 52-second live API demo](live-demo.mp4) · [Run the airport example](examples/airport.py)

| Model ID | Default reasoning effort for voice turns |
| --- | --- |
| `deepseek-v4.1-flash-1214` | `none` |
| `glm-5.4` | `low` |

Both support `low`, `high` and `max`. GLM-5.4 cannot turn reasoning off. Explicit settings take priority. Other model IDs retain the server's default. Check [reasoning options](https://docs.greenpt.ai/reasoning) and [model availability](https://docs.greenpt.ai/models) before deployment.

## Install from source

Use Python 3.11 or later. To install directly from GitHub, run `uv add git+https://github.com/Green-PT/pipecat-greenpt.git`. To run the tests, clone this repository and run the following commands in its root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install '.[test]'
.venv/bin/python -m unittest discover -s tests -v
```

The tests block outgoing connections. They run the full example for both models with simulated server events and verify that an explicit reasoning setting reaches the request.

## Add to a pipeline

Store a [GreenPT API key](https://account.greenpt.ai/api/keys) in `GREENPT_API_KEY` via your secret manager. An API credit key can access both models. Pro Max supports only DeepSeek of this pair. Message content and any tool context are sent to GreenPT. Review your Pipecat logging settings before processing private conversations.

```python
import os
from pipecat.pipeline.pipeline import Pipeline
from pipecat_greenpt import GreenPTLLMService

def build_pipeline(input_processor, output_processor):
    service = GreenPTLLMService(
        api_key=os.environ["GREENPT_API_KEY"],
        settings=GreenPTLLMService.Settings(model="glm-5.4", extra={"reasoning_effort": "low"}),
    )
    return Pipeline([input_processor, service, output_processor])
```

The input processor must supply Pipecat LLM context frames. Route the output to a text processor or a text-to-speech service. The [single-turn example](examples/chat.py) supplies the context and prints the text frames without a microphone.

The next command sends a **billable** request. Omit `GREENPT_MODEL` to use the DeepSeek snapshot.

```bash
GREENPT_MODEL=glm-5.4 .venv/bin/python examples/chat.py
```

## Live EU API demo

The [recording](live-demo.mp4) shows actual Pipecat text frames, an interruption, a fresh reply and a tool call for each model. DeepSeek starts at 00:00 and GLM-5.4 at 00:26. Playback is slowed for readability. The flight and the local gate lookup are fictional.

On December 27, 2026, both models accepted a `developer` message and streamed replies through GreenPT’s EU endpoint. In a separate session at `reasoning_effort="high"`, each model called `get_gate`. Pipecat’s context aggregators preserved the assistant tool call and its result. Both models answered the next user message with gate B4. This run used Python 3.12.12, Pipecat 1.19.0 and OpenAI Python 3.76.1. It tested the text pipeline only.

With `GREENPT_API_KEY` set, choose one of the following **billable** commands. Each run is designed to make five requests.

```bash
.venv/bin/python examples/airport.py --live deepseek-v4.1-flash-1214
.venv/bin/python examples/airport.py --live glm-5.4
```

## Reproduce the offline interruption demonstration

```bash
.venv/bin/python examples/offline_pipeline.py
```

This example needs the test dependencies. It runs both models through the Pipecat pipeline with scripted streaming responses. It interrupts the first greeting, queues a new turn and checks that no old text leaks through. The [36-second video](demo.mp4) displays the recorded frame log with additional pauses for readability. It does not measure network latency.
