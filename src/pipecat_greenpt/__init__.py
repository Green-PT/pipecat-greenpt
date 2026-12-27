"""GreenPT chat service for Pipecat pipelines."""
from pipecat.services.openai.llm import OpenAILLMService

DEFAULT_MODEL = "deepseek-v4.1-flash-1214"


class GreenPTLLMService(OpenAILLMService):
    """Stream GreenPT chat completions using Pipecat's OpenAI message and frame adapters."""

    _requires_api_key = True

    def __init__(self, *, api_key: str, settings: OpenAILLMService.Settings | None = None, **kwargs):
        """Configure the fixed GreenPT EU endpoint.

        Args:
            api_key: GreenPT API key.
            settings: Runtime settings including model, sampling parameters and extra request options.
            **kwargs: Remaining Pipecat service options.
        """
        if not api_key or any(c.isspace() for c in api_key):
            raise ValueError("A GreenPT API key is required.")
        defaults = self.Settings(model=DEFAULT_MODEL)
        if settings is not None:
            defaults.apply_update(settings)
        super().__init__(
            api_key=api_key, base_url="https://api.greenpt.ai/v1", settings=defaults, **kwargs
        )

    def build_chat_completion_params(self, params_from_context) -> dict:
        """Prefer shorter reasoning for voice turns, respecting explicit settings."""
        params = super().build_chat_completion_params(params_from_context)
        effort = {DEFAULT_MODEL: "none", "glm-5.4": "low"}.get(params["model"])
        if effort and "reasoning_effort" not in (params.get("extra_body") or {}):
            params.setdefault("reasoning_effort", effort)
        return params
