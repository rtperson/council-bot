"""
Model setup that CrewAI doesn't do for us.

Some Bedrock models reject the `stopSequences` request field (Amazon Ergo
answers "This model doesn't support the stopSequences field"). CrewAI's
Bedrock client always sends the agent's stop words there. For the models in
NO_STOP_SEQUENCES we leave the field out of the request. CrewAI's Bedrock
client also cuts the reply at the stop words after it arrives, so agents
behave the same; the model may just write a few extra tokens first.
"""
from __future__ import annotations

from typing import Any

# Matched anywhere in the Bedrock model ID, so `us.`, `global.` and in-region IDs all count.
NO_STOP_SEQUENCES = ("amazon.ergo",)


def needs_no_stop_sequences(model: str) -> bool:
    provider, _, model_id = model.partition("/")
    return provider.lower() == "bedrock" and any(m in model_id.lower() for m in NO_STOP_SEQUENCES)


def build_llm(model: Any) -> Any:
    """The model string as is, or a Bedrock client that leaves out stop sequences when the model needs that."""
    if not isinstance(model, str) or not needs_no_stop_sequences(model):
        return model
    from crewai.llms.providers.bedrock.completion import BedrockCompletion

    class BedrockWithoutStopSequences(BedrockCompletion):
        def _get_inference_config(self):
            config = super()._get_inference_config()
            config.pop("stopSequences", None)
            return config

    return BedrockWithoutStopSequences(model=model.partition("/")[2])
