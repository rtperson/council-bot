"""Model setup in council.llms: Bedrock models that reject stop sequences. Offline; no AWS calls."""
import pytest

from council.llms import build_llm, needs_no_stop_sequences

ERGO = "bedrock/us.amazon.ergo-1.0"


@pytest.fixture(autouse=True)
def aws_env(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")


@pytest.mark.parametrize("model, expected", [
    (ERGO, True),
    ("bedrock/global.amazon.ergo-1.0", True),
    ("bedrock/amazon.ergo-1.0", True),
    ("bedrock/us.anthropic.claude-sonnet-5-5", False),
    ("ollama/amazon.ergo", False),
])
def test_which_models_skip_stop_sequences(model, expected):
    assert needs_no_stop_sequences(model) is expected


def test_other_models_are_left_as_strings():
    assert build_llm("bedrock/us.anthropic.claude-sonnet-5-5") == "bedrock/us.anthropic.claude-sonnet-5-5"
    assert build_llm("ollama/qwen3:14b") == "ollama/qwen3:14b"
    marker = object()
    assert build_llm(marker) is marker


def test_ergo_request_has_no_stop_sequences():
    llm = build_llm(ERGO)
    llm.stop = ["\nObservation:"]
    config = llm._get_inference_config()
    assert "stopSequences" not in config
    assert llm.provider == "bedrock" and llm.model == "us.amazon.ergo-1.0"


def test_ergo_reply_is_still_cut_at_the_stop_word():
    llm = build_llm(ERGO)
    llm.stop = ["\nObservation:"]
    assert llm._apply_stop_words("Action: x\nObservation: made up") == "Action: x"


def test_claude_still_sends_stop_sequences():
    from crewai import LLM
    llm = LLM(model="bedrock/us.anthropic.claude-sonnet-5-5", stop=["\nObservation:"])
    assert llm._get_inference_config()["stopSequences"] == ["\nObservation:"]


def test_agents_get_the_ergo_client(monkeypatch):
    monkeypatch.setenv("COUNCIL_MODEL", ERGO)
    from council.crew import TriageCrew
    agent = TriageCrew().moderator()
    assert "stopSequences" not in agent.llm._get_inference_config()
    assert agent.llm.model == "us.amazon.ergo-1.0"


def test_ergo_call_sends_no_stop_sequences_and_cuts_the_reply(monkeypatch):
    sent = {}

    class FakeBedrock:
        def converse(self, **kwargs):
            sent.update(kwargs)
            return {"output": {"message": {"role": "assistant",
                                           "content": [{"text": "Thought: done\nObservation: made up"}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 5, "outputTokens": 7}}

    llm = build_llm(ERGO)
    llm.stop = ["\nObservation:"]
    monkeypatch.setattr(llm, "_get_sync_client", lambda: FakeBedrock())
    assert llm.call("hi") == "Thought: done"
    assert "stopSequences" not in sent["inferenceConfig"]
