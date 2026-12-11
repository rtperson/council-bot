"""The model-name check before a run (preflight.check_model_names). Offline."""
import pytest

from council.preflight import PreflightError, check_model_names


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("COUNCIL_MODEL", "DECISION_MODEL"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("model", ["bedrock/us.amazon.ergo-1.0", "ollama/qwen3:14b",
                                   "anthropic/claude-sonnet-5-5", "Bedrock/us.amazon.ergo-1.0"])
def test_known_providers_pass(monkeypatch, model):
    monkeypatch.setenv("COUNCIL_MODEL", model)
    assert check_model_names() == [model]


def test_doubled_setting_name_is_caught(monkeypatch):
    monkeypatch.setenv("COUNCIL_MODEL", "COUNCIL_MODEL=bedrock/us.amazon.ergo-1.0")
    with pytest.raises(PreflightError, match="COUNCIL_MODEL is .*typed twice in .env"):
        check_model_names()


def test_missing_prefix_is_caught(monkeypatch):
    monkeypatch.setenv("COUNCIL_MODEL", "us.amazon.ergo-1.0")
    with pytest.raises(PreflightError, match="no provider prefix"):
        check_model_names()


def test_unknown_provider_is_caught(monkeypatch):
    monkeypatch.setenv("COUNCIL_MODEL", "bedrok/us.amazon.ergo-1.0")
    with pytest.raises(PreflightError, match="'bedrok' isn't a provider"):
        check_model_names()


def test_empty_model_after_prefix_is_caught(monkeypatch):
    monkeypatch.setenv("COUNCIL_MODEL", "bedrock/")
    with pytest.raises(PreflightError):
        check_model_names()


def test_decision_model_is_checked_too(monkeypatch):
    monkeypatch.setenv("COUNCIL_MODEL", "bedrock/us.amazon.ergo-1.0")
    monkeypatch.setenv("DECISION_MODEL", "ergo")
    with pytest.raises(PreflightError, match="DECISION_MODEL is 'ergo'"):
        check_model_names()


def test_agents_yaml_models_pass_without_overrides():
    assert check_model_names()   # the shipped agents.yaml uses known providers
