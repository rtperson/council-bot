"""The AWS check before a run that uses Bedrock models (preflight.check_bedrock). Offline; no AWS calls."""
import pytest
from botocore.exceptions import ClientError, ProfileNotFound

from council import preflight
from council.preflight import PreflightError, check_bedrock

MODEL = "bedrock/us.anthropic.claude-sonnet-5-5"
AWS_VARS = ("AWS_DEFAULT_REGION", "AWS_REGION_NAME", "AWS_REGION", "AWS_PROFILE",
            "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")


class FakeSession:
    """Stands in for boto3.Session: no network, configurable outcome."""

    def __init__(self, credentials=object(), error=None):
        self.credentials, self.error, self.calls = credentials, error, []

    def get_credentials(self):
        return self.credentials

    def client(self, service, **kwargs):
        session = self

        class Sts:
            def get_caller_identity(self):
                session.calls.append((service, kwargs.get("region_name")))
                if session.error:
                    raise session.error
                return {"Account": "000000000000"}

        return Sts()


@pytest.fixture
def aws(monkeypatch):
    """Clear real AWS settings, use a Bedrock model, and swap in a fake session."""
    for var in AWS_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COUNCIL_MODEL", MODEL)
    monkeypatch.delenv("DECISION_MODEL", raising=False)

    def use(session: FakeSession) -> FakeSession:
        monkeypatch.setattr(preflight, "_aws_session", lambda region: session)
        return session

    return use


def test_no_bedrock_models_means_no_check(aws, monkeypatch):
    monkeypatch.setenv("COUNCIL_MODEL", "openai/gpt-5.4-mini")
    session = aws(FakeSession())
    assert check_bedrock() == []
    assert session.calls == []


def test_signed_in_with_a_region_passes(aws, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "test-region-1")
    session = aws(FakeSession())
    assert check_bedrock() == [MODEL]
    assert session.calls == [("sts", "test-region-1")]


def test_region_name_variable_is_accepted_too(aws, monkeypatch):
    monkeypatch.setenv("AWS_REGION_NAME", "test-region-1")
    aws(FakeSession())
    assert check_bedrock() == [MODEL]


def test_missing_region_fails_with_the_fix(aws):
    aws(FakeSession())
    with pytest.raises(PreflightError, match="AWS_DEFAULT_REGION"):
        check_bedrock()


def test_aws_region_alone_gets_a_hint_because_crewai_ignores_it(aws, monkeypatch):
    monkeypatch.setenv("AWS_REGION", "test-region-1")
    aws(FakeSession())
    with pytest.raises(PreflightError, match="doesn't read that one"):
        check_bedrock()


def test_no_credentials_fails_with_the_fix(aws, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "test-region-1")
    aws(FakeSession(credentials=None))
    with pytest.raises(PreflightError, match="AWS_PROFILE"):
        check_bedrock()


def test_rejected_credentials_name_the_error_code(aws, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "test-region-1")
    denied = ClientError({"Error": {"Code": "ExpiredToken", "Message": "x"}}, "GetCallerIdentity")
    aws(FakeSession(error=denied))
    with pytest.raises(PreflightError, match="ExpiredToken"):
        check_bedrock()


def test_unknown_profile_fails_cleanly(aws, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "test-region-1")

    def bad_session(region):
        raise ProfileNotFound(profile="missing")

    monkeypatch.setattr(preflight, "_aws_session", bad_session)
    with pytest.raises(PreflightError, match="AWS_PROFILE"):
        check_bedrock()


def test_messages_never_show_account_details(aws, monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "test-region-1")
    denied = ClientError({"Error": {"Code": "AccessDenied", "Message": "arn:aws:iam::000000000000:user/x"}},
                         "GetCallerIdentity")
    aws(FakeSession(error=denied))
    with pytest.raises(PreflightError) as e:
        check_bedrock()
    assert "000000000000" not in str(e.value) and "arn:" not in str(e.value)
