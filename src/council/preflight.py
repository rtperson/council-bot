# src/council/preflight.py
"""
Quick checks before a real run.

First, every model name must start with a provider CrewAI runs itself, like
`bedrock/...`. A name it doesn't recognize (a typo, a doubled
`COUNCIL_MODEL=COUNCIL_MODEL=...` line in .env, a missing prefix) is otherwise
handed to LiteLLM or to OpenAI, and fails later with an error that hides the cause.

Then, for Bedrock models (the Ollama check lives in local_models.py):

If any agent uses a `bedrock/...` model, ask AWS who we are signed in as
(STS GetCallerIdentity: free, no model tokens, needs no IAM permission) using
the same credentials and region CrewAI will use. A missing region, a missing
or expired sign-in, or a wrong profile then fails in seconds, with the fix,
instead of after CrewAI's retries. Nothing about the account is printed.
"""
from __future__ import annotations

import os

import yaml

from .local_models import AGENTS_YAML, models_in_use


class PreflightError(RuntimeError):
    pass


# ---------------------------------------------------------------- model names

def model_settings() -> list[tuple[str, str]]:
    """(where it is set, model name) for every model a run will use, matching models_in_use()."""
    found = [(key, os.environ[key].strip()) for key in ("COUNCIL_MODEL", "DECISION_MODEL")
             if os.getenv(key)]
    if os.getenv("COUNCIL_MODEL"):
        return found
    config = yaml.safe_load(AGENTS_YAML.read_text(encoding="utf-8")) or {}
    found += [(f"agents.yaml ({name})", str(a["llm"]).strip()) for name, a in config.items()
              if isinstance(a, dict) and a.get("llm")]
    return found


def known_providers() -> list[str]:
    """Providers CrewAI calls with its own client (not through LiteLLM)."""
    from crewai.llm import SUPPORTED_NATIVE_PROVIDERS

    return list(SUPPORTED_NATIVE_PROVIDERS)


def check_model_names() -> list[str]:
    """Raise PreflightError for a model name without a known `provider/` prefix. Returns the names checked."""
    providers = known_providers()
    problems = []
    for where, model in model_settings():
        provider = model.split("/", 1)[0].lower() if "/" in model else ""
        if provider in providers and model.split("/", 1)[1]:
            continue
        if "=" in model:
            hint = "it contains '=', so the setting name may be typed twice in .env"
        elif not provider:
            hint = "it has no provider prefix"
        else:
            hint = f"'{provider}' isn't a provider this app runs"
        problems.append(f"{where} is '{model}': {hint}")
    if problems:
        raise PreflightError(
            "A model name isn't in the form provider/model, e.g. bedrock/<inference-profile-id>. "
            + "; ".join(problems) + ". Known providers: " + ", ".join(providers) + "."
        )
    return sorted({m for _, m in model_settings()})


# ---------------------------------------------------------------- Bedrock

def bedrock_models() -> list[str]:
    """The `bedrock/...` model strings a run will use."""
    return sorted(m for m in models_in_use() if "/" in m and m.split("/", 1)[0].lower() == "bedrock")


def bedrock_region() -> str | None:
    """The region CrewAI's Bedrock client will use, read the way CrewAI reads it.

    CrewAI falls back to us-east-1 when neither variable is set; this check
    asks for an explicit region instead, so a run never lands somewhere by accident.
    """
    return os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION_NAME")


def _aws_session(region: str):
    """A boto3 session built from the same settings CrewAI's Bedrock client uses."""
    import boto3

    return boto3.Session(
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID") or None,
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY") or None,
        aws_session_token=os.getenv("AWS_SESSION_TOKEN") or None,
        region_name=region,
    )


def check_bedrock(timeout: float = 5.0) -> list[str]:
    """Raise PreflightError if Bedrock models are in use but AWS isn't set up. Returns the models checked."""
    wanted = bedrock_models()
    if not wanted:
        return []

    region = bedrock_region()
    if not region:
        hint = " AWS_REGION is set, but CrewAI doesn't read that one." if os.getenv("AWS_REGION") else ""
        raise PreflightError(
            "No AWS region is set for the Bedrock models. Set AWS_DEFAULT_REGION "
            "(CrewAI also accepts AWS_REGION_NAME)." + hint
        )

    try:
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError as e:
        raise PreflightError("Bedrock models need the AWS library (boto3). Run `uv sync`.") from e

    try:
        session = _aws_session(region)
        if session.get_credentials() is None:
            raise PreflightError(
                "No AWS credentials found for the Bedrock models. Set AWS_PROFILE to a profile "
                "from your AWS config, or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY."
            )
        sts = session.client(
            "sts",
            region_name=region,
            config=Config(connect_timeout=timeout, read_timeout=timeout, retries={"max_attempts": 1}),
        )
        sts.get_caller_identity()
    except PreflightError:
        raise
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "error")
        raise PreflightError(
            f"AWS didn't accept the credentials for the Bedrock models ({code}). If you sign in "
            "with AWS SSO, run `aws sso login`; otherwise check AWS_PROFILE or the access keys."
        ) from e
    except BotoCoreError as e:
        raise PreflightError(
            f"Couldn't check the AWS sign-in for the Bedrock models: {e}. Check AWS_PROFILE "
            "(if set) and your network connection."
        ) from e
    return wanted
