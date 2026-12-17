"""
Provider configuration and LLM calls for Python-A2A-Lab.

Uses the vendor SDKs directly, with no LangChain:
- ``google-genai`` for Gemini.
- ``openai`` for OpenAI-compatible endpoints: Ollama (Llama, Qwen, Phi) and Groq.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from dotenv import load_dotenv

# Load .env into os.environ without overriding variables already set in the shell.
load_dotenv(Path(__file__).with_name(".env"), override=False)

PROVIDERS_PATH = Path(__file__).with_name("providers.json")
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 2048


@dataclass(frozen=True)
class ProviderConfig:
    """Resolved provider and model for one LLM client.

    :param name: Provider key from ``providers.json``, for example ``gemini``.
    :param model: Full model name sent to the API.
    :param base_url: OpenAI-compatible base URL, or None for Gemini.
    :param api_key: API key used to authenticate.
    """

    name: str
    model: str
    base_url: str | None
    api_key: str


def _load_providers() -> dict[str, dict]:
    """Read the provider catalog from ``providers.json``."""
    return json.loads(PROVIDERS_PATH.read_text(encoding="utf-8"))


def add_provider_args(parser: argparse.ArgumentParser) -> None:
    """Register common ``--provider`` and ``--model`` CLI flags on ``parser``."""
    providers = _load_providers()
    parser.add_argument(
        "--provider",
        choices=tuple(providers),
        default=os.getenv("LLM_PROVIDER", "ollama").casefold(),
        help="Provider to use (default: LLM_PROVIDER or ollama).",
    )
    parser.add_argument(
        "--model",
        help="Model alias from providers.json or full model name (default: provider's default_model).",
    )


def load_provider(name: str | None = None, model: str | None = None) -> ProviderConfig:
    """Resolve a provider and model from ``providers.json`` and the environment.

    :param name: Provider key. Defaults to the ``LLM_PROVIDER`` env var, then ``ollama``.
    :param model: Model alias from ``providers.json`` or a full model name. Defaults to the provider's ``default_model``.
    :return: Resolved provider configuration.
    :raises ValueError: If the provider is unknown or its API key env var is missing.
    """
    providers = _load_providers()
    provider_name = (name or os.getenv("LLM_PROVIDER", "ollama")).strip().casefold()
    if provider_name not in providers:
        raise ValueError(
            f"Unsupported provider '{provider_name}'. Choose one of: {', '.join(providers)}."
        )

    entry = providers[provider_name]
    aliases = dict(entry.get("models") or {})
    requested = (model or "").strip()
    resolved_model = (
        aliases.get(requested, requested) if requested else entry["default_model"]
    )

    api_key = entry["api_key"] or os.getenv(entry["api_key_env"] or "", "")
    if not api_key:
        raise ValueError(
            f"Set {entry['api_key_env']} to use the '{provider_name}' provider."
        )

    return ProviderConfig(
        name=provider_name,
        model=resolved_model,
        base_url=entry.get("base_url"),
        api_key=api_key,
    )


@cache
def _gemini_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


@cache
def _openai_client(api_key: str, base_url: str | None):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url)


def generate_text(
    config: ProviderConfig,
    user_prompt: str,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Send one prompt to the configured model and return the reply text.

    :param config: Resolved provider configuration from ``load_provider``.
    :param user_prompt: User message text.
    :param system_prompt: Optional system instruction.
    :param temperature: Sampling temperature. Ignored for Gemini, with a stderr notice if explicitly set.
    :param max_tokens: Maximum tokens in the reply.
    :return: Reply text. Empty string if the model returned none.
    """
    if config.name == "gemini":
        if temperature is not None:
            print(
                f"Note: temperature is not supported for Gemini model '{config.model}' and will be ignored.",
                file=sys.stderr,
            )
        return _generate_gemini(config, user_prompt, system_prompt, max_tokens)
    resolved_temp = DEFAULT_TEMPERATURE if temperature is None else temperature
    return _generate_openai_compatible(
        config, user_prompt, system_prompt, resolved_temp, max_tokens
    )


def _generate_gemini(
    config: ProviderConfig,
    user_prompt: str,
    system_prompt: str | None,
    max_tokens: int,
) -> str:
    from google.genai import types

    response = _gemini_client(config.api_key).models.generate_content(
        model=config.model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max_tokens,
        ),
    )
    return response.text or ""


def _generate_openai_compatible(
    config: ProviderConfig,
    user_prompt: str,
    system_prompt: str | None,
    temperature: float,
    max_tokens: int,
) -> str:
    client = _openai_client(config.api_key, config.base_url)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    response = client.chat.completions.create(
        model=config.model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""
