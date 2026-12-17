"""
Shared A2A server/client plumbing, CLI flags, and LLM configuration for Python-A2A-Lab.

Uses the vendor SDKs directly, with no LangChain:
- ``google-genai`` for Gemini.
- ``openai`` for OpenAI-compatible endpoints: Ollama (Llama, Qwen, Phi) and Groq.
"""

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import uvicorn
from a2a.client import A2ACardResolver, Client, ClientConfig, ClientFactory
from a2a.helpers.proto_helpers import get_stream_response_text, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_rest_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Role,
    SendMessageRequest,
)
from a2a.utils.constants import TransportProtocol
from dotenv import load_dotenv
from starlette.applications import Starlette

if TYPE_CHECKING:
    from google import genai
    from openai import OpenAI

# Load .env into os.environ without overriding variables already set in the shell.
load_dotenv(Path(__file__).with_name(".env"), override=False)

PROVIDERS_PATH: Path = Path(__file__).with_name("providers.json")
DEFAULT_TEMPERATURE: float = 0.2
DEFAULT_MAX_TOKENS: int = 2048

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 9001
TIMEZONE_PATTERN: re.Pattern[str] = re.compile(r"\b([A-Za-z]+/[A-Za-z_]+)\b")
UTC_PATTERN: re.Pattern[str] = re.compile(r"\bUTC\b", re.IGNORECASE)
DATE_PATTERN: re.Pattern[str] = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


# ---------------------------------------------------------------------------
# Shared demo tools (deterministic, no LLM). Every lesson uses these two.
# ---------------------------------------------------------------------------


def current_time_in_zone(timezone_name: str) -> str | None:
    """Return the current date and time in an IANA timezone.

    :param timezone_name: IANA timezone name such as ``Asia/Kolkata`` or ``UTC``.
    :return: Timestamp formatted as ``YYYY-MM-DD HH:MM:SS TZ``, or ``None`` if the timezone is unknown.
    """
    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        return None
    return datetime.now(zone).strftime("%Y-%m-%d %H:%M:%S %Z")


def get_current_time(text: str) -> str:
    """Answer with the current time in the IANA timezone named in ``text``, or UTC.

    The Time Agent uses this. It has a clock, so it can answer "now" questions.

    :param text: Message text that may contain an IANA timezone such as ``Asia/Kolkata``.
    :return: Reply sentence with the current time, or a hint if the timezone is unknown.
    """
    match = TIMEZONE_PATTERN.search(text)
    tz_name = match.group(1) if match else "UTC"
    now_text = current_time_in_zone(tz_name)
    if now_text is None:
        return f"Unknown timezone '{tz_name}'. Use an IANA name like 'Asia/Kolkata'."
    note = "" if match or UTC_PATTERN.search(text) else " (no timezone given, so UTC)"
    return f"Current time in {tz_name}{note}: {now_text}"


def days_between(text: str) -> str:
    """Count the days between the first two ``YYYY-MM-DD`` dates in ``text``.

    The Date Diff Agent uses this. It has no clock, so it never guesses today's date.

    :param text: Message text containing two ISO dates, start first.
    :return: Reply sentence with the day difference, or a request for the missing dates.
    """
    raw_dates = DATE_PATTERN.findall(text)
    if len(raw_dates) < 2:
        return (
            "I do not know today's date. Provide two YYYY-MM-DD dates "
            "(start date and end date), e.g. 'from 2026-12-17 to 2026-12-25'."
        )
    try:
        start = date.fromisoformat(raw_dates[0])
        end = date.fromisoformat(raw_dates[1])
    except ValueError as exc:
        return f"Invalid calendar date: {exc}"
    delta = (end - start).days
    if delta > 0:
        return f"{delta} day(s) from {start.isoformat()} to {end.isoformat()}."
    if delta == 0:
        return f"{start.isoformat()} and {end.isoformat()} are the same day (0 days)."
    return f"{end.isoformat()} is {-delta} day(s) before {start.isoformat()}."


# ---------------------------------------------------------------------------
# A2A server and client helpers
# ---------------------------------------------------------------------------


def build_agent_card(
    name: str,
    description: str,
    url: str,
    skills: Sequence[AgentSkill],
    *,
    streaming: bool = False,
    version: str = "1.0.0",
) -> AgentCard:
    """Build an ``AgentCard`` advertising the REST (``HTTP+JSON``) A2A binding.

    :param name: Human-readable agent name.
    :param description: Short summary of what the agent does.
    :param url: Base URL where the agent listens (e.g. ``http://127.0.0.1:9001``).
    :param skills: One or more ``AgentSkill`` entries offered by the agent.
    :param streaming: Whether the agent supports SSE streaming via ``POST /message:stream``.
    :param version: Semantic version string for the agent.
    :return: Populated ``AgentCard`` protobuf message.
    """
    return AgentCard(
        name=name,
        description=description,
        version=version,
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding=TransportProtocol.HTTP_JSON,
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(streaming=streaming),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=list(skills),
    )


def create_a2a_app(agent_card: AgentCard, agent_executor: AgentExecutor) -> Starlette:
    """Wire an ``AgentExecutor`` and ``InMemoryTaskStore`` to A2A REST routes.

    :param agent_card: Agent Card published at ``/.well-known/agent-card.json``.
    :param agent_executor: Executor that handles incoming A2A requests.
    :return: Starlette ASGI application serving the Agent Card and REST routes.
    """
    request_handler = DefaultRequestHandler(
        agent_executor=agent_executor,
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )
    routes = [
        *create_agent_card_routes(agent_card),
        *create_rest_routes(request_handler),
    ]
    return Starlette(routes=routes)


def serve_agent(
    agent_card: AgentCard,
    agent_executor: AgentExecutor,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> None:
    """Start a single A2A agent with Uvicorn on ``host:port``.

    :param agent_card: Agent Card published by this server.
    :param agent_executor: Executor handling incoming A2A requests.
    :param host: Bind interface (defaults to ``127.0.0.1``).
    :param port: TCP port to listen on (defaults to ``9001``).
    :return: None. Blocks until the server stops.
    """
    base_url = f"http://{host}:{port}"
    print(f"Starting {agent_card.name} on {base_url}")
    print(f"Agent Card: {base_url}/.well-known/agent-card.json")
    uvicorn.run(create_a2a_app(agent_card, agent_executor), host=host, port=port)


async def serve_agents(
    specs: Sequence[tuple[AgentCard, AgentExecutor, int]],
    host: str = DEFAULT_HOST,
) -> None:
    """Run multiple A2A agents concurrently in one process.

    :param specs: Sequence of ``(agent_card, agent_executor, port)`` tuples.
    :param host: Bind interface for all servers (defaults to ``127.0.0.1``).
    :return: None. Runs until all servers shut down.
    """
    servers = [
        uvicorn.Server(
            uvicorn.Config(
                create_a2a_app(card, executor),
                host=host,
                port=port,
                log_level="warning",
            )
        )
        for card, executor, port in specs
    ]
    for card, _, port in specs:
        print(f"Starting {card.name} on http://{host}:{port}")
    print("Agent Cards: /.well-known/agent-card.json on each port")
    await asyncio.gather(*(server.serve() for server in servers))


async def discover_agent(httpx_client: httpx.AsyncClient, base_url: str) -> AgentCard:
    """Fetch an agent's ``AgentCard`` from ``/.well-known/agent-card.json``.

    :param httpx_client: Shared async HTTP client.
    :param base_url: Agent base URL (e.g. ``http://127.0.0.1:9001``).
    :return: Resolved ``AgentCard``.
    :raises AgentCardResolutionError: If the card cannot be fetched or parsed.
    """
    resolver = A2ACardResolver(httpx_client=httpx_client, base_url=base_url)
    return await resolver.get_agent_card()


def create_rest_client(
    httpx_client: httpx.AsyncClient,
    agent_card: AgentCard,
    *,
    streaming: bool = False,
) -> Client:
    """Create an A2A REST (``HTTP+JSON``) client for a discovered ``AgentCard``.

    :param httpx_client: Shared async HTTP client.
    :param agent_card: Target agent's discovered ``AgentCard``.
    :param streaming: When ``True``, use ``POST /message:stream`` (SSE) instead of ``POST /message:send``.
    :return: Configured A2A ``Client`` instance.
    """
    return ClientFactory(
        ClientConfig(
            streaming=streaming,
            httpx_client=httpx_client,
            supported_protocol_bindings=[TransportProtocol.HTTP_JSON],
        )
    ).create(agent_card)


class FunctionAgentExecutor(AgentExecutor):
    """Wrap a plain ``(str) -> str`` function as a stateless ``AgentExecutor``."""

    def __init__(self, handler: Callable[[str], str]) -> None:
        """Bind a deterministic text handler to this executor.

        :param handler: Callable mapping incoming user text to reply text.
        :return: None.
        """
        self._handler = handler

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Run ``handler`` on the user's input and enqueue the text reply.

        :param context: Incoming A2A request context.
        :param event_queue: Queue receiving the reply message.
        :return: None.
        """
        question = context.get_user_input().strip()
        await event_queue.enqueue_event(new_text_message(self._handler(question)))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Reject task cancellation requests for stateless function agents.

        :param context: Cancellation request context.
        :param event_queue: Event queue for the canceled task.
        :return: None.
        :raises NotImplementedError: Always raised because cancel is unsupported.
        """
        raise NotImplementedError("Cancel is not supported in this demo.")


async def send_text_message(
    httpx_client: httpx.AsyncClient,
    agent_card: AgentCard,
    text: str,
) -> str:
    """Send one non-streaming REST text message and return the agent's reply.

    :param httpx_client: Shared async HTTP client.
    :param agent_card: Target agent's discovered ``AgentCard``.
    :param text: User message text to send.
    :return: Combined reply text from the agent (empty string if none).
    """
    client = create_rest_client(httpx_client, agent_card, streaming=False)
    request = SendMessageRequest(message=new_text_message(text, role=Role.ROLE_USER))
    replies: list[str] = []
    async for event in client.send_message(request):
        reply_text = get_stream_response_text(event)
        if reply_text:
            replies.append(reply_text)
    return "\n".join(replies)


# ---------------------------------------------------------------------------
# LLM provider configuration and direct SDK calls
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderConfig:
    """Resolved provider, model, and generation settings for one LLM client.

    :param name: Provider key from ``providers.json``, for example ``gemini``.
    :param model: Full model name sent to the API.
    :param base_url: OpenAI-compatible base URL, or ``None`` for Gemini.
    :param api_key: API key used to authenticate.
    :param temperature: Optional sampling temperature override.
    :param max_tokens: Maximum tokens in the model reply.
    """

    name: str
    model: str
    base_url: str | None
    api_key: str
    temperature: float | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS


def _load_providers() -> dict[str, dict[str, Any]]:
    """Read the provider catalog from ``providers.json``.

    :return: Mapping of provider names to their configuration dictionaries.
    """
    return json.loads(PROVIDERS_PATH.read_text(encoding="utf-8"))


def add_provider_args(parser: argparse.ArgumentParser) -> None:
    """Register common LLM CLI flags (``--provider``, ``--model``, ``--temperature``, ``--max-tokens``).

    :param parser: Argument parser (or subparser) to extend.
    :return: None.
    """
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
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature (0 is most deterministic; ignored for Gemini).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum number of tokens in the reply (default: {DEFAULT_MAX_TOKENS}).",
    )


def load_provider(
    name: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> ProviderConfig:
    """Resolve a provider and model from ``providers.json`` and the environment.

    :param name: Provider key. Defaults to the ``LLM_PROVIDER`` env var, then ``ollama``.
    :param model: Model alias from ``providers.json`` or a full model name. Defaults to the provider's ``default_model``.
    :param temperature: Optional sampling temperature override.
    :param max_tokens: Maximum tokens in the reply.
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
        temperature=temperature,
        max_tokens=max_tokens,
    )


@cache
def _gemini_client(api_key: str) -> "genai.Client":
    """Create and cache a ``google.genai.Client`` for ``api_key``.

    :param api_key: Gemini API key.
    :return: Cached Gemini SDK client.
    """
    from google import genai

    return genai.Client(api_key=api_key)


@cache
def _openai_client(api_key: str, base_url: str | None) -> "OpenAI":
    """Create and cache an ``openai.OpenAI`` client for ``base_url``.

    :param api_key: API key (or placeholder for Ollama).
    :param base_url: OpenAI-compatible base URL.
    :return: Cached OpenAI SDK client.
    """
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url)


def generate_text(
    config: ProviderConfig,
    user_prompt: str,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Send one prompt to the configured model and return the reply text.

    :param config: Resolved provider configuration from ``load_provider``.
    :param user_prompt: User message text.
    :param system_prompt: Optional system instruction.
    :param temperature: Sampling temperature override (defaults to ``config.temperature``). Ignored for Gemini.
    :param max_tokens: Maximum tokens override (defaults to ``config.max_tokens``).
    :return: Reply text. Empty string if the model returned none.
    """
    effective_temp = config.temperature if temperature is None else temperature
    effective_max = config.max_tokens if max_tokens is None else max_tokens
    if config.name == "gemini":
        if effective_temp is not None:
            print(
                f"Note: temperature is not supported for Gemini model '{config.model}' and will be ignored.",
                file=sys.stderr,
            )
        return _generate_gemini(config, user_prompt, system_prompt, effective_max)
    resolved_temp = DEFAULT_TEMPERATURE if effective_temp is None else effective_temp
    return _generate_openai_compatible(
        config, user_prompt, system_prompt, resolved_temp, effective_max
    )


def _generate_gemini(
    config: ProviderConfig,
    user_prompt: str,
    system_prompt: str | None,
    max_tokens: int,
) -> str:
    """Call the Gemini ``models.generate_content`` API directly.

    :param config: Resolved Gemini provider configuration.
    :param user_prompt: User message text.
    :param system_prompt: Optional system instruction.
    :param max_tokens: Maximum output tokens.
    :return: Reply text, or empty string if none.
    """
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
    """Call an OpenAI-compatible chat completions endpoint (Ollama or Groq).

    :param config: Resolved provider configuration.
    :param user_prompt: User message text.
    :param system_prompt: Optional system instruction.
    :param temperature: Sampling temperature.
    :param max_tokens: Maximum tokens in the reply.
    :return: Reply text, or empty string if none.
    """
    client = _openai_client(config.api_key, config.base_url)
    messages: list[dict[str, str]] = []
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
