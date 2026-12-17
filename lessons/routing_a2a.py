"""
Lesson 4: Multi-agent routing (LLM host).

Run the specialists in one terminal and the host in another:

    uv run python -B -m lessons.routing_a2a server
    uv run python -B -m lessons.routing_a2a client "What time is it in Asia/Kolkata?"
    uv run python -B -m lessons.routing_a2a client "How many days until 2026-12-25?"

The server runs two deterministic A2A specialists:
- Time Agent on port 9001 answers time questions.
- Days Agent on port 9002 counts days until a YYYY-MM-DD date.

The client is the host. It discovers both Agent Cards, asks the LLM (via
config.py) which specialist should answer, then sends the question to that
specialist over REST. This is the only lesson that calls an LLM.
"""

import argparse
import asyncio
import re
from collections.abc import Callable
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import uvicorn
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.client.errors import AgentCardResolutionError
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
from starlette.applications import Starlette

from config import ProviderConfig, add_provider_args, generate_text, load_provider

HOST = "127.0.0.1"
TIME_PORT = 9001
DAYS_PORT = 9002
SPECIALIST_URLS = {
    "time": f"http://{HOST}:{TIME_PORT}",
    "days": f"http://{HOST}:{DAYS_PORT}",
}
SPECIALIST_LABELS = tuple(SPECIALIST_URLS)
DEFAULT_QUESTION = "What time is it in Asia/Kolkata?"
TIMEZONE_PATTERN = re.compile(r"\b([A-Za-z]+/[A-Za-z_]+)\b")
DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
ROUTER_SYSTEM_PROMPT = (
    "You route user questions to one specialist agent. "
    "Reply with exactly one label: time or days. No other text."
)


# ---------------------------------------------------------------------------
# Specialist answers (deterministic, no LLM)
# ---------------------------------------------------------------------------


def answer_time(question: str) -> str:
    """Return the current time in the timezone named in the question, or UTC."""
    match = TIMEZONE_PATTERN.search(question)
    tz_name = match.group(1) if match else "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return f"Unknown timezone '{tz_name}'. Use an IANA name like 'Asia/Kolkata'."
    now = datetime.now(tz)
    note = "" if match else " (no timezone given, so UTC)"
    return f"Current time in {tz_name}{note}: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"


def answer_days(question: str) -> str:
    """Return how many days remain until the YYYY-MM-DD date in the question."""
    match = DATE_PATTERN.search(question)
    if not match:
        return "Please include a date in YYYY-MM-DD format, like 2026-12-25."
    try:
        target = date.fromisoformat(match.group(1))
    except ValueError:
        return f"'{match.group(1)}' is not a real calendar date."
    delta = (target - datetime.now(timezone.utc).date()).days
    if delta > 0:
        return f"{delta} day(s) until {target.isoformat()}."
    if delta == 0:
        return f"{target.isoformat()} is today."
    return f"{target.isoformat()} was {-delta} day(s) ago."


# ---------------------------------------------------------------------------
# Server side: two specialists served from one process
# ---------------------------------------------------------------------------


class SpecialistExecutor(AgentExecutor):
    """Replies to each message with the answer function for one specialist."""

    def __init__(self, answer: Callable[[str], str]) -> None:
        self._answer = answer

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        question = context.get_user_input().strip()
        await event_queue.enqueue_event(new_text_message(self._answer(question)))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Cancel is not supported in this demo.")


def build_card(
    name: str,
    description: str,
    port: int,
    skill_id: str,
    skill_name: str,
    skill_description: str,
    examples: list[str],
) -> AgentCard:
    """Describe one specialist's identity, transport, and skill."""
    return AgentCard(
        name=name,
        description=description,
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=f"http://{HOST}:{port}",
                protocol_binding=TransportProtocol.HTTP_JSON,
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[
            AgentSkill(
                id=skill_id,
                name=skill_name,
                description=skill_description,
                tags=["routing"],
                examples=examples,
            )
        ],
    )


def build_specialist_app(card: AgentCard, answer: Callable[[str], str]) -> Starlette:
    request_handler = DefaultRequestHandler(
        agent_executor=SpecialistExecutor(answer),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    routes = [
        *create_agent_card_routes(card),
        *create_rest_routes(request_handler),
    ]
    return Starlette(routes=routes)


async def run_server() -> None:
    time_card = build_card(
        name="Time Agent",
        description="Answers questions about the current time in a named timezone.",
        port=TIME_PORT,
        skill_id="get_current_time",
        skill_name="Get Current Time",
        skill_description="Returns the current time in an IANA timezone such as Asia/Kolkata.",
        examples=["What time is it in Asia/Kolkata?", "Current time in UTC"],
    )
    days_card = build_card(
        name="Days Agent",
        description="Counts how many days remain until a given calendar date.",
        port=DAYS_PORT,
        skill_id="days_until",
        skill_name="Days Until",
        skill_description="Returns the number of days until a YYYY-MM-DD date.",
        examples=["How many days until 2026-12-25?"],
    )
    specialists = [
        (time_card, answer_time, TIME_PORT),
        (days_card, answer_days, DAYS_PORT),
    ]
    servers = [
        uvicorn.Server(
            uvicorn.Config(
                build_specialist_app(card, answer),
                host=HOST,
                port=port,
                log_level="warning",
            )
        )
        for card, answer, port in specialists
    ]
    for card, _, port in specialists:
        print(f"Starting {card.name} on http://{HOST}:{port}")
    print("Agent Cards: /.well-known/agent-card.json on each port")
    await asyncio.gather(*(server.serve() for server in servers))


# ---------------------------------------------------------------------------
# Client side: the host
# ---------------------------------------------------------------------------


def build_router_prompt(question: str, cards: dict[str, AgentCard]) -> str:
    """List each specialist's discovered name and description, then the question."""
    lines = [
        f"- {label}: {card.name}. {card.description}" for label, card in cards.items()
    ]
    return "Agents:\n" + "\n".join(lines) + f"\n\nQuestion: {question}"


def parse_label(reply: str) -> str | None:
    """Return the label if the reply is exactly one known label, otherwise None."""
    cleaned = reply.strip().strip("`'\".").lower()
    return cleaned if cleaned in SPECIALIST_LABELS else None


async def route_question(
    provider: ProviderConfig, question: str, cards: dict[str, AgentCard]
) -> str:
    """Ask the LLM which specialist should answer. Raises if the reply is not a label."""
    reply = await asyncio.to_thread(
        generate_text,
        provider,
        build_router_prompt(question, cards),
        ROUTER_SYSTEM_PROMPT,
    )
    label = parse_label(reply)
    if label is None:
        raise RuntimeError(f"Router returned {reply!r}; expected 'time' or 'days'.")
    return label


async def run_client(
    question: str, provider_name: str | None = None, model: str | None = None
) -> None:
    try:
        provider = load_provider(provider_name, model)
    except ValueError as exc:
        print(f"Config error: {exc}")
        return

    async with httpx.AsyncClient() as httpx_client:
        # 1. Discover both specialists via /.well-known/agent-card.json
        cards: dict[str, AgentCard] = {}
        for label, url in SPECIALIST_URLS.items():
            try:
                resolver = A2ACardResolver(httpx_client=httpx_client, base_url=url)
                cards[label] = await resolver.get_agent_card()
            except AgentCardResolutionError:
                print(f"Cannot reach {url}. Start the specialists first:")
                print("  uv run python -B -m lessons.routing_a2a server")
                return
        for label, card in cards.items():
            print(f"Discovered [{label}]: {card.name} - {card.description}")
        print()

        # 2. Ask the LLM to pick a specialist
        print(f"Router: {provider.name} / {provider.model}")
        print(f"Question: {question!r}")
        try:
            label = await route_question(provider, question, cards)
        except Exception as exc:  # noqa: BLE001 - show any LLM or routing failure to the learner
            print(f"Routing failed: {exc}")
            return
        print(f"Router chose: {label} ({cards[label].name})")

        # 3. Send the question to the chosen specialist and print its reply
        client = ClientFactory(
            ClientConfig(
                streaming=False,
                httpx_client=httpx_client,
                supported_protocol_bindings=[TransportProtocol.HTTP_JSON],
            )
        ).create(cards[label])
        request = SendMessageRequest(
            message=new_text_message(question, role=Role.ROLE_USER)
        )
        async for event in client.send_message(request):
            text = get_stream_response_text(event)
            if text:
                print(f"Reply:  {text}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Lesson 4: Multi-agent routing.")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser(
        "server", help="Run the Time Agent (9001) and Days Agent (9002)."
    )
    client_parser = subparsers.add_parser(
        "client", help="Ask the host, which routes to one specialist."
    )
    client_parser.add_argument(
        "question", nargs="?", default=DEFAULT_QUESTION, help="Question to route."
    )
    add_provider_args(client_parser)
    args = parser.parse_args()

    if args.mode == "server":
        asyncio.run(run_server())
    else:
        asyncio.run(run_client(args.question, args.provider, args.model))


if __name__ == "__main__":
    main()
