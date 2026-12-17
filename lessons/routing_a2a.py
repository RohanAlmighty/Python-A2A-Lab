"""
Lesson 4: Multi-agent routing (LLM host).

- Specialists: the Time Agent (9001) and the Date Diff Agent (9002), served from one process.
- Host: discovers both Agent Cards and asks the LLM (via ``config.py``) which specialist should answer.
- LLM use: the model returns only a label (``time`` or ``date_diff``). It needs a configured provider (see README).
"""

import argparse
import asyncio

import httpx
from a2a.client.errors import AgentCardResolutionError
from a2a.types.a2a_pb2 import AgentCard, AgentSkill

from config import (
    DEFAULT_HOST,
    FunctionAgentExecutor,
    ProviderConfig,
    add_provider_args,
    build_agent_card,
    discover_agent,
    generate_text,
    load_provider,
    send_text_message,
    serve_agents,
)
from lessons.hello_a2a import get_current_time
from lessons.multiturn_a2a import days_between

TIME_PORT: int = 9001
DATE_DIFF_PORT: int = 9002
SPECIALIST_URLS: dict[str, str] = {
    "time": f"http://{DEFAULT_HOST}:{TIME_PORT}",
    "date_diff": f"http://{DEFAULT_HOST}:{DATE_DIFF_PORT}",
}
SPECIALIST_LABELS: tuple[str, ...] = tuple(SPECIALIST_URLS)
DEFAULT_QUESTION: str = "What time is it in Asia/Kolkata?"
ROUTER_SYSTEM_PROMPT: str = (
    "You route user questions to one specialist agent. "
    "Reply with exactly one label: time or date_diff. No other text."
)


# ---------------------------------------------------------------------------
# Server side: two specialists served from one process
# ---------------------------------------------------------------------------


async def run_server() -> None:
    """Start the Time Agent (9001) and the Date Diff Agent (9002) concurrently.

    :return: None.
    """
    time_card = build_agent_card(
        name="Time Agent",
        description="Answers questions about the current time in a named timezone.",
        url=SPECIALIST_URLS["time"],
        skills=[
            AgentSkill(
                id="get_current_time",
                name="Get Current Time",
                description="Returns the current time in an IANA timezone such as Asia/Kolkata.",
                tags=["routing"],
                examples=["What time is it in Asia/Kolkata?", "Current time in UTC"],
            )
        ],
    )
    date_diff_card = build_agent_card(
        name="Date Diff Agent",
        description=(
            "Computes the number of days between two YYYY-MM-DD dates. "
            "Has no clock and cannot determine today's date."
        ),
        url=SPECIALIST_URLS["date_diff"],
        skills=[
            AgentSkill(
                id="days_between",
                name="Days Between Dates",
                description="Given two YYYY-MM-DD dates, returns the number of days between them.",
                tags=["routing"],
                examples=["from 2026-12-17 to 2026-12-25"],
            )
        ],
    )
    await serve_agents(
        [
            (time_card, FunctionAgentExecutor(get_current_time), TIME_PORT),
            (date_diff_card, FunctionAgentExecutor(days_between), DATE_DIFF_PORT),
        ]
    )


# ---------------------------------------------------------------------------
# Client side: the host
# ---------------------------------------------------------------------------


def build_router_prompt(question: str, cards: dict[str, AgentCard]) -> str:
    """Format discovered specialist cards and the user question for the router LLM.

    :param question: User question to route.
    :param cards: Mapping of specialist labels to discovered ``AgentCard`` objects.
    :return: Prompt string for the router model.
    """
    lines = [
        f"- {label}: {card.name}. {card.description}" for label, card in cards.items()
    ]
    return "Agents:\n" + "\n".join(lines) + f"\n\nQuestion: {question}"


def parse_label(reply: str) -> str | None:
    """Extract a known specialist label from an exact-match LLM reply.

    :param reply: Raw text returned by the router model.
    :return: Validated label (``time`` or ``date_diff``), or ``None`` if invalid.
    """
    cleaned = reply.strip().strip("`'\".").lower()
    return cleaned if cleaned in SPECIALIST_LABELS else None


async def route_question(
    provider: ProviderConfig, question: str, cards: dict[str, AgentCard]
) -> str:
    """Ask the LLM which specialist should answer ``question``.

    :param provider: Resolved LLM provider configuration.
    :param question: User question to route.
    :param cards: Discovered specialist cards keyed by label.
    :return: Chosen specialist label.
    :raises RuntimeError: If the model reply is not a known specialist label.
    """
    reply = await asyncio.to_thread(
        generate_text,
        provider,
        build_router_prompt(question, cards),
        ROUTER_SYSTEM_PROMPT,
    )
    label = parse_label(reply)
    if label is None:
        raise RuntimeError(
            f"Router returned {reply!r}; expected one of {', '.join(SPECIALIST_LABELS)}."
        )
    return label


async def run_client(
    question: str,
    provider_name: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> None:
    """Discover specialists, route ``question`` with the LLM, and print the reply.

    :param question: User question to answer.
    :param provider_name: Optional provider override from CLI flags.
    :param model: Optional model alias or full name override from CLI flags.
    :param temperature: Optional sampling temperature override from CLI flags.
    :param max_tokens: Optional max-tokens override from CLI flags.
    :return: None.
    """
    try:
        provider = load_provider(
            provider_name,
            model,
            temperature=temperature,
            **({"max_tokens": max_tokens} if max_tokens is not None else {}),
        )
    except ValueError as exc:
        print(f"Config error: {exc}")
        return

    async with httpx.AsyncClient() as httpx_client:
        cards: dict[str, AgentCard] = {}
        for label, url in SPECIALIST_URLS.items():
            try:
                cards[label] = await discover_agent(httpx_client, url)
            except AgentCardResolutionError:
                print(f"Cannot reach {url}. Start the specialists first:")
                print("  uv run python -B main.py --lesson routing_a2a server")
                return
        for label, card in cards.items():
            print(f"Discovered [{label}]: {card.name} - {card.description}")
        print()

        print(f"Router: {provider.name} / {provider.model}")
        print(f"Question: {question!r}")
        try:
            label = await route_question(provider, question, cards)
        except Exception as exc:  # noqa: BLE001 - show any LLM or routing failure to the learner
            print(f"Routing failed: {exc}")
            return
        print(f"Router chose: {label} ({cards[label].name})")

        reply = await send_text_message(httpx_client, cards[label], question)
        if reply:
            print(f"Reply:  {reply}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run either the specialists or the router host.

    :return: None.
    """
    parser = argparse.ArgumentParser(description="Lesson 4: Multi-agent routing.")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser(
        "server", help="Run the Time Agent (9001) and Date Diff Agent (9002)."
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
        asyncio.run(
            run_client(
                args.question,
                args.provider,
                args.model,
                args.temperature,
                args.max_tokens,
            )
        )


if __name__ == "__main__":
    main()
