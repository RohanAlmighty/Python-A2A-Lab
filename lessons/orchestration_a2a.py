"""
Lesson 5: Multi-agent orchestration / chaining (LLM host).

- Specialists: the Time Agent (9001) and the Date Diff Agent (9002, no clock).
- Host: runs a bounded loop in which the LLM chooses a ``call`` or a ``final`` action.
- Chaining: the host gets today's date from the Time Agent before it calls the Date Diff Agent. It needs a configured provider (see README).
"""

import argparse
import asyncio
import json
import re
from typing import Any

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
DEFAULT_QUESTION: str = "How many days until 2026-12-25?"
MAX_STEPS: int = 4

ORCHESTRATOR_SYSTEM_PROMPT: str = (
    "You orchestrate specialist A2A agents to answer a user question. "
    "You do NOT know today's date or current time yourself — always call the "
    "'time' agent if you need them. "
    "Reply with ONLY a single JSON object (no markdown fences, no extra text) "
    "in one of two forms:\n"
    '1) {"action": "call", "agent": "<label>", "message": "<message for that agent>"}\n'
    '2) {"action": "final", "answer": "<final answer for the user>"}'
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
        description="Returns the current date and time in UTC or a requested IANA timezone.",
        url=SPECIALIST_URLS["time"],
        skills=[
            AgentSkill(
                id="get_current_time",
                name="Get Current Time",
                description="Returns the current date and time (YYYY-MM-DD HH:MM:SS) in a timezone.",
                tags=["orchestration"],
                examples=["What is the current date and time in UTC?", "Asia/Kolkata"],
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
                description="Given two YYYY-MM-DD dates (start and end), returns the day difference.",
                tags=["orchestration"],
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
# Client side: the orchestrator host
# ---------------------------------------------------------------------------


def build_orchestrator_prompt(
    question: str,
    cards: dict[str, AgentCard],
    history: list[tuple[str, str, str]],
) -> str:
    """Build the step prompt with discovered agents, the question, and prior calls.

    :param question: Original user question.
    :param cards: Discovered specialist cards keyed by label.
    :param history: Completed ``(agent_label, message, reply)`` tuples so far.
    :return: Prompt string for the orchestrator LLM.
    """
    agent_lines = [
        f"- {label}: {card.name}. {card.description}" for label, card in cards.items()
    ]
    parts = [
        "Available agents:\n" + "\n".join(agent_lines),
        f"User question: {question}",
    ]
    if history:
        trace = [
            f"Step {i}: called [{agent}] with {msg!r} -> {reply!r}"
            for i, (agent, msg, reply) in enumerate(history, start=1)
        ]
        parts.append("Completed steps:\n" + "\n".join(trace))
    parts.append("Choose your next JSON action.")
    return "\n\n".join(parts)


def parse_action(reply: str) -> dict[str, Any]:
    """Parse a JSON action object from the LLM reply.

    :param reply: Raw text returned by the orchestrator LLM.
    :return: Parsed JSON dictionary containing an ``action`` key.
    :raises RuntimeError: If ``reply`` is not valid JSON or lacks ``action``.
    """
    cleaned = reply.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Orchestrator returned non-JSON reply: {reply!r}") from exc
    if not isinstance(data, dict) or "action" not in data:
        raise RuntimeError(f"Orchestrator JSON missing 'action': {data!r}")
    return data


async def run_client(
    question: str,
    provider_name: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> None:
    """Discover specialists and chain calls via the LLM until a final answer is ready.

    :param question: User question to answer.
    :param provider_name: Optional provider override from CLI flags.
    :param model: Optional model alias or full name override from CLI flags.
    :param temperature: Optional sampling temperature override from CLI flags.
    :param max_tokens: Optional max-tokens override from CLI flags.
    :return: None.
    """
    try:
        provider: ProviderConfig = load_provider(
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
                print("  uv run python -B main.py server")
                return

        for label, card in cards.items():
            print(f"Discovered [{label}]: {card.name} - {card.description}")
        print()
        print(f"Orchestrator: {provider.name} / {provider.model}")
        print(f"Question:     {question!r}")
        print()

        history: list[tuple[str, str, str]] = []
        for step in range(1, MAX_STEPS + 1):
            prompt = build_orchestrator_prompt(question, cards, history)
            try:
                raw_reply = await asyncio.to_thread(
                    generate_text, provider, prompt, ORCHESTRATOR_SYSTEM_PROMPT
                )
                action = parse_action(raw_reply)
            except Exception as exc:  # noqa: BLE001 - surface LLM/parse errors clearly
                print(f"Orchestration failed at step {step}: {exc}")
                return

            kind = action.get("action")
            if kind == "final":
                print(f"Final answer: {str(action.get('answer', '')).strip()}")
                return

            if kind != "call":
                print(f"Orchestration failed: unknown action {kind!r}")
                return

            agent_label = str(action.get("agent", "")).strip()
            msg_text = str(action.get("message", "")).strip()
            if agent_label not in cards:
                print(
                    f"Orchestration failed: unknown agent {agent_label!r} "
                    f"(expected one of {list(cards)})"
                )
                return

            print(
                f"Step {step}: calling [{agent_label}] ({cards[agent_label].name}) -> {msg_text!r}"
            )
            reply = await send_text_message(httpx_client, cards[agent_label], msg_text)
            print(f"Step {step}: reply   <- {reply}")
            history.append((agent_label, msg_text, reply))

        print(
            f"Orchestration stopped: reached max steps ({MAX_STEPS}) without a final answer."
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run either the specialists or the orchestrator host.

    :return: None.
    """
    parser = argparse.ArgumentParser(
        description="Lesson 5: Multi-agent orchestration (chaining)."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser(
        "server", help="Run the Time Agent (9001) and Date Diff Agent (9002)."
    )
    client_parser = subparsers.add_parser(
        "client", help="Ask the orchestrator host, which chains specialists as needed."
    )
    client_parser.add_argument(
        "question", nargs="?", default=DEFAULT_QUESTION, help="Question to answer."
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
