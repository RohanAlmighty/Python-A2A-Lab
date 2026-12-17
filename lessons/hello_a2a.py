"""
Lesson 1: Hello A2A (no LLM).

- Agent Card: the server publishes its identity and skills at ``/.well-known/agent-card.json``.
- Discovery: the client fetches the card before it sends anything.
- Message: one REST request (``POST /message:send``) and one reply.
"""

import argparse
import asyncio
import re
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from a2a.helpers.proto_helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.types.a2a_pb2 import AgentCard, AgentSkill

from config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    build_agent_card,
    discover_agent,
    send_text_message,
    serve_agent,
)

BASE_URL: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"

TIMEZONE_PATTERN: re.Pattern[str] = re.compile(r"\b([A-Za-z]+/[A-Za-z_]+)\b")
UTC_PATTERN: re.Pattern[str] = re.compile(r"\bUTC\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Shared time tool (deterministic, no LLM). Later lessons import this from here.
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


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


class TimeAgentExecutor(AgentExecutor):
    """Handles incoming A2A requests by returning the current time."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Answer the incoming message with the current time and enqueue the reply.

        :param context: Incoming A2A request context containing the user message.
        :param event_queue: Queue used to publish the reply event.
        :return: None.
        """
        reply = get_current_time(context.get_user_input())
        await event_queue.enqueue_event(new_text_message(reply))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Reject task cancellation requests for this stateless demo.

        :param context: Cancellation request context.
        :param event_queue: Event queue for the canceled task.
        :return: None.
        :raises NotImplementedError: Always raised because cancel is unsupported.
        """
        raise NotImplementedError("Cancel is not supported in this demo.")


def time_agent_card() -> AgentCard:
    """Build the Agent Card for the Time Agent.

    :return: ``AgentCard`` describing the ``get_current_time`` skill.
    """
    return build_agent_card(
        name="Time Agent",
        description="Returns the current date and time for a given IANA timezone.",
        url=BASE_URL,
        skills=[
            AgentSkill(
                id="get_current_time",
                name="Get Current Time",
                description="Returns the current time in UTC or a requested IANA timezone.",
                tags=["time", "clock"],
                examples=["What time is it?", "Asia/Kolkata", "America/New_York"],
            )
        ],
    )


def run_server() -> None:
    """Start the Time Agent server on port 9001.

    :return: None.
    """
    serve_agent(time_agent_card(), TimeAgentExecutor())


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


async def run_client(prompt: str) -> None:
    """Discover the Time Agent, send one REST message, and print its reply.

    :param prompt: IANA timezone name or ``UTC`` to send to the agent.
    :return: None.
    """
    async with httpx.AsyncClient() as httpx_client:
        agent_card = await discover_agent(httpx_client, BASE_URL)

        print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
        print(f"Description: {agent_card.description}")
        print("Skills:")
        for skill in agent_card.skills:
            print(f"  - {skill.id}: {skill.name} - {skill.description}")
        print()

        print(f"Sending: {prompt!r}")
        reply = await send_text_message(httpx_client, agent_card, prompt)
        if reply:
            print(f"Reply:   {reply}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run either the server or the client.

    :return: None.
    """
    parser = argparse.ArgumentParser(description="Lesson 1: Hello A2A.")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("server", help="Run the Time Agent on port 9001.")
    client_parser = subparsers.add_parser(
        "client", help="Send one message to the Time Agent."
    )
    client_parser.add_argument(
        "prompt", nargs="?", default="Asia/Kolkata", help="IANA timezone or 'UTC'."
    )
    args = parser.parse_args()

    if args.mode == "server":
        run_server()
    else:
        asyncio.run(run_client(args.prompt))


if __name__ == "__main__":
    main()
