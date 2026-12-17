"""
Lesson 3: Multi-turn and input-required (no LLM).

- Pausing: the agent sets ``TASK_STATE_INPUT_REQUIRED`` and asks for a missing date.
- Continuing: the client replies with the same ``taskId`` and ``contextId``.
- Completing: once it has two dates, the agent returns the day count and completes the task.
"""

import argparse
import asyncio
import re
from collections.abc import Sequence
from datetime import date

import httpx
from a2a.helpers.proto_helpers import (
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCard,
    AgentSkill,
    Role,
    SendMessageRequest,
    Task,
    TaskState,
)

from config import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    build_agent_card,
    create_rest_client,
    discover_agent,
    serve_agent,
)

BASE_URL: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
DEFAULT_PROMPT: str = "How many days are between two dates?"
DATE_PATTERN: re.Pattern[str] = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


# ---------------------------------------------------------------------------
# Shared date-diff tool (deterministic, no LLM). Later lessons import this from here.
# ---------------------------------------------------------------------------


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
# Server side
# ---------------------------------------------------------------------------


class DateDiffAgentExecutor(AgentExecutor):
    """Asks for a start date and an end date across turns, then counts the days."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Collect dates from the whole task, then pause for input or complete.

        :param context: Incoming A2A request context (with ``current_task`` on follow-ups).
        :param event_queue: Queue receiving task status and artifact updates.
        :return: None.
        """
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)

        # Dates can arrive in separate turns, so search the whole conversation.
        user_texts = [
            get_message_text(m) for m in task.history if m.role == Role.ROLE_USER
        ]
        user_texts.append(context.get_user_input())
        conversation = " ".join(user_texts)

        found = DATE_PATTERN.findall(conversation)
        if len(found) >= 2:
            await updater.add_artifact(
                parts=[new_text_part(days_between(conversation))],
                artifact_id="day-count",
                name="Day Count",
            )
            await updater.complete(updater.new_agent_message([new_text_part("Done.")]))
        elif len(found) == 1:
            await updater.requires_input(
                updater.new_agent_message(
                    [new_text_part("What is the other date (YYYY-MM-DD)?")]
                )
            )
        else:
            await updater.requires_input(
                updater.new_agent_message(
                    [new_text_part("What is the start date (YYYY-MM-DD)?")]
                )
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Reject task cancellation requests for this demo.

        :param context: Cancellation request context.
        :param event_queue: Event queue for the canceled task.
        :return: None.
        :raises NotImplementedError: Always raised because cancel is unsupported.
        """
        raise NotImplementedError("Cancel is not supported in this demo.")


def date_diff_card() -> AgentCard:
    """Build the Agent Card for the Date Diff Agent.

    :return: ``AgentCard`` describing the ``days_between`` skill.
    """
    return build_agent_card(
        name="Date Diff Agent",
        description=(
            "Computes the number of days between two YYYY-MM-DD dates. "
            "Has no clock and asks for both dates when they are missing."
        ),
        url=BASE_URL,
        skills=[
            AgentSkill(
                id="days_between",
                name="Days Between Dates",
                description="Given two YYYY-MM-DD dates, returns the number of days between them.",
                tags=["dates", "multi-turn"],
                examples=[
                    "from 2026-12-17 to 2026-12-25",
                    "How many days are between two dates?",
                ],
            )
        ],
    )


def run_server() -> None:
    """Start the Date Diff Agent server on port 9001.

    :return: None.
    """
    serve_agent(date_diff_card(), DateDiffAgentExecutor())


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


def print_task(task: Task) -> None:
    """Print the task state, the agent's status message, and any artifact parts.

    :param task: ``Task`` object returned by the server.
    :return: None.
    """
    state = TaskState.Name(task.status.state)
    status_text = get_message_text(task.status.message)
    if status_text:
        print(f"Agent [{state}]: {status_text}")
    else:
        print(f"Agent [{state}]")
    for artifact in task.artifacts:
        print(f"  {artifact.name}:")
        for part in artifact.parts:
            print(f"    - {part.text}")


async def run_client(prompt: str) -> None:
    """Send an opening message and reply on the same task until completion.

    :param prompt: Initial user message (falls back to ``DEFAULT_PROMPT`` if blank).
    :return: None.
    """
    async with httpx.AsyncClient() as httpx_client:
        agent_card = await discover_agent(httpx_client, BASE_URL)
        print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
        print()

        client = create_rest_client(httpx_client, agent_card, streaming=False)

        task_id = ""
        context_id = ""
        user_text = prompt.strip() or DEFAULT_PROMPT
        print(f"You:    {user_text}")
        while True:
            message = new_text_message(
                user_text,
                role=Role.ROLE_USER,
                task_id=task_id or None,
                context_id=context_id or None,
            )
            task: Task | None = None
            async for event in client.send_message(SendMessageRequest(message=message)):
                if event.HasField("task"):
                    task = event.task
                elif event.HasField("message"):
                    print(f"Agent:  {get_message_text(event.message)}")

            if task is None:
                print("No task returned by the agent.")
                return

            task_id = task.id
            context_id = task.context_id
            print_task(task)

            if task.status.state != TaskState.TASK_STATE_INPUT_REQUIRED:
                return

            try:
                user_text = (await asyncio.to_thread(input, "You:    ")).strip()
                while not user_text:
                    user_text = (await asyncio.to_thread(input, "You:    ")).strip()
            except EOFError:
                print("\nInput closed. Task left in INPUT_REQUIRED.")
                return


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run either the server or the interactive client.

    :param argv: Optional argument list for programmatic invocation.
    :return: None.
    """
    parser = argparse.ArgumentParser(
        description="Lesson 3: Multi-turn and input-required."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("server", help="Run the Date Diff Agent on port 9001.")
    client_parser = subparsers.add_parser(
        "client", help="Count days with the Date Diff Agent, answering its questions."
    )
    client_parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help="Opening message. Missing dates are asked for in the terminal.",
    )
    args = parser.parse_args(argv)

    if args.mode == "server":
        run_server()
    else:
        asyncio.run(run_client(args.prompt))


if __name__ == "__main__":
    main()
