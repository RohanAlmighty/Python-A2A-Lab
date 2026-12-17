"""
Lesson 2: Streaming (SSE, no LLM).

- Streaming capability: ``AgentCapabilities(streaming=True)`` on the card switches the client to ``POST /message:stream``.
- Server-Sent Events: each update arrives as a ``data:`` event while the task runs.
- Task updates: ``TaskUpdater`` emits status updates and artifact chunks, then completes the task.
"""

import argparse
import asyncio

import httpx
from a2a.helpers.proto_helpers import (
    get_artifact_text,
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
from lessons.hello_a2a import (
    current_time_in_zone,
)

BASE_URL: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
DEFAULT_TIMEZONES: str = "UTC,Asia/Kolkata,America/New_York"
STEP_DELAY_SECONDS: float = 0.6


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


def parse_timezones(raw: str) -> list[str]:
    """Split a comma-separated list of IANA timezones.

    :param raw: Raw user input string.
    :return: Non-empty list of timezone names, falling back to ``DEFAULT_TIMEZONES``.
    """
    zones = [z.strip() for z in raw.split(",") if z.strip()]
    return zones or DEFAULT_TIMEZONES.split(",")


def format_time(timezone_name: str) -> str:
    """Format the current date and time for a single IANA timezone.

    :param timezone_name: IANA timezone name (e.g. ``Asia/Kolkata``).
    :return: Formatted timestamp line, or an unknown-timezone notice.
    """
    now_text = current_time_in_zone(timezone_name)
    if now_text is None:
        return f"{timezone_name}: unknown timezone"
    return f"{timezone_name}: {now_text}"


class WorldClockAgentExecutor(AgentExecutor):
    """Streams current times across multiple timezones using ``TaskUpdater``."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Stream status and artifact updates for each requested timezone.

        :param context: Incoming A2A request context.
        :param event_queue: Queue receiving task, status, and artifact events.
        :return: None.
        """
        zones = parse_timezones(context.get_user_input())
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)

        await updater.start_work(
            updater.new_agent_message(
                [new_text_part(f"Looking up {len(zones)} timezone(s)...")]
            )
        )

        artifact_id = "world-clock-report"
        for index, zone in enumerate(zones, start=1):
            await asyncio.sleep(STEP_DELAY_SECONDS)
            await updater.update_status(
                TaskState.TASK_STATE_WORKING,
                updater.new_agent_message(
                    [new_text_part(f"[{index}/{len(zones)}] Checking {zone}...")]
                ),
            )

            line = format_time(zone)
            await updater.add_artifact(
                parts=[new_text_part(line)],
                artifact_id=artifact_id,
                name="World Clock",
                append=index > 1,
                last_chunk=index == len(zones),
            )

        await updater.complete(
            updater.new_agent_message(
                [new_text_part(f"Done. Streamed {len(zones)} timezone(s).")]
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


def world_clock_card() -> AgentCard:
    """Build the Agent Card for the streaming World Clock Agent.

    :return: ``AgentCard`` with ``streaming=True`` and ``stream_world_clock`` skill.
    """
    return build_agent_card(
        name="World Clock Agent",
        description="Streams the current date and time across multiple IANA timezones.",
        url=BASE_URL,
        streaming=True,
        skills=[
            AgentSkill(
                id="stream_world_clock",
                name="Stream World Clock",
                description="Streams current times for a comma-separated list of IANA timezones.",
                tags=["time", "clock", "streaming"],
                examples=[DEFAULT_TIMEZONES, "UTC,Europe/London,Asia/Tokyo"],
            )
        ],
    )


def run_server() -> None:
    """Start the World Clock Agent server on port 9001.

    :return: None.
    """
    serve_agent(world_clock_card(), WorldClockAgentExecutor())


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


async def run_client(prompt: str) -> None:
    """Discover the World Clock Agent and print SSE updates live as they arrive.

    :param prompt: Comma-separated list of IANA timezones.
    :return: None.
    """
    async with httpx.AsyncClient() as httpx_client:
        agent_card = await discover_agent(httpx_client, BASE_URL)

        print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
        print(f"Streaming supported: {agent_card.capabilities.streaming}")
        print()

        client = create_rest_client(httpx_client, agent_card, streaming=True)
        request = SendMessageRequest(
            message=new_text_message(prompt, role=Role.ROLE_USER)
        )
        print(f"Sending: {prompt!r}")
        async for event in client.send_message(request):
            if event.HasField("status_update"):
                state = TaskState.Name(event.status_update.status.state)
                text = get_message_text(event.status_update.status.message)
                print(f"[status: {state}] {text}", flush=True)
            elif event.HasField("artifact_update"):
                text = get_artifact_text(event.artifact_update.artifact)
                print(f"[artifact] {text}", flush=True)
            elif event.HasField("message"):
                text = get_message_text(event.message)
                if text:
                    print(f"[message] {text}", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run either the server or the streaming client.

    :return: None.
    """
    parser = argparse.ArgumentParser(description="Lesson 2: Streaming (SSE).")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("server", help="Run the World Clock Agent on port 9001.")
    client_parser = subparsers.add_parser(
        "client", help="Stream times from the World Clock Agent."
    )
    client_parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_TIMEZONES,
        help="Comma-separated IANA timezones.",
    )
    args = parser.parse_args()

    if args.mode == "server":
        run_server()
    else:
        asyncio.run(run_client(args.prompt))


if __name__ == "__main__":
    main()
