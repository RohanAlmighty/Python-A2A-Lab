"""
Lesson 2: Streaming (SSE, no LLM).

Run the server in one terminal and the client in another:

    uv run python -B -m lessons.streaming_a2a server
    uv run python -B -m lessons.streaming_a2a client "UTC,Asia/Kolkata,America/New_York"

The server advertises streaming=True in its Agent Card and streams
TaskStatusUpdateEvent and TaskArtifactUpdateEvent messages over
POST /message:stream (Server-Sent Events). The client prints each update live.
"""

import argparse
import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import uvicorn
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.helpers.proto_helpers import (
    get_artifact_text,
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_rest_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Role,
    SendMessageRequest,
    TaskState,
)
from a2a.utils.constants import TransportProtocol
from starlette.applications import Starlette

HOST = "127.0.0.1"
PORT = 9001
BASE_URL = f"http://{HOST}:{PORT}"
DEFAULT_TIMEZONES = "UTC,Asia/Kolkata,America/New_York"
STEP_DELAY_SECONDS = 0.6


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


def parse_timezones(raw: str) -> list[str]:
    """Split a comma-separated list of IANA timezones, defaulting to DEFAULT_TIMEZONES."""
    zones = [z.strip() for z in raw.split(",") if z.strip()]
    return zones or DEFAULT_TIMEZONES.split(",")


def format_time(timezone_name: str) -> str:
    """Return a formatted current time string for one IANA timezone."""
    try:
        tz = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError:
        return f"{timezone_name}: unknown timezone"
    now = datetime.now(tz)
    return f"{timezone_name}: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"


class WorldClockAgentExecutor(AgentExecutor):
    """Streams current times across multiple timezones using TaskUpdater."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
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
        raise NotImplementedError("Cancel is not supported in this demo.")


def build_agent_card() -> AgentCard:
    """Describe this agent's identity, streaming capability, and skills."""
    return AgentCard(
        name="World Clock Agent",
        description="Streams the current date and time across multiple IANA timezones.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=BASE_URL,
                protocol_binding=TransportProtocol.HTTP_JSON,
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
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


def create_app() -> Starlette:
    agent_card = build_agent_card()
    request_handler = DefaultRequestHandler(
        agent_executor=WorldClockAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )
    routes = [
        *create_agent_card_routes(agent_card),
        *create_rest_routes(request_handler),
    ]
    return Starlette(routes=routes)


def run_server() -> None:
    print(f"Starting World Clock Agent on {BASE_URL}")
    print(f"Agent Card: {BASE_URL}/.well-known/agent-card.json")
    uvicorn.run(create_app(), host=HOST, port=PORT)


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


async def run_client(prompt: str) -> None:
    async with httpx.AsyncClient() as httpx_client:
        # 1. Discover the agent via /.well-known/agent-card.json
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=BASE_URL)
        agent_card = await resolver.get_agent_card()

        print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
        print(f"Streaming supported: {agent_card.capabilities.streaming}")
        print()

        # 2. Build a streaming REST client from the discovered Agent Card
        client = ClientFactory(
            ClientConfig(
                streaming=True,
                httpx_client=httpx_client,
                supported_protocol_bindings=[TransportProtocol.HTTP_JSON],
            )
        ).create(agent_card)

        # 3. Send one message over POST /message:stream and print SSE events live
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
