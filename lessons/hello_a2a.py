"""
Lesson 1: Hello A2A (no LLM).

Run the server in one terminal and the client in another:

    uv run python -B -m lessons.hello_a2a server
    uv run python -B -m lessons.hello_a2a client "Asia/Kolkata"

The server publishes an Agent Card at /.well-known/agent-card.json and answers
REST requests, including POST /message:send. The client discovers the card,
lists its skills, and sends one message.
"""

import argparse
import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import uvicorn
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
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

HOST = "127.0.0.1"
PORT = 9001
BASE_URL = f"http://{HOST}:{PORT}"


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


def get_current_time(timezone_name: str = "UTC") -> str:
    """Return the current time in the given IANA timezone."""
    tz_name = timezone_name.strip() or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return f"Unknown timezone '{tz_name}'. Try an IANA name like 'UTC', 'Asia/Kolkata', or 'America/New_York'."
    now = datetime.now(tz)
    return f"Current time in {tz_name}: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"


class TimeAgentExecutor(AgentExecutor):
    """Handles incoming A2A requests by returning the current time."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        user_input = context.get_user_input().strip()
        # Accept either a bare IANA timezone (e.g. "Asia/Kolkata") or "UTC".
        tz_name = (
            user_input if "/" in user_input or user_input.upper() == "UTC" else "UTC"
        )
        reply = get_current_time(tz_name)
        await event_queue.enqueue_event(new_text_message(reply))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Cancel is not supported in this demo.")


def build_agent_card() -> AgentCard:
    """Describe this agent's identity, transport, and skills."""
    return AgentCard(
        name="Time Agent",
        description="Returns the current date and time for a given IANA timezone.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=BASE_URL,
                protocol_binding=TransportProtocol.HTTP_JSON,
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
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


def create_app() -> Starlette:
    agent_card = build_agent_card()
    request_handler = DefaultRequestHandler(
        agent_executor=TimeAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )
    routes = [
        *create_agent_card_routes(agent_card),
        *create_rest_routes(request_handler),
    ]
    return Starlette(routes=routes)


def run_server() -> None:
    print(f"Starting Time Agent on {BASE_URL}")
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
        print(f"Description: {agent_card.description}")
        print("Skills:")
        for skill in agent_card.skills:
            print(f"  - {skill.id}: {skill.name} - {skill.description}")
        print()

        # 2. Build an A2A client from the discovered Agent Card
        client = ClientFactory(
            ClientConfig(
                streaming=False,
                httpx_client=httpx_client,
                supported_protocol_bindings=[TransportProtocol.HTTP_JSON],
            )
        ).create(agent_card)

        # 3. Send one message and print the agent's reply
        request = SendMessageRequest(
            message=new_text_message(prompt, role=Role.ROLE_USER)
        )
        print(f"Sending: {prompt!r}")
        async for event in client.send_message(request):
            text = get_stream_response_text(event)
            if text:
                print(f"Reply:   {text}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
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
