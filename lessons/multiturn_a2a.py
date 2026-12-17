"""
Lesson 3: Multi-turn and input-required (no LLM).

Run the server in one terminal and the client in another:

    uv run python -B -m lessons.multiturn_a2a server
    uv run python -B -m lessons.multiturn_a2a client

    # One-shot: pass all details up front, so the agent never pauses
    uv run python -B -m lessons.multiturn_a2a client "Pack for 5 days in the mountains"

The Trip Packer agent asks for missing details. When it needs more input, it
sets the task to TASK_STATE_INPUT_REQUIRED. The client then sends the answer
with the same taskId and contextId, so the server continues the same task.
"""

import argparse
import asyncio
import re
from collections.abc import Sequence

import httpx
import uvicorn
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.helpers.proto_helpers import (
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
    Task,
    TaskState,
)
from a2a.utils.constants import TransportProtocol
from starlette.applications import Starlette

HOST = "127.0.0.1"
PORT = 9001
BASE_URL = f"http://{HOST}:{PORT}"
DEFAULT_PROMPT = "Help me pack for a trip"

BASE_ITEMS = ["Passport or ID", "Phone charger", "Toiletries", "Medications"]
DESTINATION_ITEMS = {
    "beach": ["Swimsuit", "Sunscreen", "Sandals"],
    "mountain": ["Hiking boots", "Warm layers", "Rain jacket"],
    "city": ["Comfortable walking shoes", "Compact umbrella", "Smart outfit"],
    "snow": ["Thermal layers", "Gloves", "Waterproof boots"],
}


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


def find_destination(text: str) -> str | None:
    """Return the first known destination keyword found in the text."""
    lowered = text.lower()
    for keyword in DESTINATION_ITEMS:
        if keyword in lowered:
            return keyword
    return None


def find_days(text: str) -> int | None:
    """Return the first number of days found in the text."""
    match = re.search(r"\b(\d{1,3})\b", text)
    return int(match.group(1)) if match else None


def build_packing_list(destination: str, days: int) -> list[str]:
    """Build a deterministic packing list from the destination and trip length."""
    items = [f"{days} sets of underwear and socks", *BASE_ITEMS]
    items += DESTINATION_ITEMS[destination]
    if days > 7:
        items.append("Laundry detergent or laundry bag")
    return items


class TripPackerAgentExecutor(AgentExecutor):
    """Asks for missing details across turns, then returns a packing list."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)

        # Collect every user message on this task, including the current one.
        # The answers may arrive in separate turns, so search the whole conversation.
        user_texts = [
            get_message_text(m) for m in task.history if m.role == Role.ROLE_USER
        ]
        user_texts.append(context.get_user_input())
        conversation = " ".join(user_texts)

        destination = find_destination(conversation)
        if destination is None:
            await updater.requires_input(
                updater.new_agent_message(
                    [
                        new_text_part(
                            "Where are you going? (beach, mountain, city, or snow)"
                        )
                    ]
                )
            )
            return

        days = find_days(conversation)
        if days is None:
            await updater.requires_input(
                updater.new_agent_message(
                    [new_text_part("How many days will you be away?")]
                )
            )
            return

        items = build_packing_list(destination, days)
        await updater.add_artifact(
            parts=[new_text_part(item) for item in items],
            artifact_id="packing-list",
            name="Packing List",
        )
        await updater.complete(
            updater.new_agent_message(
                [
                    new_text_part(
                        f"Packing list ready for {days} day(s) in {destination} weather."
                    )
                ]
            )
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Cancel is not supported in this demo.")


def build_agent_card() -> AgentCard:
    """Describe this agent's identity, transport, and skills."""
    return AgentCard(
        name="Trip Packer Agent",
        description="Asks for trip details when missing, then returns a packing list.",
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
                id="pack_for_trip",
                name="Pack for Trip",
                description="Asks for destination and trip length, then returns a packing list.",
                tags=["travel", "packing", "multi-turn"],
                examples=[
                    "Help me pack for a trip",
                    "Pack for 5 days in the mountains",
                ],
            )
        ],
    )


def create_app() -> Starlette:
    agent_card = build_agent_card()
    request_handler = DefaultRequestHandler(
        agent_executor=TripPackerAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )
    routes = [
        *create_agent_card_routes(agent_card),
        *create_rest_routes(request_handler),
    ]
    return Starlette(routes=routes)


def run_server() -> None:
    print(f"Starting Trip Packer Agent on {BASE_URL}")
    print(f"Agent Card: {BASE_URL}/.well-known/agent-card.json")
    uvicorn.run(create_app(), host=HOST, port=PORT)


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


def print_task(task: Task) -> None:
    """Print the task state, the agent's message, and any artifact parts."""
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
    async with httpx.AsyncClient() as httpx_client:
        # 1. Discover the agent via /.well-known/agent-card.json
        resolver = A2ACardResolver(httpx_client=httpx_client, base_url=BASE_URL)
        agent_card = await resolver.get_agent_card()
        print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
        print()

        # 2. Build a non-streaming REST client
        client = ClientFactory(
            ClientConfig(
                streaming=False,
                httpx_client=httpx_client,
                supported_protocol_bindings=[TransportProtocol.HTTP_JSON],
            )
        ).create(agent_card)

        # 3. Send the first message, then keep replying on the same task
        #    until the task reaches a state other than INPUT_REQUIRED.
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
            task = None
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
    parser = argparse.ArgumentParser(
        description="Lesson 3: Multi-turn and input-required."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("server", help="Run the Trip Packer Agent on port 9001.")
    client_parser = subparsers.add_parser(
        "client", help="Ask the Trip Packer Agent for a packing list."
    )
    client_parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help="Opening message. Missing details are asked for in the terminal.",
    )
    args = parser.parse_args(argv)

    if args.mode == "server":
        run_server()
    else:
        asyncio.run(run_client(args.prompt))


if __name__ == "__main__":
    main()
