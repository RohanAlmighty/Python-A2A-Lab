"""
Lesson 6: Cancel and resubscribe (SSE, no LLM).

- Cancel: ``client.cancel_task(...)`` calls ``POST /tasks/{id}:cancel``. The executor's ``cancel`` emits
  ``TASK_STATE_CANCELED`` through ``TaskUpdater.cancel``, and the SDK stops the running job.
- Resubscribe: ``client.subscribe(...)`` calls ``/tasks/{id}:subscribe`` to re-attach to a running task.
- A client that disconnects does not stop the job. The server keeps running it until it completes or is canceled.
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
    CancelTaskRequest,
    Role,
    SendMessageRequest,
    StreamResponse,
    SubscribeToTaskRequest,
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
JOB_STEPS: int = 10
STEP_DELAY_SECONDS: float = 0.6
CANCEL_AFTER_EVENTS: int = 4
DISCONNECT_AFTER_EVENTS: int = 4


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------


class ProgressJobAgentExecutor(AgentExecutor):
    """Runs a multi-step job that streams progress and supports cancel."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Run the job, streaming one status update and one artifact chunk per step.

        :param context: Incoming A2A request context.
        :param event_queue: Queue receiving task, status, and artifact events.
        :return: None.
        """
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work(
            updater.new_agent_message(
                [new_text_part(f"Starting a {JOB_STEPS}-step job...")]
            )
        )

        for step in range(1, JOB_STEPS + 1):
            await asyncio.sleep(STEP_DELAY_SECONDS)
            await updater.update_status(
                TaskState.TASK_STATE_WORKING,
                updater.new_agent_message(
                    [new_text_part(f"Step {step}/{JOB_STEPS} done")]
                ),
            )
            await updater.add_artifact(
                parts=[new_text_part(f"step {step} ok")],
                artifact_id="job-log",
                name="Job Log",
                append=step > 1,
                last_chunk=step == JOB_STEPS,
            )

        await updater.complete(
            updater.new_agent_message([new_text_part("Job finished.")])
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Mark the running job as canceled.

        The SDK cancels the running ``execute`` coroutine after this method returns.

        :param context: Cancellation request context with the task ID.
        :param event_queue: Event queue for the task being canceled.
        :return: None.
        """
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel(
            updater.new_agent_message([new_text_part("Job canceled by client.")])
        )


def progress_job_card() -> AgentCard:
    """Build the Agent Card for the Progress Job Agent.

    :return: ``AgentCard`` with ``streaming=True`` and ``run_job`` skill.
    """
    return build_agent_card(
        name="Progress Job Agent",
        description="Runs a 10-step job that streams progress and supports cancel and resubscribe.",
        url=BASE_URL,
        streaming=True,
        skills=[
            AgentSkill(
                id="run_job",
                name="Run Job",
                description="Runs a 10-step job, streaming progress until it finishes or is canceled.",
                tags=["streaming", "cancel", "resubscribe"],
                examples=["start job"],
            )
        ],
    )


def run_server() -> None:
    """Start the Progress Job Agent server on port 9001.

    :return: None.
    """
    serve_agent(progress_job_card(), ProgressJobAgentExecutor())


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


def task_id_of(event: StreamResponse) -> str:
    """Return the task ID carried by a stream event.

    :param event: Streamed ``StreamResponse`` event.
    :return: Task ID, or an empty string if the event has none.
    """
    if event.HasField("task"):
        return event.task.id
    if event.HasField("status_update"):
        return event.status_update.task_id
    if event.HasField("artifact_update"):
        return event.artifact_update.task_id
    return ""


def print_event(event: StreamResponse) -> None:
    """Print one streamed event on a single line.

    :param event: Streamed ``StreamResponse`` event.
    :return: None.
    """
    if event.HasField("task"):
        state = TaskState.Name(event.task.status.state)
        print(f"[task: {state}] id={event.task.id}", flush=True)
    elif event.HasField("status_update"):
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


async def run_cancel(httpx_client: httpx.AsyncClient) -> None:
    """Start a job, cancel it after a few events, and print the final state.

    :param httpx_client: Shared async HTTP client.
    :return: None.
    """
    agent_card = await discover_agent(httpx_client, BASE_URL)
    print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
    print()

    client = create_rest_client(httpx_client, agent_card, streaming=True)
    request = SendMessageRequest(
        message=new_text_message("start job", role=Role.ROLE_USER)
    )
    task_id = ""
    received = 0
    print("Sending: 'start job'")
    async for event in client.send_message(request):
        task_id = task_id or task_id_of(event)
        print_event(event)
        received += 1
        if received == CANCEL_AFTER_EVENTS and task_id:
            print(f"-- sending cancel for {task_id} --")
            canceled = await client.cancel_task(CancelTaskRequest(id=task_id))
            print(f"-- cancel returned: {TaskState.Name(canceled.status.state)} --")


async def run_resubscribe(httpx_client: httpx.AsyncClient) -> None:
    """Start a job, drop the stream early, then resubscribe to the same task.

    :param httpx_client: Shared async HTTP client.
    :return: None.
    """
    agent_card = await discover_agent(httpx_client, BASE_URL)
    print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
    print()

    client = create_rest_client(httpx_client, agent_card, streaming=True)
    request = SendMessageRequest(
        message=new_text_message("start job", role=Role.ROLE_USER)
    )
    task_id = ""
    received = 0
    print("Sending: 'start job'")
    async for event in client.send_message(request):
        task_id = task_id or task_id_of(event)
        print_event(event)
        received += 1
        if received == DISCONNECT_AFTER_EVENTS:
            break
    print(f"-- stream closed after {received} events; the job keeps running --")
    print(f"-- resubscribing to {task_id} --")

    async for event in client.subscribe(SubscribeToTaskRequest(id=task_id)):
        print_event(event)


async def run_client(mode: str) -> None:
    """Run the cancel or resubscribe demo against the Progress Job Agent.

    :param mode: ``cancel`` or ``resubscribe``.
    :return: None.
    """
    async with httpx.AsyncClient() as httpx_client:
        if mode == "cancel":
            await run_cancel(httpx_client)
        else:
            await run_resubscribe(httpx_client)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run the server or one of the client demos.

    :return: None.
    """
    parser = argparse.ArgumentParser(description="Lesson 6: Cancel and resubscribe.")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("server", help="Run the Progress Job Agent on port 9001.")
    subparsers.add_parser("cancel", help="Start a job and cancel it mid-run.")
    subparsers.add_parser(
        "resubscribe", help="Start a job, drop the stream, and reattach to it."
    )
    args = parser.parse_args()

    if args.mode == "server":
        run_server()
    else:
        asyncio.run(run_client(args.mode))


if __name__ == "__main__":
    main()
