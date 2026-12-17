<div align="center">

# Python-A2A-Lab

[![A2A](https://img.shields.io/badge/A2A%20PROTOCOL-2874d7?style=for-the-badge)](https://a2a-protocol.org/) [![Python](https://img.shields.io/badge/Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue)](https://www.python.org/)

A hands-on repository for learning the Agent-to-Agent (A2A) protocol from scratch with `a2a-sdk`.

</div>

Each A2A topic is one file in `lessons/`. It runs in one of two modes, `server` or `client`, and each lesson is run in two terminals. Shared LLM setup lives in `config.py` and `providers.json` using the vendor SDKs directly (`google-genai` for Gemini, `openai` for Ollama and Groq), with no LangChain or LangGraph.

## Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)
- One of the configured providers (only needed for Lessons 4 and 5, routing and orchestration):
  - **Ollama** running locally at `http://localhost:11434/v1`, with `qwen3:4b` (`qwen4b`, default), `qwen3:8b` (`qwen8b`), and `phi4-mini` (`phi4mini`)
  - **Groq** with a `GROQ_API_KEY` environment variable (`openai/gpt-oss-20b` default)
  - **Gemini** with a `GEMINI_API_KEY` environment variable (`gemini-3.5-flash-lite` default)

## Getting Started

Install dependencies:

```bash
uv sync
```

Each lesson runs a server in Terminal 1 and a client in Terminal 2. Stop the server from one lesson before starting another, because lessons share ports (9001 and 9002).

Run any lesson by name with `--lesson`:

```bash
# Terminal 1 (server)
uv run python -B main.py --lesson hello_a2a server

# Terminal 2 (client)
uv run python -B main.py --lesson hello_a2a client "Asia/Kolkata"
```

Without `--lesson`, `main.py` runs the latest lesson (`orchestration_a2a`):

```bash
uv run python -B main.py server
uv run python -B main.py client --provider gemini "How many days until 2026-12-25?"
```

Each lesson's run commands are listed in [Learning Progress](#learning-progress).

## Configuration

Put your settings in a `.env` file at the project root. `config.py` loads it automatically with `python-dotenv`, so it works from any terminal. Values already set in the shell take priority over `.env`.

```bash
cp .env.example .env
```

- `LLM_PROVIDER`: Default provider (`ollama`, `groq`, or `gemini`). Defaults to `ollama`.
- `GROQ_API_KEY`: Required only when using `--provider groq` or `LLM_PROVIDER=groq`.
- `GEMINI_API_KEY`: Required only when using `--provider gemini` or `LLM_PROVIDER=gemini`.

### CLI Options

| Flag | Description |
| --- | --- |
| `--lesson` | Lesson to run via `main.py` (defaults to the latest lesson, `orchestration_a2a`). |
| `mode` | Subcommand for every lesson: `server` or `client` (`cancel` or `resubscribe` in Lesson 6). |
| `prompt` / `question` | Optional positional text for `client` mode (each lesson has a default). |
| `--provider` | Provider key from `providers.json` (`ollama`, `groq`, or `gemini`). Lessons 4 and 5 only. |
| `--model` | Model alias from `providers.json` (e.g. `qwen4b`, `qwen8b`, `flash`) or full model name. Lessons 4 and 5 only. |
| `--temperature` | Sampling temperature (`0` is most deterministic). Ignored for Gemini (a notice is printed to `stderr`). Lessons 4 and 5 only. |
| `--max-tokens` | Maximum number of tokens in the reply (default `2048`). Lessons 4 and 5 only. |

## Project Structure

- `main.py`: Entry point that runs the latest lesson by default, or any lesson via `--lesson <name>`.
- `lessons/`: One file per A2A topic. Each file has a `server` mode and a `client` mode. Read and edit these while learning.
  - `hello_a2a.py`: Minimal A2A server with a `get_current_time` skill, Agent Card discovery at `/.well-known/agent-card.json`, and a single REST message exchange (`POST /message:send`, no LLM). It also defines the shared time helpers (`get_current_time`, `current_time_in_zone`), which later lessons import from here.
  - `streaming_a2a.py`: World Clock server with `streaming=True` that streams `TaskStatusUpdateEvent` and `TaskArtifactUpdateEvent` updates live over `POST /message:stream` (SSE, no LLM).
  - `multiturn_a2a.py`: Date Diff server that asks for a missing start or end date with `TASK_STATE_INPUT_REQUIRED`, and a client that replies on the same `taskId` until the task completes (no LLM). It also defines the shared `days_between` helper, which later lessons import from here.
  - `routing_a2a.py`: Time Agent (port 9001) and Date Diff Agent (port 9002) in one `server` process, plus an LLM host in `client` mode that picks one specialist from their discovered Agent Cards.
  - `orchestration_a2a.py`: Time Agent (port 9001) and Date Diff Agent (port 9002, no clock) in one `server` process, plus an LLM orchestrator host that chains specialist calls across steps.
  - `cancel_resubscribe_a2a.py`: Progress Job server (port 9001) that streams a 10-step job. `cancel` mode cancels it mid-run with `POST /tasks/{id}:cancel`; `resubscribe` mode drops the stream and reattaches with `/tasks/{id}:subscribe` (no LLM).
- `config.py`: Shared A2A server/client helpers (`build_agent_card`, `create_a2a_app`, `serve_agent`, `serve_agents`, `FunctionAgentExecutor`, `discover_agent`, `create_rest_client`, `send_text_message`), CLI flags (`add_provider_args`), provider loader (`load_provider`), and direct SDK text generation (`generate_text`) using `google-genai` for Gemini and `openai` for Ollama and Groq.
- `providers.json`: Provider endpoints, default models, and model aliases.
- `.env.example`: Template for the local `.env` file.

## Learning Progress

Each lesson builds on the one before it. Items are checked off after they are tested live.

- [x] **Hello A2A (no LLM)**: [`lessons/hello_a2a.py`](lessons/hello_a2a.py). Serve an `AgentCard` with a `get_current_time` skill, discover it via `/.well-known/agent-card.json`, and send one REST message (`POST /message:send`). Run: `--lesson hello_a2a` with `server`, then `client "Asia/Kolkata"`.
- [x] **Streaming (SSE)**: [`lessons/streaming_a2a.py`](lessons/streaming_a2a.py). Stream `TaskStatusUpdateEvent` and `TaskArtifactUpdateEvent` updates live from server to client over `POST /message:stream`. Run: `--lesson streaming_a2a` with `server`, then `client "UTC,Asia/Kolkata,America/New_York"`.
- [x] **Multi-turn and `input-required`**: [`lessons/multiturn_a2a.py`](lessons/multiturn_a2a.py). Server asks for a missing start or end date and pauses; client replies on the same task to finish it. Run: `--lesson multiturn_a2a` with `server`, then `client` (answers the agent's questions) or `client "from 2026-12-17 to 2026-12-25"` (one-shot).
- [x] **Multi-agent routing**: [`lessons/routing_a2a.py`](lessons/routing_a2a.py). Host discovers a Time Agent (port 9001) and a Date Diff Agent (port 9002) and uses an LLM to pick which specialist answers each question. Run: `--lesson routing_a2a` with `server` (ports 9001 and 9002), then `client --provider gemini "from 2026-12-17 to 2026-12-25"`.
- [x] **Multi-agent orchestration (chaining)**: [`lessons/orchestration_a2a.py`](lessons/orchestration_a2a.py). Host discovers a `Time Agent` (port 9001) and a `Date Diff Agent` (port 9002, no clock) and chains them: it calls `Time Agent` for today's date, then passes both dates to `Date Diff Agent`. Run: `server` and `client --provider gemini "How many days until 2026-12-25?"` (default lesson, no `--lesson` needed).
- [ ] **Cancel and resubscribe**: [`lessons/cancel_resubscribe_a2a.py`](lessons/cancel_resubscribe_a2a.py). Cancel a running task with `POST /tasks/{id}:cancel`, and reattach to a running task's stream with `/tasks/{id}:subscribe`. Run: `--lesson cancel_resubscribe_a2a` with `server`, then `cancel` or `resubscribe` (no LLM).

## Lesson Notes

### Hello A2A

- An A2A server publishes its capabilities and skills at `/.well-known/agent-card.json` as an `AgentCard`.
- `A2ACardResolver` fetches that card; `ClientFactory(...).create(agent_card)` builds a client for the server's declared `AgentInterface` (`HTTP+JSON`, the REST binding). The client must also list that binding in `ClientConfig(supported_protocol_bindings=...)`, or it finds no compatible transport.
- `AgentExecutor.execute(context, event_queue)` handles incoming messages and writes replies to `event_queue` (here using `new_text_message`).
- `DefaultRequestHandler` wires the executor and `InMemoryTaskStore` to Starlette routes created by `create_agent_card_routes` and `create_rest_routes`. REST calls need the `A2A-Version: 1.0` header; without it the server rejects the request as version 0.3.

### Streaming (SSE)

- Setting `AgentCapabilities(streaming=True)` on the `AgentCard` and `ClientConfig(streaming=True, ...)` on the client switches `client.send_message(request)` from `POST /message:send` to `POST /message:stream` (Server-Sent Events).
- `TaskUpdater(event_queue, context.task_id, context.context_id)` emits structured task lifecycle events: `start_work` / `update_status` (`TaskStatusUpdateEvent`), `add_artifact` (`TaskArtifactUpdateEvent` with `append` and `last_chunk`), and `complete` (`TASK_STATE_COMPLETED`). The executor must enqueue an initial `Task` (`new_task_from_user_message`) before emitting status or artifact updates.
- Each streamed `StreamResponse` carries one payload (`status_update`, `artifact_update`, `message`, or `task`), which the client inspects live as SSE chunks arrive.

### Multi-turn and `input-required`

- A task is the unit of work that outlives a single request. Its `id` and `contextId` come from the first message, and the server stores it in `InMemoryTaskStore`.
- `TaskUpdater.requires_input(...)` sets `TASK_STATE_INPUT_REQUIRED` and sends the question. The executor returns, and the task stays open.
- To continue, the client sends a new message with the same `taskId` and `contextId` (`new_text_message(..., task_id=..., context_id=...)`). `RequestContext.current_task` then gives the executor the stored task, including its history.
- The task reaches `TASK_STATE_COMPLETED` only when the executor calls `complete(...)`. Until then, the client should keep replying.

### Multi-agent routing

- The host uses `A2ACardResolver` on each specialist's URL, then reads each card's `name` and `description` to describe the agents to the LLM. The routing prompt is built from discovered cards, not hard-coded text.
- The LLM only chooses a label (`time` or `date_diff`). It never answers the question itself. The host then sends the question to that specialist over REST, and the specialist's deterministic code produces the reply.
- The host treats any reply other than exactly one known label as a failure, so a bad LLM answer can't silently go to the wrong agent.
- `generate_text` from `config.py` calls the provider selected by `--provider` or `LLM_PROVIDER` (default `ollama`).

### Multi-agent orchestration (chaining)

- Unlike single-agent routing (Lesson 4), the `Date Diff Agent` has no clock (`datetime.now()` is never called) and requires two `YYYY-MM-DD` dates.
- The host runs a bounded orchestration loop (`MAX_STEPS = 4`): on each step, the LLM sees the discovered Agent Cards, the user question, and prior specialist replies, and outputs a JSON action (`call` a specialist or `final` answer).
- For *"How many days until 2026-12-25?"*, the host chains `time` → `date_diff` → `final` over A2A REST.

### Cancel and resubscribe

- `client.cancel_task(CancelTaskRequest(id=...))` sends `POST /tasks/{id}:cancel`. The executor's `cancel` method emits `TASK_STATE_CANCELED` through `TaskUpdater.cancel()`, and the SDK then stops the running `execute` coroutine.
- A client that drops its stream does not stop the job. The server keeps consuming the task in the background, so the task keeps running and its events keep being stored.
- `client.subscribe(SubscribeToTaskRequest(id=...))` sends `/tasks/{id}:subscribe` and re-attaches to a task that is still running. The first event is the current `Task`, so you see its state before the remaining updates.
- A task that has already completed or been canceled cannot be resubscribed. The server rejects the request with `UnsupportedOperationError`.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
