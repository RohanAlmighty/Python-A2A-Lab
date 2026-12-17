<div align="center">

# Python-A2A-Lab

[![A2A](https://img.shields.io/badge/A2A%20PROTOCOL-2874d7?style=for-the-badge)](https://a2a-protocol.org/) [![Python](https://img.shields.io/badge/Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue)](https://www.python.org/)

A hands-on repository for learning the Agent-to-Agent (A2A) protocol from scratch with `a2a-sdk`.

</div>

Each A2A topic is one file in `lessons/`. It runs in one of two modes, `server` or `client`, and each lesson is run in two terminals. Shared LLM setup lives in `config.py` and `providers.json` using the vendor SDKs directly (`google-genai` for Gemini, `openai` for Ollama and Groq), with no LangChain or LangGraph.

## Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)
- One of the configured providers (only needed for Lesson 4, multi-agent routing):
  - **Ollama** running locally at `http://localhost:11434/v1`, with `qwen3:4b` (`qwen4b`, default), `qwen3:8b` (`qwen8b`), and `phi4-mini` (`phi4mini`)
  - **Groq** with a `GROQ_API_KEY` environment variable (`openai/gpt-oss-20b` default)
  - **Gemini** with a `GEMINI_API_KEY` environment variable (`gemini-3.5-flash-lite` default)

## Getting Started

Install dependencies:

```bash
uv sync
```

Each lesson runs a server in Terminal 1 and a client in Terminal 2. For Lesson 1 (`hello_a2a`, no LLM required):

```bash
# Terminal 1 (server)
uv run python -B -m lessons.hello_a2a server

# Terminal 2 (client)
uv run python -B -m lessons.hello_a2a client "Asia/Kolkata"
```

## Configuration

Put your settings in a `.env` file at the project root. `config.py` loads it automatically with `python-dotenv`, so it works from any terminal. Values already set in the shell take priority over `.env`.

```bash
cp .env.example .env
```

- `LLM_PROVIDER`: Default provider (`ollama`, `groq`, or `gemini`). Defaults to `ollama`.
- `GROQ_API_KEY`: Required only when using `groq`.
- `GEMINI_API_KEY`: Required only when using `gemini`.

## Project Structure

- `lessons/`: One file per A2A topic. Each file has a `server` mode and a `client` mode. Read and edit these while learning.
  - `hello_a2a.py`: Minimal A2A server with a `get_current_time` skill, Agent Card discovery at `/.well-known/agent-card.json`, and a single REST message exchange (`POST /message:send`, no LLM).
  - `streaming_a2a.py`: World Clock server with `streaming=True` that streams `TaskStatusUpdateEvent` and `TaskArtifactUpdateEvent` updates live over `POST /message:stream` (SSE, no LLM).
  - `multiturn_a2a.py`: Trip Packer server that asks for missing details with `TASK_STATE_INPUT_REQUIRED`, and a client that replies on the same `taskId` until the task completes (no LLM).
  - `routing_a2a.py`: Time Agent (port 9001) and Days Agent (port 9002) in one `server` process, plus an LLM host in `client` mode that picks the specialist from their discovered Agent Cards. The only lesson that calls an LLM.
- `config.py`: Provider loader (`load_provider`) and direct SDK text generation (`generate_text`) using `google-genai` for Gemini and `openai` for Ollama and Groq.
- `providers.json`: Provider endpoints, default models, and model aliases.
- `.env.example`: Template for the local `.env` file.

## Learning Progress

Each lesson builds on the one before it. Items are checked off after they are tested live.

- [x] **Hello A2A (no LLM)**: [`lessons/hello_a2a.py`](lessons/hello_a2a.py). Serve an `AgentCard` with a `get_current_time` skill, discover it via `/.well-known/agent-card.json`, and send one REST message (`POST /message:send`).
- [x] **Streaming (SSE)**: [`lessons/streaming_a2a.py`](lessons/streaming_a2a.py). Stream `TaskStatusUpdateEvent` and `TaskArtifactUpdateEvent` updates live from server to client over `POST /message:stream`.
- [x] **Multi-turn and `input-required`**: Server asks a follow-up question and pauses; client replies on the same task to finish it.
- [x] **Multi-agent routing**: [`lessons/routing_a2a.py`](lessons/routing_a2a.py). Host discovers two deterministic specialists on ports 9001 and 9002 and uses an LLM to pick which specialist answers each question.
- [ ] **Multi-agent orchestration (chaining)**: Host discovers `Time Agent` (port 9001) and a stateless `Date Diff Agent` (port 9002, no clock) and chains them — calling `Time Agent` first for today's date, then passing both dates to `Date Diff Agent`.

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
- The LLM only chooses a label (`time` or `days`). It never answers the question itself. The host then sends the question to that specialist over REST, and the specialist's deterministic code produces the reply.
- The host treats any reply other than exactly one known label as a failure, so a bad LLM answer can't silently go to the wrong agent.
- `generate_text` from `config.py` is the only LLM call in the repo. It uses the provider selected by `LLM_PROVIDER` (default `ollama`).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
