# BBL Assistant — Agentic RAG HR Policy Chatbot

Built for the **Bangkok Bank (BBL) AI Engineer Programming Test** (see
`AI Engineer Programming Test.docx`). A two-agent Retrieval-Augmented
Generation system — **Data Retriever** and **Report Generator**, coordinated
by a **Supervisor** agent using LangGraph's handoff pattern — answers
employee questions about company HR policy from a local `knowledge_base.txt`.

- **Agents**: LangGraph (supervisor/handoff pattern, `Command(goto=...)` routing)
- **API**: FastAPI, streaming responses over SSE
- **UI**: Streamlit chat
- **LLM**: Azure OpenAI or OpenAI (`gpt-5-mini` / `gpt-4o-mini`), configurable
- **Memory**: SQLite-checkpointed conversations + a JSONL personalization/run log

## Project layout

```
agents/
├── orchestrator.py     # Supervisor graph: state, nodes, wiring (defines, doesn't run)
├── runner.py            # Executes the graph: run(), astream_run(), stream_events()
├── retriever.py          # Data Retriever agent — its own graph + retrieve(query)
├── reporter.py            # Report Generator agent — generate_report(query, snippets)
├── llm.py                  # LLM client factory (Azure/OpenAI switch)
├── prompts/                 # All agent prompts live here as .md files
│   ├── data_retriever.md     # frontmatter (routable-agent identity) + system/grade/rewrite sections
│   ├── report_generator.md   # frontmatter + system prompt
│   └── _supervisor.md        # template (not a routable agent) — {current_datetime}/{team_section}
└── memory/                  # gitignored: checkpoints.sqlite, <session_id>.jsonl, runs.jsonl
api/
├── main.py               # FastAPI app, middleware, error handlers, /, /health
├── routes/chat.py         # POST /api/v1/chat/completion
└── schemas/chat.py         # Request/response/SSE-event models
streamlit_app.py         # Chat UI — calls agents.runner directly (no HTTP hop)
knowledge_base.txt       # The sample HR handbook the agents search
```

## Architecture overview

```mermaid
graph LR
    U[User] --> S[Supervisor]
    S -- "policy question" --> DR[Data Retriever]
    DR --> S
    S -- "snippets ready" --> RG[Report Generator]
    RG --> U
    S -. "greeting / identity question" .-> U
```

The Supervisor never answers policy questions itself — it only decides who
acts next. Non-policy questions ("who are you?", greetings) are answered by
the Supervisor directly, skipping the RAG pipeline entirely (see
[Direct replies vs. the RAG pipeline](#direct-replies-vs-the-rag-pipeline)).

---

## 1. Orchestrator (Supervisor)

`agents/orchestrator.py` defines the top-level graph; `agents/runner.py` runs it.

![Orchestrator graph](assets/graph-overview.png)

| Node | What it does |
|---|---|
| `load_memory` | Reads this session's saved personalization notes (`agents/memory/<session_id>.jsonl`) and, if any exist, prepends them as a `SystemMessage`. Appends the new query as a `HumanMessage`. |
| `supervisor` | The routing brain. Checks `MAX_STEPS` first (default **6** — a hard cap on decision-loop iterations, guarding against a model that keeps handing off instead of finishing). Runs the *before_model* hook (context trimming, below). Calls the LLM — bound with the `handoff_to_agent` tool — via `.astream()` so real tokens stream out live. If the response has no tool call, it's either a **direct reply** (see below) or a fallback. |
| `tools` | A `ToolNode` executing `handoff_to_agent`. The tool itself returns `Command(goto="call_<agent_name>")` — LangGraph's dynamic routing sends control straight to the chosen agent. (No static edge is declared from `tools` — see [Command-routing caveat](#command-routing-caveat).) |
| `call_data_retriever` | The Data Retriever's **entire compiled graph**, embedded directly as this one node (not wrapped in a function) — see [§2](#2-data-retriever-agent). Its state (`query`, `retriever_messages`, `retries`, `snippets`) is deliberately isolated from the parent's `messages`, so its own tool-calling scratchpad never pollutes the supervisor's conversation. |
| `after_retrieve` | A small bridge node: reads `state["snippets"]` (written by the subgraph above) and appends a summary `AIMessage` to the *parent's own* message history, so the supervisor's next decision can "see" that retrieval happened. |
| `call_report_generator` | Calls `agents.reporter.generate_report(query, snippets)` — see [§3](#3-report-generator-agent). Sets `state["answer"]`, then routes straight to `END` (no loop back to supervisor — saves an LLM call, since nothing else needs to happen after the answer is ready). |

## 2. Data Retriever Agent

`agents/retriever.py` — the "agentic RAG" pattern: retrieve, grade relevance,
and rewrite-and-retry if the result wasn't actually relevant, instead of a
single fire-and-forget similarity search.

![Retriever graph](assets/graph-retriever.png)

| Node | What it does |
|---|---|
| `generate_query_or_respond` | On the first pass, seeds its own message history with its system prompt (`agents/prompts/data_retriever.md`) plus the query. Calls the LLM bound with the `retrieve_knowledge_base` tool. |
| `retrieve` | Runs the tool: semantic search over `knowledge_base.txt` via an in-memory vector store (`InMemoryVectorStore` + `OpenAIEmbeddings`), top **`RETRIEVER_TOP_K`=2** matches. Writes the result into both its own scratchpad *and* `state["snippets"]` directly (no separate extraction node needed). |
| `grade_documents` *(router, not a node)* | A structured-output LLM call (`GradeDocuments`, binary `yes`/`no`) checks whether what was retrieved actually answers the *original* question. Relevant → done. Not relevant, retries left → `rewrite_question`. Not relevant, retries exhausted (`RETRIEVER_MAX_REWRITES`=2) → done anyway with the best-effort result. |
| `rewrite_question` | Asks the LLM to rewrite the query for a better retrieval attempt, increments the retry counter, loops back to `generate_query_or_respond`. |

**Chunking**: `knowledge_base.txt` is split with `RecursiveCharacterTextSplitter`
(`chunk_size=800`, `chunk_overlap=100` — sized so every current policy topic
stays in one chunk; a future longer paragraph still gets safely sub-split
instead of growing unbounded).

## 3. Report Generator Agent

`agents/reporter.py` — no graph, because the test brief specifies this agent
needs **no tools**: it's one LLM call. `generate_report(query, snippets)`:

- If `snippets` is empty, skips the LLM entirely and returns a fixed
  "couldn't find relevant information" message (cheap, no wasted call).
- Otherwise streams the synthesis via `.astream()` (real token-level output,
  same technique as the supervisor) using the prompt in
  `agents/prompts/report_generator.md`: persona "BBL Assistant", synthesize a
  **cohesive, non-redundant, Markdown-formatted** answer using *only* the
  given snippets, and say so plainly if the snippets don't actually answer
  the question (never invent facts).

---

## Important implementation details

### Step-by-step trace ("thinking")
Every streamed run emits `status` events in real time — `thinking` →
`calling_tool` → `retrieving` → `generating` (or straight to a direct reply)
— and every run (streaming) is also persisted as one JSON record to
`agents/memory/runs.jsonl`:
```json
{
  "message_id": "...", "session_id": "...", "question": "...", "answer": "...",
  "usage": {"input_tokens": 991, "output_tokens": 165, "total_tokens": 1156, "latency": 6.16},
  "steps": [
    {"step": "calling_tool", "elapsed": 1.23, "tool": "handoff_to_agent", "input": {"agent_name": "data_retriever", "task_description": "..."}},
    {"step": "retrieving", "elapsed": 5.02, "output": ["..."], "snippet_count": 1},
    {"step": "calling_tool", "elapsed": 6.15, "tool": "handoff_to_agent", "input": {"agent_name": "report_generator", "task_description": "..."}},
    {"step": "report_generated", "elapsed": 6.15, "output": "..."}
  ],
  "completed": true, "created_at": "2026-08-28T14:25:50.77"
}
```
A placeholder for a real database (`_save_run()` in `agents/runner.py`) — swap
its body for a real insert later without touching anything else. Only the
streaming path (`stream_events()`) logs; the plain non-streaming `run()` does
not (a known gap, not yet closed).

### Context management
- **Trimming**: once the supervisor's own conversation exceeds
  `CONTEXT_TOKEN_THRESHOLD` (**2000** tokens, approximate — LangChain's
  built-in counter, no tokenizer dependency), `trim_messages(strategy="last",
  start_on="human")` keeps the most recent `CONTEXT_KEEP_TOKENS` (**800**).
- **Personalization memory**: the trimmed-off *older* messages are not
  discarded — an LLM summarizes them into 2–3 sentences of durable facts and
  appends them to `agents/memory/<session_id>.jsonl`. `load_memory` reads
  this back in on the session's next run. If the summarization call itself
  fails, it falls back to a truncated raw excerpt rather than failing the
  request.
- The retriever's own rewrite loop is capped separately (`RETRIEVER_MAX_REWRITES`).

### Usage tracking
`stream_usage=True` on every `ChatOpenAI` call (otherwise a *streaming* call
reports zero tokens). `stream_events()` sums `input_tokens`/`output_tokens`/
`total_tokens` across every LLM call in the run (both supervisor decisions and
the final synthesis), plus wall-clock `latency`, sent as one `usage` SSE
event right before `[DONE]` and saved to `runs.jsonl`.

### Streaming (SSE)
Real per-token streaming, not simulated — both `supervisor` and
`call_report_generator` use `.astream()` + chunk accumulation internally so
LangGraph's `stream_mode="messages"` can forward genuine deltas as they
arrive. Event types, always in this order:

| type | when |
|---|---|
| `session` | Always first — the `session_id` to save for continuing this conversation |
| `status` | `thinking` / `calling_tool` (+ `tool` name) / `retrieving` / `generating` |
| `content` | A chunk of the final answer — **only ever from `call_report_generator`** (see below) |
| `usage` | Once, right before `[DONE]` |
| `error` | A mid-stream failure — can't become an HTTP error code once the 200 has started |
| — | `[DONE]` — always sent, success or failure |

### Session management
`session_id` is supplied by the caller, or generated and **echoed back** if
omitted (`ChatResponse.session_id`, or the first SSE event) — decoupled from
the API key entirely. (Earlier it was derived from a hash of the single
shared API key, meaning *every* request piled onto one ever-growing shared
conversation regardless of topic — a real bug found during testing, since
fixed.) Persisted via LangGraph's `AsyncSqliteSaver` at
`agents/memory/checkpoints.sqlite`, keyed by `session_id` as the `thread_id`
— survives a server restart.

The checkpoint file runs in **WAL mode** (`PRAGMA journal_mode=WAL`, set on
every connection in `astream_run()`) specifically so two processes — e.g. the
API server *and* a standalone test script — can read/write it at the same
time without the default SQLite behavior of one exclusive lock on the whole
file (`database is locked`). Verified with genuine concurrent load (an API
request and a separate script hitting the same file at once, several rounds)
before and after — WAL removed the failures. If you still hit it under heavy
concurrency, point one process at a different file via `CHECKPOINT_DB_PATH`.

### Direct replies vs. the RAG pipeline
The supervisor's prompt explicitly allows two, and only two, non-handoff
replies: (1) a brief, direct answer to a question that clearly isn't about
policy (a greeting, "who are you") — instead of forcing every message through
retrieval and getting an incoherent "I don't have that info, but here's an
unrelated policy" answer, and (2) echoing the report_generator's finished
answer to end the workflow. `supervisor_node` trusts a genuine non-empty
direct reply as the real answer; an *empty* one falls back to a generic
apology instead of ending the run with silence.

---

## API reference

Full interactive docs at `/docs` (Swagger) or `/redoc` once running.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness/readiness — status, uptime, environment |
| `POST` | `/api/v1/chat/completion` | The chat endpoint (below) |
| `GET` | `/api/v1/runs` | JSON dump of `agents/memory/runs.jsonl` — powers `/dashboard` below |
| `GET` | `/dashboard` | Monitoring dashboard (see below) |

**`POST /api/v1/chat/completion`** — header `X-API-Key: <API_KEY>` required.

```json
// Request
{ "query": "What is the annual leave policy?", "stream": true, "session_id": null }

// Response (stream: false)
{ "answer": "...", "session_id": "a1b2c3d4e5f6a7b8" }

// Response (stream: true) — text/event-stream
data: {"type": "session", "session_id": "a1b2c3d4e5f6a7b8"}
data: {"type": "status", "status": "calling_tool", "tool": "handoff_to_agent"}
data: {"type": "status", "status": "retrieving"}
data: {"type": "content", "content": "Full-time employees accrue "}
data: {"type": "content", "content": "**15 days** of annual leave..."}
data: {"type": "usage", "input_tokens": 991, "output_tokens": 165, "total_tokens": 1156, "latency": 6.16}
data: [DONE]
```

---

## Monitoring dashboard

`GET /dashboard` — a single self-contained HTML page (vanilla JS, no build step, no new dependency) reading every logged run from `GET /api/v1/runs` (which just serves back `agents/memory/runs.jsonl`, newest first, capped to 500). Both are gated behind the same `X-API-Key` as `/chat/completion` — each record holds a real user question/answer. The page itself is unauthenticated static HTML with no data in it; it asks for the token client-side (kept in `sessionStorage` for the tab) and sends it as `X-API-Key` on its own fetch, same pattern `streamlit_app.py` uses for its own login gate.

Shows summary stats (total runs, success rate, avg latency, avg tokens), a latency-over-time chart (drawn on a plain `<canvas>`, no charting library), and a table of every run — click a row to expand the full record (question, answer, per-step trace, usage).

![Runs dashboard](assets/dashboard-screenshot.png)

---

## Installation & running

```bash
# 1. Clone the repo
git clone https://github.com/narusrn/BBLAgent.git
cd BBLAgent

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# then fill in OPENAI_API_KEY (or the Azure OPTION B block) and API_KEY
# generate an API_KEY: python -c "import secrets; print(secrets.token_urlsafe(32))"

# 5. Run the API
uvicorn api.main:app --reload
# -> http://127.0.0.1:8000/docs

# 6. Run the chat UI (separate terminal — no need for the API to be running;
#    it calls the agents in-process, same as it will on Streamlit Cloud)
streamlit run streamlit_app.py
# -> http://localhost:8501
```

### Testing the API directly
```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/chat/completion \
  -H "content-type: application/json" \
  -H "X-API-Key: <your API_KEY>" \
  -d '{"query": "What is the annual leave policy?"}'
```
