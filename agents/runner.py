"""Entry points that actually execute agents.orchestrator's graph. Split out
from orchestrator.py (which only defines the graph — state, nodes, tools,
wiring) so "how this runs" and "what this graph does" can be read and changed
independently.

  run(query, session_id)          — one-shot, no checkpointer, used by the
                                     non-streaming API path.
  astream_run(query, session_id)  — real token-level streaming, backed by a
                                     SQLite checkpointer keyed by session_id
                                     (thread_id), so a conversation survives
                                     a process restart. Yields raw LangGraph
                                     (stream_mode, chunk) pairs.
  stream_events(query, session_id) — astream_run(), fully shaped into ready-
                                     to-send "data: ...\n\n" SSE lines (see
                                     api/schemas/chat.py for the event shapes:
                                     SSEStatusEvent / SSEContentEvent /
                                     SSEUsageEvent / SSEErrorEvent), including
                                     error handling and the closing [DONE].
                                     api/routes/chat.py just receives this
                                     generator and hands it to StreamingResponse
                                     — no shaping, no try/except, of its own.
                                     Also logs one JSON record per run (query,
                                     answer, usage, step-by-step trace) to
                                     RUNS_LOG_PATH — see _save_run().
"""

import json
import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agents.orchestrator import GraphState, builder, graph

logger = logging.getLogger(__name__)

CHECKPOINT_DB_PATH = os.getenv("CHECKPOINT_DB_PATH", str(Path(__file__).parent / "memory" / "checkpoints.sqlite"))
# ponytail: JSON Lines file instead of a real database (Mongo, Postgres, ...) —
# same shape as one, one line per run, just append-only text. Swap _save_run's
# body for a real db_insert(...) call later; nothing else here has to change.
RUNS_LOG_PATH = os.getenv("RUNS_LOG_PATH", str(Path(__file__).parent / "memory" / "runs.jsonl"))

# The only two modes astream_run() requests below. Asserted on every chunk so
# that adding a third mode here without updating callers (api/routes/chat.py)
# fails loudly right where the contract is defined, instead of the new mode
# silently falling through chat.py's if/elif and never reaching the client.
STREAM_MODES = ("messages", "updates")


async def run(query: str, session_id: str = "default", messages: list | None = None) -> GraphState:
    return await graph.ainvoke(
        {
            "session_id": session_id,
            "query": query,
            "task_description": "",
            "messages": messages or [],
            "snippets": [],
            "answer": "",
            "step": 0,
        },
        config={"configurable": {"thread_id": session_id}},
    )


async def astream_run(query: str, session_id: str = "default"):
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB_PATH) as saver:
        # WAL mode: lets a reader and a writer (or two writers to different
        # parts of the file) proceed concurrently instead of one exclusive
        # lock on the whole file — cuts down "database is locked" when two
        # processes (e.g. the API server + a standalone script) both hit this
        # checkpoint file around the same time. Sticks in the file itself
        # once set, but cheap enough to just always ensure it.
        await saver.conn.execute("PRAGMA journal_mode=WAL;")
        checkpointed_graph = builder.compile(checkpointer=saver)
        config = {"configurable": {"thread_id": session_id}}
        inputs = {
            "session_id": session_id,
            "query": query,
            "task_description": "",
            "messages": [],
            "snippets": [],
            "answer": "",
            "step": 0,
        }
        async for stream_mode, chunk in checkpointed_graph.astream(
            inputs, config=config, stream_mode=list(STREAM_MODES)
        ):
            if stream_mode == "messages":
                if not (isinstance(chunk, tuple) and len(chunk) == 2):
                    raise TypeError(f"'messages' chunk shape changed, expected (msg, metadata): {chunk!r}")
            elif stream_mode == "updates":
                if not isinstance(chunk, dict):
                    raise TypeError(f"'updates' chunk shape changed, expected a dict: {chunk!r}")
            else:
                raise ValueError(f"unexpected stream_mode {stream_mode!r}, expected one of {STREAM_MODES}")
            yield stream_mode, chunk


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _save_run(record: dict) -> None:
    path = Path(RUNS_LOG_PATH)
    path.parent.mkdir(exist_ok=True)
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:
        # ponytail: logging a run must never fail the request over it
        logger.warning("failed to write run log to %s", RUNS_LOG_PATH, exc_info=True)


async def stream_events(query: str, session_id: str = "default"):
    """Ready-to-send SSE lines. Ends with one "usage" event then "[DONE]" on
    success; a mid-stream failure becomes an "error" event instead of raising
    — once streaming has started, a 200 response can't turn into an HTTP error
    anymore, so the failure has to travel as one more SSE event. Real per-token
    content comes from both the supervisor and call_report_generator nodes
    (both stream their LLM calls) — the "updates" stream_mode is only used for
    node-completion side data (snippets, tool args), never re-sent as content
    once it's already gone out live via "messages"."""
    logger.info("stream start query=%r session=%s", query, session_id)
    yield _sse({"type": "session", "session_id": session_id})
    message_id = str(uuid.uuid4())
    start = time.perf_counter()
    phase = None
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    steps = []  # step-by-step trace: one entry per status/content event, for _save_run
    answer_parts = []
    completed = False
    # Defensive dedup: verified in testing that a node's LLM call can rarely
    # appear twice in the message stream under a different run id with
    # near-identical content (root cause not fully isolated — reproducible in
    # the full graph, not in a minimal one). Locking onto the first id seen
    # per node and dropping any other id's chunks keeps both the SSE output
    # and the usage token count from doubling.
    first_id_per_node: dict[str, str] = {}

    def _log_step(step: str, **extra):
        steps.append({"step": step, "elapsed": round(time.perf_counter() - start, 2), **extra})

    try:
        async for stream_mode, chunk in astream_run(query, session_id):
            if stream_mode == "messages":
                msg, metadata = chunk
                node = metadata.get("langgraph_node")
                if node not in ("supervisor", "call_report_generator"):
                    continue

                msg_id = getattr(msg, "id", None)
                if msg_id is not None and first_id_per_node.setdefault(node, msg_id) != msg_id:
                    continue  # a duplicate re-generation for this node — drop it

                if getattr(msg, "usage_metadata", None):
                    for key in usage:
                        usage[key] += msg.usage_metadata.get(key, 0) or 0

                if getattr(msg, "tool_calls", None):
                    # Just the SSE ping here — tool_calls on a raw streaming delta
                    # chunk always has args={} (the JSON arrives token-by-token
                    # across many chunks; only the fully-merged message, seen
                    # below via stream_mode="updates", has real parsed args).
                    for tool_call in msg.tool_calls:
                        if tool_call.get("name"):
                            yield _sse({"type": "status", "status": "calling_tool", "tool": tool_call["name"]})
                    phase = "calling_tool"
                elif msg.content and node == "call_report_generator":
                    # The only node whose content is ever the real answer —
                    # generating the answer is its entire job.
                    if phase != "generating":
                        _log_step("generating", content=msg.content)
                        yield _sse({"type": "status", "status": "generating"})
                        phase = "generating"
                    answer_parts.append(msg.content)
                    yield _sse({"type": "content", "content": msg.content})
                elif msg.content:
                    # supervisor emitting bare content (not a tool call) mid-loop.
                    # Verified in testing this can happen and is NOT a final answer
                    # — call_report_generator always owns that — it's the model
                    # thinking out loud (once even echoed the internal memory-
                    # summary note back). Never forward it as answer content.
                    if phase != "thinking":
                        yield _sse({"type": "status", "status": "thinking"})
                        phase = "thinking"
                elif phase is None:
                    _log_step("thinking", content=msg.content or "")
                    yield _sse({"type": "status", "status": "thinking"})
                    phase = "thinking"

            elif stream_mode == "updates":
                for node_name, node_update in chunk.items():
                    # This node's invocation just finished — release its id lock so
                    # the *next* invocation (supervisor runs multiple times per
                    # request) isn't mistaken for a duplicate of this one.
                    first_id_per_node.pop(node_name, None)
                    if not node_update:
                        continue
                    if node_name == "supervisor":
                        for msg in node_update.get("messages", []):
                            for tool_call in getattr(msg, "tool_calls", None) or []:
                                _log_step("calling_tool", tool=tool_call["name"], input=tool_call.get("args", {}))
                        # supervisor answered directly instead of a tool call — a
                        # legitimate non-policy reply (e.g. "who are you"), the
                        # MAX_STEPS fallback, or the empty-content fallback. It
                        # never reaches call_report_generator in any of these cases.
                        if node_update.get("answer"):
                            _log_step("supervisor_direct_reply", output=node_update["answer"])
                            answer_parts.append(node_update["answer"])
                            yield _sse({"type": "content", "content": node_update["answer"]})
                    elif node_name == "call_data_retriever":
                        snippets = node_update.get("snippets", [])
                        _log_step("retrieving", output=[s[:300] for s in snippets], snippet_count=len(snippets))
                        yield _sse({"type": "status", "status": "retrieving"})
                    elif node_name == "call_report_generator" and node_update.get("answer"):
                        # content itself already went out live via "messages" above —
                        # this is just the record-keeping step, not a second SSE send.
                        _log_step("report_generated", output=node_update["answer"][:500])

        completed = True
        usage["latency"] = round(time.perf_counter() - start, 2)
        yield _sse({**usage, "type": "usage"})
    except Exception:
        logger.exception("stream failed query=%r session=%s", query, session_id)
        usage["latency"] = round(time.perf_counter() - start, 2)
        yield _sse({"type": "error", "message": "Failed to generate a response"})
    finally:
        _save_run({
            "message_id": message_id,
            "session_id": session_id,
            "question": query,
            "answer": "".join(answer_parts),
            "usage": usage,
            "steps": steps,
            "completed": completed,
            "created_at": datetime.now().isoformat(),
        })
        yield "data: [DONE]\n\n"
        logger.info("stream done query=%r session=%s", query, session_id)
