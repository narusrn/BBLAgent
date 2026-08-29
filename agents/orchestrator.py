"""Supervisor / handoff graph coordinating the two agents from the test brief.

A supervisor LLM decides, via a `handoff_to_agent` tool call, which agent runs
next (`Command(goto=...)` — the LangGraph handoff pattern). It always hands off
to data_retriever first, then report_generator, then answers directly (no more
tool calls) once report_generator has produced the final answer.

    __start__ -> load_memory -> supervisor <-> tools -> call_data_retriever -> supervisor
                                     |                -> call_report_generator -> __end__
                                     '-> __end__ (no tool call = done)

agents.retriever / agents.reporter don't exist yet (comment stubs) so
call_data_retriever_node / call_report_generator_node are placeholders — swap
their bodies for real calls once those modules implement:

    agents.retriever.retrieve(query: str) -> list[str]
    agents.reporter.generate_report(query: str, snippets: list[str]) -> str

load_memory / trimming (personalization): load_memory loads this session's
saved long-term memory notes before the loop starts; every supervisor turn
trims the running history back to CONTEXT_KEEP_TOKENS once it exceeds
CONTEXT_TOKEN_THRESHOLD, and the trimmed-off (older) messages are summarized
by an LLM and appended to the session's memory file instead of being dropped.

This module only DEFINES the graph (state, nodes, tools, wiring) and compiles
it once as `graph`/`builder`. Actually running it — run()/astream_run(), the
checkpointer, real streaming — lives in agents/runner.py.
"""

import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from agents.llm import get_llm
from agents.retriever import graph as retriever_graph

logger = logging.getLogger(__name__)

MEMORY_DIR = Path(__file__).parent / "memory"
MEMORY_DIR.mkdir(exist_ok=True)
# ponytail: approximate token counter (built into langchain) instead of a real
# tokenizer — good enough for "should we trim yet?"
CONTEXT_TOKEN_THRESHOLD = int(os.getenv("CONTEXT_TOKEN_THRESHOLD", "2000"))
CONTEXT_KEEP_TOKENS = int(os.getenv("CONTEXT_KEEP_TOKENS", "800"))
# Hard cap on supervisor decision-loop iterations per run (normal flow takes
# exactly 2: decide->retriever, decide->reporter). Guards against a runaway
# loop — e.g. a model that keeps handing off instead of finishing — burning
# LLM calls indefinitely.
MAX_STEPS = int(os.getenv("SUPERVISOR_MAX_STEPS", "6"))
# Used both when MAX_STEPS is hit and when supervisor decides not to call a
# tool at all (see supervisor_node) — in this graph, call_report_generator
# always routes straight to END, so supervisor never legitimately gets a
# "final reply" turn. A tool-call-free decision is therefore always an
# anomaly, never a real answer — this is the safe, generic stand-in for it.
FALLBACK_MESSAGE = (
    "ขออภัยครับ ระบบไม่สามารถประมวลผลคำถามนี้ได้ในเวลาที่กำหนด กรุณาลองใหม่อีกครั้ง"
)

# ---- agent registry: reads agents/prompts/*.md -----------------------------
# Each file's frontmatter (name, description) drives the supervisor's routing
# prompt; the body is that agent's own system prompt, for when agents.retriever
# / agents.reporter become real. Adding a new agent to the prompt is just
# adding a new .md file here — no code change needed for that part. Wiring its
# actual graph node (call_<name> below) is still a separate, deliberate step.
PROMPTS_DIR = Path(__file__).parent / "prompts"
_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.DOTALL)


def load_agents() -> dict[str, dict]:
    """Raw read of agents/prompts/*.md — always hits disk. get_agents() below
    (TTL-cached) is what the rest of this module actually calls."""
    agents = {}
    for path in sorted(PROMPTS_DIR.glob("*.md")):
        if path.name.startswith("_"):
            continue  # internal template, not a routable agent (see get_supervisor_prompt)
        match = _FRONTMATTER_RE.match(path.read_text(encoding="utf-8"))
        if not match:
            logger.warning("agents/prompts/%s has no frontmatter, skipping", path.name)
            continue
        meta_block, body = match.groups()
        meta = dict(line.split(":", 1) for line in meta_block.splitlines() if ":" in line)
        meta = {k.strip(): v.strip() for k, v in meta.items()}
        name = meta.get("name", path.stem)
        agents[name] = {"description": meta.get("description", ""), "body": body.strip()}
    return agents


# Re-read from disk at most once per AGENTS_CACHE_TTL_SECONDS, so an edited .md
# takes effect without a server restart but isn't re-read on every request.
AGENTS_CACHE_TTL_SECONDS = int(os.getenv("AGENTS_CACHE_TTL_SECONDS", str(3 * 60 * 60)))
_agents_cache: dict = {"value": None, "loaded_at": 0.0}


def get_agents() -> dict[str, str]:
    now = time.monotonic()
    if _agents_cache["value"] is None or now - _agents_cache["loaded_at"] > AGENTS_CACHE_TTL_SECONDS:
        _agents_cache["value"] = {name: info["description"] for name, info in load_agents().items()}
        _agents_cache["loaded_at"] = now
        logger.info("agent registry (re)loaded: %s", list(_agents_cache["value"]))
    return _agents_cache["value"]


class GraphState(TypedDict):
    session_id: str
    query: str
    task_description: str
    messages: Annotated[list[BaseMessage], add_messages]
    snippets: list[str]
    answer: str
    step: int  # supervisor invocation count this run — see MAX_STEPS


def _memory_path(session_id: str) -> Path:
    MEMORY_DIR.mkdir(exist_ok=True)
    return MEMORY_DIR / f"{session_id}.jsonl"


async def _summarize_for_memory(dropped: list[BaseMessage]) -> str:
    """Extract durable facts/preferences from the messages being trimmed out,
    instead of just archiving the raw transcript. Falls back to a truncated raw
    excerpt if no LLM key is configured or the call fails — trimming must never
    crash the request over an optional personalization step."""
    raw = "\n".join(f"{m.type}: {m.content}" for m in dropped)[:4000]
    try:
        llm = get_llm(temperature=0)
        response = await llm.ainvoke(
            "Summarize the key facts and preferences about the user from this "
            "conversation excerpt, in 2-3 sentences, for personalizing future "
            f"replies:\n\n{raw}"
        )
        return str(response.content).strip()
    except Exception:
        logger.warning("memory summarization LLM call failed, saving raw excerpt instead", exc_info=True)
        return raw[:2000]


async def _maybe_trim_and_remember(state: GraphState) -> dict:
    """Runs at the top of every supervisor turn (the 'before_model' hook)."""
    messages = state["messages"]
    total_tokens = count_tokens_approximately(messages)
    if total_tokens <= CONTEXT_TOKEN_THRESHOLD:
        return {}

    kept = trim_messages(
        messages,
        max_tokens=CONTEXT_KEEP_TOKENS,
        token_counter="approximate",
        strategy="last",
        start_on="human",
        include_system=True,
    )
    kept_ids = {m.id for m in kept}
    dropped = [m for m in messages if m.id not in kept_ids]
    if not dropped:
        return {}

    summary = await _summarize_for_memory(dropped)
    with _memory_path(state["session_id"]).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"summary": summary}, ensure_ascii=False) + "\n")
    logger.info(
        "before_model: %d tokens > threshold %d, trimmed %d messages to memory",
        total_tokens, CONTEXT_TOKEN_THRESHOLD, len(dropped),
    )
    # RemoveMessage deletes by id via the add_messages reducer — the idiomatic
    # way to prune history when messages is an Annotated add_messages field.
    return {"messages": [RemoveMessage(id=m.id) for m in dropped]}


@tool
def handoff_to_agent(
    agent_name: str,
    task_description: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
):
    """Hand off the task to one of the two agents.

    Args:
        agent_name: which agent to call next — "data_retriever" or "report_generator".
        task_description: clear description of what that agent should do.
    """
    if agent_name not in get_agents():
        return ToolMessage(
            content=f"Unknown agent: {agent_name}. Available: {list(get_agents())}",
            tool_call_id=tool_call_id,
        )
    return Command(
        goto=f"call_{agent_name}",
        update={
            "task_description": task_description,
            "messages": [
                ToolMessage(
                    content=f"Handed off to {agent_name}: {task_description}",
                    tool_call_id=tool_call_id,
                )
            ],
        },
    )


_SUPERVISOR_PROMPT_PATH = PROMPTS_DIR / "_supervisor.md"


def get_supervisor_prompt() -> str:
    """Leading underscore (not agents/prompts/*.md picked up by load_agents())
    so it's never listed as a hand-off-able agent — same reasoning as
    retriever.py's grade/rewrite prompts. team_section rebuilds from
    get_agents() (TTL-cached); current time is stamped fresh on every call,
    same as the reference this supervisor pattern was adapted from."""
    template = _SUPERVISOR_PROMPT_PATH.read_text(encoding="utf-8")
    team_section = "\n".join(f"- {name}: {desc}" for name, desc in get_agents().items())
    return template.format(
        current_datetime=datetime.now().strftime("%Y-%m-%d %H:%M:%S %A"),
        team_section=team_section,
    )


def _supervisor_model() -> str | None:
    """Supervisor only picks 1-of-2 agents — it doesn't need the same model the
    agents use for the actual work. Only overrides for the openai provider: the
    test brief's Azure resource only grants one deployment (gpt-5-mini), so
    there's no faster deployment to swap in there."""
    if os.getenv("LLM_PROVIDER", "openai").lower() == "azure":
        return None
    return os.getenv("SUPERVISOR_MODEL", "gpt-4o-mini")


async def supervisor_node(state: GraphState, config: RunnableConfig) -> dict:
    step = state.get("step", 0)
    if step >= MAX_STEPS:
        logger.warning("supervisor: hit MAX_STEPS=%d (session=%s), stopping without a tool call", MAX_STEPS, state["session_id"])
        return {
            "messages": [AIMessage(content=FALLBACK_MESSAGE)],
            "answer": FALLBACK_MESSAGE,
        }

    trim_update = await _maybe_trim_and_remember(state)
    # stream_usage=True: OpenAI-compatible streaming only reports token usage on
    # a final chunk when asked — without it, real streaming calls report 0 tokens.
    llm = get_llm(model=_supervisor_model(), temperature=0, stream_usage=True).bind_tools([handoff_to_agent])
    # trim_update may contain RemoveMessage ops for this turn's *next* state; the
    # messages we send to the LLM right now are simply whatever is already trimmed.
    history = state["messages"] if not trim_update else [m for m in state["messages"] if m.id not in {r.id for r in trim_update["messages"]}]

    # .astream() + chunk accumulation (not .ainvoke()) so LangGraph's
    # stream_mode="messages" can forward real per-token deltas to the SSE client
    # as they arrive, instead of the whole response landing in one chunk.
    full = None
    async for piece in llm.astream([SystemMessage(content=get_supervisor_prompt())] + history, config=config):
        full = piece if full is None else full + piece

    if not getattr(full, "tool_calls", None):
        # No tool call means either (a) a deliberate direct reply — the prompt
        # now authorizes this for non-policy questions ("who are you", small
        # talk) and for echoing report_generator's already-produced answer —
        # or (b) the model produced nothing at all. (a) is trusted as-is:
        # the prompt's boundaries plus runner.py's stream suppression (raw
        # supervisor content never streams live token-by-token; only this
        # final, complete answer is ever shown) are the guardrails against a
        # repeat of the earlier leak. (b) still needs a safe fallback so the
        # run never ends with a silent empty answer.
        content = (full.content or "").strip()
        if not content:
            logger.warning("supervisor: no tool call and no content at all (session=%s, step=%d) — using fallback", state["session_id"], step)
            content = FALLBACK_MESSAGE
            full = AIMessage(content=content)
        else:
            logger.info("supervisor: direct reply without a tool call (session=%s): %.200s", state["session_id"], content)

        updates = {"messages": [full], "answer": content, "step": step + 1}
        if trim_update:
            updates["messages"] = trim_update["messages"] + updates["messages"]
        return updates

    updates = {"messages": [full], "step": step + 1}
    if trim_update:
        updates["messages"] = trim_update["messages"] + updates["messages"]
    return updates


def supervisor_router(state: GraphState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


def after_retrieve_node(state: GraphState) -> dict:
    """agents.retriever.graph is embedded directly as the "call_data_retriever"
    node below (not wrapped in a function) so orchestrator.graph.get_graph(
    xray=True) can expand it into its own box in the diagram. Its internal
    retriever_messages never touch this graph's `messages` (see retriever.py's
    module docstring for why) — this node is the bridge back: it tells the
    supervisor, in its own conversation, that retrieval happened."""
    logger.info("call_data_retriever: query=%r snippets=%d", state["query"], len(state["snippets"]))
    note = AIMessage(
        content=f"Retrieved {len(state['snippets'])} snippet(s):\n" + "\n".join(state["snippets"]),
        name="data_retriever",
    )
    return {"messages": [note]}


async def call_report_generator_node(state: GraphState, config: RunnableConfig) -> dict:
    from agents.reporter import generate_report  # local import: avoids a module-load-time cycle

    logger.info("call_report_generator: snippets=%d", len(state["snippets"]))
    answer = await generate_report(state["query"], state["snippets"], config=config)
    note = AIMessage(content=answer, name="report_generator")
    return {"answer": answer, "messages": [note]}


def load_memory_node(state: GraphState) -> dict:
    path = _memory_path(state["session_id"])
    notes = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                notes.append(json.loads(line)["summary"])

    new_messages: list[BaseMessage] = []
    if notes and not state["messages"]:
        new_messages.append(SystemMessage(content="Known context about this user:\n" + "\n".join(notes)))
    new_messages.append(HumanMessage(content=state["query"]))

    logger.info("load_memory: session=%s loaded_notes=%d", state["session_id"], len(notes))
    return {"messages": new_messages}


builder = StateGraph(GraphState)
builder.add_node("load_memory", load_memory_node)
builder.add_node("supervisor", supervisor_node)
builder.add_node("tools", ToolNode([handoff_to_agent]))
# retriever_graph embedded directly (not a wrapper function) — see
# after_retrieve_node's docstring for why, and retriever.py's module
# docstring for how its state stays isolated from this graph's.
builder.add_node("call_data_retriever", retriever_graph)
builder.add_node("after_retrieve", after_retrieve_node)
builder.add_node("call_report_generator", call_report_generator_node)

builder.add_edge(START, "load_memory")
builder.add_edge("load_memory", "supervisor")
builder.add_conditional_edges("supervisor", supervisor_router, {"tools": "tools", END: END})
# No declared edge from "tools": handoff_to_agent's Command(goto=...) IS the
# routing. A declared conditional_edges here does NOT act as a fallback that
# Command overrides — verified empirically it fires unconditionally *alongside*
# the Command target, double-running whichever node it points to. Leave it out.
builder.add_edge("call_data_retriever", "after_retrieve")
builder.add_edge("after_retrieve", "supervisor")
builder.add_edge("call_report_generator", END)

# In-memory only (no checkpointer) — used by run() for the non-streaming API path.
graph = builder.compile()
