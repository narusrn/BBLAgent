"""Data Retriever agent — the "agentic RAG" pattern: a small self-contained
graph that retrieves from knowledge_base.txt, grades whether what it found is
actually relevant to the question, and rewrites the query + retries if not,
instead of a single fire-and-forget similarity search.

    START -> generate_query_or_respond -[tool call]-> retrieve -> grade_documents
                    ^                        |                         |
                    |                  [no tool call]              [relevant]
                    |                        v                         v
                    +---------------- rewrite_question <--[not relevant, retries left]
                                             |
                                            END (gives up after MAX_REWRITES)

Deliberately stops short of generating an answer (no generate_answer node,
unlike the reference LangGraph "agentic RAG" tutorial this is adapted from) —
per the test brief, that's Report Generator's job. Its state uses `query`,
`retriever_messages` and `snippets` — NOT a shared `messages` key — precisely
so agents.orchestrator can embed `graph` (below) directly as a node:
    builder.add_node("call_data_retriever", graph)
instead of wrapping it in a Python function. A shared `messages` key would
otherwise mix this agent's own tool-calling scratchpad into the supervisor's
conversation history. Embedding the compiled graph directly (rather than a
wrapper function) is also what makes `orchestrator.graph.get_graph(xray=True)`
able to expand this agent into its own box in the diagram, instead of a single
opaque node.
"""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from agents.llm import get_llm

logger = logging.getLogger(__name__)

KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "knowledge_base.txt"
MAX_REWRITES = int(os.getenv("RETRIEVER_MAX_REWRITES", "2"))
# as_retriever()'s default k=4 is tuned for large corpora — knowledge_base.txt
# is only ~7 paragraphs total, so k=4 pulled back more than half the document
# (verified: "annual leave" also returned travel/benefits/remote-work noise).
RETRIEVER_TOP_K = int(os.getenv("RETRIEVER_TOP_K", "2"))
# RecursiveCharacterTextSplitter's default separator order (["\n\n", "\n", " ", ""])
# tries paragraph breaks first — knowledge_base.txt's existing blank-line-per-topic
# structure is respected as-is — and only falls through to sentence/word splits for
# a paragraph that actually exceeds chunk_size, with overlap so a boundary split
# doesn't sever context. 800 (not the more common 500) because the longest current
# topic paragraph is 747 chars — every topic stays one whole chunk today, while a
# future longer paragraph still gets safely sub-split instead of growing unbounded.
CHUNK_SIZE = int(os.getenv("RETRIEVER_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("RETRIEVER_CHUNK_OVERLAP", "100"))


def _load_documents():
    text = KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.create_documents([text])


EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")


@lru_cache(maxsize=1)
def _get_retriever():
    # NOTE: OpenAIEmbeddings specifically (not agents.llm.get_llm's Azure/OpenAI
    # switch) — the test brief's Azure resource only grants a chat deployment
    # (gpt-5-mini), no embeddings deployment, so this only works with
    # LLM_PROVIDER=openai / a real OPENAI_API_KEY set.
    # text-embedding-3-large, not the default ada-002: verified with a Thai
    # query ("พนักงานลาพักร้อนได้กี่วันต่อปี?") that ada-002 and 3-small both
    # ranked the wrong policy chunk first (cross-lingual match too weak) while
    # 3-large ranked the correct one — this knowledge base gets asked about in
    # both English and Thai.
    vectorstore = InMemoryVectorStore.from_documents(
        documents=_load_documents(),
        embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
    )
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_TOP_K})


@tool
def retrieve_knowledge_base(query: str) -> str:
    """Search knowledge_base.txt for passages relevant to the query."""
    docs = _get_retriever().invoke(query)
    return "\n\n".join(d.page_content for d in docs)


class RetrieverState(TypedDict):
    query: str
    retriever_messages: Annotated[list[BaseMessage], add_messages]
    retries: int
    snippets: list[str]


class GradeDocuments(BaseModel):
    binary_score: Literal["yes", "no"] = Field(description="Are the retrieved docs relevant to the question?")


# Only the system prompt lives in agents/prompts/data_retriever.md (it needs
# routable-agent frontmatter for load_agents() to find it). The grade/rewrite
# templates below are internal to this agent's own retry loop, not something
# a supervisor ever routes to, so they're plain constants here instead.
GRADE_PROMPT = """\
You are grading whether a retrieved document is relevant to a user question.

Retrieved document:
{context}

User question: {question}

If the document contains information related to the question, grade it 'yes', else 'no'."""

REWRITE_PROMPT = """\
This question didn't retrieve a relevant document from the knowledge base:
-------
{question}
-------
Reason about the underlying intent and rewrite it as a clearer, more specific
question likely to retrieve a better match. Return only the rewritten question."""


def _system_prompt() -> str:
    from agents.orchestrator import load_agents  # local import: avoids a module-load-time cycle

    return load_agents()["data_retriever"]["body"]


def generate_query_or_respond(state: RetrieverState) -> dict:
    """Entry node. Seeds retriever_messages from state["query"] the first time
    through (retriever_messages starts absent — this subgraph deliberately
    does NOT share a "messages" key with the parent graph, see module
    docstring) — subsequent passes (after a rewrite) just add the new response
    onto what's already there."""
    history = state.get("retriever_messages") or []
    seed: list[BaseMessage] = []
    if not history:
        seed = [SystemMessage(content=_system_prompt()), HumanMessage(content=state["query"])]
        history = seed

    llm = get_llm(temperature=0).bind_tools([retrieve_knowledge_base])
    response = llm.invoke(history)
    return {"retriever_messages": seed + [response]}


def route_on_tool_calls(state: RetrieverState) -> str:
    last = state["retriever_messages"][-1]
    return "retrieve" if getattr(last, "tool_calls", None) else END


def retrieve_node(state: RetrieverState) -> dict:
    """Not a generic ToolNode: also writes state["snippets"] directly, so the
    parent graph gets results without an extra extraction node.

    The model can emit more than one tool call in a single turn (e.g. trying
    a few phrasings at once) — every one of them needs a matching ToolMessage,
    or the next LLM call 400s with "tool_calls must be followed by tool
    messages responding to each tool_call_id" (reproduced with a Thai query
    that triggered 3 parallel tool calls)."""
    tool_calls = state["retriever_messages"][-1].tool_calls
    tool_messages = [
        ToolMessage(content=retrieve_knowledge_base.invoke(tc["args"]), tool_call_id=tc["id"])
        for tc in tool_calls
    ]
    return {"retriever_messages": tool_messages, "snippets": [tm.content for tm in tool_messages]}


def grade_documents(state: RetrieverState) -> str:
    context = "\n\n".join(state["snippets"]) if state.get("snippets") else ""

    grader = get_llm(temperature=0).with_structured_output(GradeDocuments)
    prompt = GRADE_PROMPT.format(question=state["query"], context=context)
    result = grader.invoke(prompt)

    if result.binary_score == "yes":
        return END
    if state.get("retries", 0) >= MAX_REWRITES:
        logger.info("retriever: giving up after %d rewrite(s), returning best-effort docs", state.get("retries", 0))
        return END
    return "rewrite_question"


def rewrite_question(state: RetrieverState) -> dict:
    llm = get_llm(temperature=0)
    response = llm.invoke(REWRITE_PROMPT.format(question=state["query"]))
    logger.info("retriever: rewrite attempt %d: %r -> %r", state.get("retries", 0) + 1, state["query"], response.content)
    return {
        "retriever_messages": [HumanMessage(content=response.content)],
        "retries": state.get("retries", 0) + 1,
    }


workflow = StateGraph(RetrieverState)
workflow.add_node("generate_query_or_respond", generate_query_or_respond)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("rewrite_question", rewrite_question)

workflow.add_edge(START, "generate_query_or_respond")
workflow.add_conditional_edges(
    "generate_query_or_respond", route_on_tool_calls, {"retrieve": "retrieve", END: END}
)
workflow.add_conditional_edges(
    "retrieve", grade_documents, {END: END, "rewrite_question": "rewrite_question"}
)
workflow.add_edge("rewrite_question", "generate_query_or_respond")

graph = workflow.compile()


async def retrieve(query: str) -> list[str]:
    """Standalone entry point — agents.orchestrator no longer calls this; it
    embeds `graph` directly as a node instead (see module docstring). Kept for
    any direct/non-graph caller."""
    result = await graph.ainvoke({"query": query, "retries": 0})
    return result.get("snippets") or ["No relevant information found in knowledge_base.txt."]


