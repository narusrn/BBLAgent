"""Report Generator agent — synthesizes Data Retriever's raw snippets into one
cohesive, non-redundant, well-formatted answer. Per the test brief this agent
needs no tools: it's a single LLM call, so unlike agents.retriever there's no
graph here — just generate_report(query, snippets) -> str, the only thing
agents.orchestrator calls.

Streams via .astream() + chunk accumulation (not .ainvoke()), same reasoning
as agents.orchestrator.supervisor_node: LangGraph's stream_mode="messages" can
only forward real per-token deltas if the underlying LLM call itself streams.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agents.llm import get_llm

NO_SNIPPETS_MESSAGE = "I couldn't find any relevant information in the knowledge base to answer this question."


def _system_prompt() -> str:
    from agents.orchestrator import load_agents  # local import: avoids a module-load-time cycle

    return load_agents()["report_generator"]["body"]


async def generate_report(query: str, snippets: list[str], config: RunnableConfig | None = None) -> str:
    if not snippets:
        return NO_SNIPPETS_MESSAGE

    context = "\n\n---\n\n".join(snippets)
    prompt = (
        f"User's question: {query}\n\n"
        f"Retrieved snippets:\n{context}\n\n"
        "Write the final answer now — cohesive, non-redundant, well-formatted. "
        "Only use information present in the snippets above."
    )

    llm = get_llm(temperature=0, stream_usage=True)
    full = None
    async for piece in llm.astream([SystemMessage(content=_system_prompt()), HumanMessage(content=prompt)], config=config):
        full = piece if full is None else full + piece
    return str(full.content).strip()
