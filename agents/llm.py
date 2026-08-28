"""Shared LLM client factory — one provider switch (LLM_PROVIDER=azure|openai)
used by every agent (retriever, reporter, and orchestrator's memory summarizer)
so provider config lives in one place.
"""

import os

from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, ChatOpenAI

load_dotenv()  # no-op if api/main.py already loaded it; required when run standalone (scripts, tests)


def get_llm(*, model: str | None = None, **kwargs):
    """model overrides the configured default — e.g. a faster/cheaper model for
    a routing-only call that doesn't need the same model doing the real work."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "azure":
        return AzureChatOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_deployment=model or os.environ["AZURE_OPENAI_DEPLOYMENT"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            **kwargs,
        )
    return ChatOpenAI(
        model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.environ["OPENAI_API_KEY"],
        **kwargs,
    )
