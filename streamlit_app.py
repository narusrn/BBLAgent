# Streamlit Cloud entrypoint (root-level file, per Streamlit Cloud convention).
# Calls agents.runner directly, in-process — no HTTP hop to api/main.py.
# Streamlit Cloud only runs this one script; it can't also run a separate
# FastAPI process, so this can't go through the API the way local dev can.

import asyncio
import json
import os
import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # local dev: .env

# Streamlit Cloud: secrets come from st.secrets, not real env vars — copy them
# in so agents.llm.get_llm() (which reads os.getenv) works the same either way.
try:
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except Exception:
    pass  # no secrets configured (e.g. local run without .streamlit/secrets.toml)

from agents.runner import stream_events  # noqa: E402 (must follow the env setup above)

st.set_page_config(page_title="BBLAgent Chat", page_icon="💬")

# Same token api/routes/chat.py checks via the X-API-Key header (see
# require_api_key there) — gates this page too, since Streamlit Cloud has no
# concept of per-request headers. No API_KEY configured (e.g. local dev
# without a .env) skips the gate entirely.
API_KEY = os.environ.get("API_KEY")
if "authed" not in st.session_state:
    st.session_state.authed = not API_KEY

if not st.session_state.authed:
    st.title("🔒 BBL Assistant")
    token = st.text_input("Access token", type="password")
    if token:
        if token == API_KEY:
            st.session_state.authed = True
            st.rerun()
        else:
            st.error("Invalid token")
    st.stop()

st.title("💬 BBLAgent — RAG Chat (test)")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:16]
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user"/"assistant", "content": str}]

st.caption(f"Session: {st.session_state.session_id}")

if st.sidebar.button("New session"):
    st.session_state.session_id = uuid.uuid4().hex[:16]
    st.session_state.messages = []
    st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


def sync_stream_chat(query: str, session_id: str):
    """Bridges agents.runner's async SSE-line generator to a plain sync
    generator, since st.write_stream expects one — Streamlit's own execution
    model is synchronous."""
    loop = asyncio.new_event_loop()
    try:
        agen = stream_events(query, session_id)
        while True:
            try:
                line = loop.run_until_complete(agen.__anext__())
            except StopAsyncIteration:
                break
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            if event["type"] == "content":
                yield event["content"]
            elif event["type"] == "error":
                yield f"\n\n⚠️ {event['message']}"
    finally:
        loop.close()


if prompt := st.chat_input("Ask about company policy..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(sync_stream_chat(prompt, st.session_state.session_id))
        except Exception as e:
            answer = f"Something went wrong: {e}"
            st.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
