"""
Step 7: The Streamlit interface.
Run with:  streamlit run app.py
"""
import os
import streamlit as st

from agent import run_agent, DEFAULT_SYSTEM_PROMPT
from rag.document_loader import load_docx
from rag.chunking import chunk_blocks
from tools import store

st.set_page_config(page_title="UniGuide – Academic Advisor", page_icon="🎓")


def new_conversation():
    """The conversation is a list of messages with roles: system, user, assistant."""
    st.session_state.messages = [{"role": "system", "content": st.session_state.system_prompt}]


# ---------- First run: create the session variables ----------
if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
if "messages" not in st.session_state:
    new_conversation()

# ================= SIDEBAR =================
with st.sidebar:
    st.header("⚙️ Settings")
    st.button("🆕 New Conversation", on_click=new_conversation, width="stretch")

    st.text_area("System prompt", key="system_prompt", height=250)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    max_tokens = st.number_input("Max output tokens", 128, 8192, 1024, 128)

    st.divider()
    st.header("📄 Knowledge Base")
    uploaded = st.file_uploader("Upload a university document (DOCX)", type=["docx"])

    if uploaded is not None:
        already_loaded = {c["source"] for c in store.chunks}
        if uploaded.name in already_loaded:
            st.info(f"'{uploaded.name}' is already in the knowledge base.")
        else:
            with st.spinner("Extracting, chunking and embedding..."):
                blocks = load_docx(uploaded)                     # 1-2. upload + extract
                chunks = chunk_blocks(blocks, uploaded.name)     # 3-4. chunk + metadata
                # give new chunks ids that continue after the existing ones
                for i, c in enumerate(chunks):
                    c["id"] = len(store.chunks) + i
                store.add_chunks(chunks)                         # 5-6. embed + store
                store.save()
            st.success(f"Added {len(chunks)} chunks from '{uploaded.name}'.")

    sources = sorted({c["source"] for c in store.chunks})
    st.caption(f"Chunks stored: {len(store.chunks)}")
    for s in sources:
        st.caption(f"• {s}")

    if st.button("🗑️ Clear knowledge base", width="stretch"):
        store.clear()
        if os.path.exists("data/index.json"):
            os.remove("data/index.json")
        st.rerun()

# Keep the system message in sync with the sidebar text
st.session_state.messages[0]["content"] = st.session_state.system_prompt

# ================= CHAT =================
st.title("🎓 UniGuide")
st.caption("Emma – Academic Advisor at Northstar University")

if store.is_empty():
    st.warning("No document in the knowledge base yet. Upload the student guide from the sidebar.")


def show_details(msg):
    """Show the tools used and the sources under an assistant message."""
    if msg.get("sources"):
        st.markdown("**Sources:** " + " | ".join(f"{doc} – {sec}" for doc, sec in msg["sources"]))
    if msg.get("tool_calls"):
        with st.expander("🔧 Tools used"):
            for t in msg["tool_calls"]:
                st.markdown(f"**{t['name']}** `{t['args']}`")
                st.json(t["result"], expanded=False)


# Show the history (the system message is not shown)
for msg in st.session_state.messages[1:]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_details(msg)

# New student message
if prompt := st.chat_input("Ask Emma about courses, policies or your GPA..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Emma is thinking..."):
            try:
                out = run_agent(
                    st.session_state.messages,
                    system_prompt=st.session_state.system_prompt,
                    temperature=temperature,
                    max_tokens=int(max_tokens),
                )
            except Exception as e:
                out = {"answer": f"⚠️ Error: {e}", "tool_calls": [], "sources": []}

        reply = {"role": "assistant", "content": out["answer"],
                 "tool_calls": out["tool_calls"], "sources": out["sources"]}
        st.markdown(reply["content"])
        show_details(reply)
    st.session_state.messages.append(reply)