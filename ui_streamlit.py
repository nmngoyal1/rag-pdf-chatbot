import os, requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📄", layout="wide")
st.title("📄 RAG PDF Chatbot")

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")

with st.sidebar:
    st.header("Ingest PDFs")
    uploaded = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True)
    if uploaded and st.button("Save to ./data"):
        os.makedirs("data", exist_ok=True)
        for f in uploaded:
            path = os.path.join("data", f.name)
            with open(path, "wb") as out:
                out.write(f.read())
        st.success(f"Saved {len(uploaded)} file(s) to ./data")
        st.toast("Run ingestion: python -m rag.ingest --data ./data")

st.subheader("Chat")
q = st.chat_input("Ask a question about your PDFs...")
if q:
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving & answering..."):
            try:
                r = requests.post(f"{BACKEND}/chat", json={"query": q, "top_k": 6, "rerank": True}, timeout=120)
                r.raise_for_status()
                payload = r.json()
                st.markdown(payload["answer"])
                with st.expander("Show retrieved contexts"):
                    for i, c in enumerate(payload.get("contexts", []), 1):
                        meta = c["metadata"]
                        st.markdown(f"**{i}. {os.path.basename(meta.get('source','?'))} — p.{meta.get('page','?')}**")
                        st.code((c["text"] or "")[:1500] + ("..." if len(c["text"]) > 1500 else ""))
            except Exception as e:
                st.error(f"Error: {e}")
