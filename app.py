"""
Streamlit UI for the document-based RAG chatbot.

Run with:
    streamlit run app.py
"""

import shutil
from pathlib import Path

import streamlit as st

from src.config import UPLOAD_DIR, VECTORSTORE_DIR, SUPPORTED_EXTENSIONS
from src.ingestion import ingest_files
from src.vector_store import load_vector_store
from src.rag_pipeline import answer_question

st.set_page_config(page_title="Document RAG Chatbot", page_icon="📄", layout="wide")

# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = load_vector_store()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": ..., "content": ..., "sources": [...]}

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# ---------------------------------------------------------------------
# Sidebar: upload & manage documents
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Document Manager")
    st.caption("Upload PDF, DOCX, or TXT files, then click Process.")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)
    process_clicked = col1.button("⚙️ Process", use_container_width=True)
    clear_clicked = col2.button("🗑️ Clear all", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one file first.")
        else:
            with st.spinner("Reading, chunking, and indexing documents..."):
                saved_paths = []
                for uploaded_file in uploaded_files:
                    ext = Path(uploaded_file.name).suffix.lower()
                    if ext not in SUPPORTED_EXTENSIONS:
                        st.error(f"Skipped unsupported file: {uploaded_file.name}")
                        continue
                    dest_path = UPLOAD_DIR / uploaded_file.name
                    with open(dest_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    saved_paths.append(dest_path)

                try:
                    st.session_state.vector_store = ingest_files(
                        saved_paths, existing_store=st.session_state.vector_store
                    )
                    st.session_state.processed_files.extend(
                        [p.name for p in saved_paths]
                    )
                    st.success(f"Processed {len(saved_paths)} file(s) successfully.")
                except Exception as exc:
                    st.error(f"Failed to process documents: {exc}")

    if clear_clicked:
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        st.session_state.processed_files = []
        if UPLOAD_DIR.exists():
            shutil.rmtree(UPLOAD_DIR)
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        if VECTORSTORE_DIR.exists():
            shutil.rmtree(VECTORSTORE_DIR)
            VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
        st.success("Cleared all documents, index, and chat history.")

    st.divider()
    if st.session_state.processed_files:
        st.subheader("Indexed files")
        for name in st.session_state.processed_files:
            st.markdown(f"- {name}")
    else:
        st.caption("No documents indexed yet.")

    st.divider()
    st.caption(
        "This app runs fully open-source and locally: "
        "sentence-transformers for embeddings, FAISS for retrieval, "
        "and a HuggingFace Transformers model for generation. "
        "No paid APIs, no external servers."
    )


# ---------------------------------------------------------------------
# Main area: chat interface
# ---------------------------------------------------------------------
st.title("📄 Document-Based RAG Chatbot")
st.caption("Ask questions and get answers grounded strictly in your uploaded documents.")

if st.session_state.vector_store is None:
    st.info("Upload and process at least one document from the sidebar to start chatting.")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View sources"):
                for src in message["sources"]:
                    st.markdown(f"**{src.metadata.get('source', 'unknown')}**")
                    st.text(src.page_content[:500] + ("..." if len(src.page_content) > 500 else ""))

user_question = st.chat_input("Ask a question about your documents...")

if user_question:
    if st.session_state.vector_store is None:
        st.warning("Please upload and process documents before asking a question.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = answer_question(st.session_state.vector_store, user_question)
                    st.markdown(result.answer)
                    if result.sources:
                        with st.expander("View sources"):
                            for src in result.sources:
                                st.markdown(f"**{src.metadata.get('source', 'unknown')}**")
                                st.text(
                                    src.page_content[:500]
                                    + ("..." if len(src.page_content) > 500 else "")
                                )
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": result.answer,
                            "sources": result.sources,
                        }
                    )
                except Exception as exc:
                    error_msg = (
                        f"Something went wrong while generating the answer: {exc}\n\n"
                        "If this is the first time the app has run, it may still be "
                        "downloading the language model from Hugging Face - check the "
                        "terminal for progress and try again once it finishes."
                    )
                    st.error(error_msg)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": error_msg}
                    )
