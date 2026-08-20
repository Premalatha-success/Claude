# 📄 Document-Based RAG Chatbot

A fully open-source, locally-run chatbot that answers questions strictly
based on documents you upload (PDF, DOCX, TXT). Built with a
Retrieval-Augmented Generation (RAG) architecture and a Streamlit UI.

**100% open source — no paid APIs, no API keys, no data leaving your machine.**

## How it works (architecture)

```
Upload (PDF/DOCX/TXT)
        │
        ▼
 document_loader.py   → extracts raw text per format
        │
        ▼
 text_splitter.py     → splits text into overlapping chunks
        │
        ▼
 embeddings.py         → sentence-transformers (all-MiniLM-L6-v2)
        │
        ▼
 vector_store.py       → FAISS index (stored locally on disk)
        │
        ▼
   [ User asks a question in the Streamlit chat ]
        │
        ▼
 rag_pipeline.py       → retrieves top-k relevant chunks
        │
        ▼
 llm.py (Transformers)  → generates an answer grounded ONLY in
                          the retrieved context, running fully
                          in-process (no external server)
        │
        ▼
      Streamlit UI displays the answer + source excerpts
```

## Tech stack (all open source)

| Component        | Library / Tool                              |
|-------------------|----------------------------------------------|
| UI                | Streamlit                                     |
| Orchestration     | LangChain                                     |
| Embeddings        | sentence-transformers (`all-MiniLM-L6-v2`)    |
| Vector store      | FAISS (`faiss-cpu`)                           |
| LLM               | HuggingFace Transformers (e.g. Qwen2.5-1.5B-Instruct, Phi-3-mini, Gemma) |
| PDF parsing       | pypdf                                         |
| DOCX parsing      | docx2txt                                      |

## Project structure

```
rag_chatbot/
├── app.py                   # Streamlit entry point (UI + chat loop)
├── src/
│   ├── __init__.py
│   ├── config.py             # All settings: paths, models, prompt, chunk size
│   ├── document_loader.py    # PDF / DOCX / TXT text extraction
│   ├── text_splitter.py      # Chunking logic
│   ├── embeddings.py         # Embedding model wrapper (cached)
│   ├── vector_store.py       # FAISS build / save / load / search
│   ├── llm.py                 # Local Transformers LLM wrapper (cached)
│   ├── rag_pipeline.py       # Retrieve -> prompt -> generate
│   └── ingestion.py          # Glue: files -> chunks -> vector store
├── data/uploads/              # Uploaded files land here (gitignored)
├── vectorstore/               # Persisted FAISS index (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

Each module has a single responsibility, so you can swap any piece
(e.g. a different embedding model, a different vector database, or a
different LLM backend) without touching the rest of the app.

---

## Setup instructions (VS Code + local machine)

### 1. Prerequisites

- **Python 3.10+** installed
- **VS Code** with the Python extension installed
- No other software or servers to install — the LLM runs in the same
  Python process as Streamlit, via HuggingFace Transformers.

### 2. Open the project in VS Code

```bash
cd rag_chatbot
code .
```

### 3. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

In VS Code, select this `venv` as the Python interpreter
(`Ctrl+Shift+P` → "Python: Select Interpreter").

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This installs Streamlit, LangChain, FAISS, and PyTorch/Transformers.
On CPU-only machines, PyTorch will install the CPU build automatically.

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will open the app automatically at `http://localhost:8501`.

**First run note:** the first time you process a document or ask a
question, the app downloads the embedding model (~90MB) and the
language model (~3GB for the default `Qwen2.5-1.5B-Instruct`) from
Hugging Face. This happens once — everything is cached locally under
`~/.cache/huggingface` afterward, and future runs start instantly.

---

## Using the app

1. In the sidebar, upload one or more `.pdf`, `.docx`, or `.txt` files.
2. Click **Process** — this extracts, chunks, embeds, and indexes the
   documents into a local FAISS vector store (persisted to
   `vectorstore/` so it survives app restarts).
3. Ask questions in the chat box. Answers are generated **only** from
   the retrieved document content — if the answer isn't in your
   documents, the assistant will say so instead of guessing.
4. Expand **"View sources"** under any answer to see which document
   chunks were used.
5. Use **Clear all** in the sidebar to wipe uploaded files, the index,
   and chat history and start fresh.

## Configuration

All tunable settings live in `src/config.py`:

- `CHUNK_SIZE` / `CHUNK_OVERLAP` — control chunking granularity
- `EMBEDDING_MODEL_NAME` — swap to any sentence-transformers model
- `LLM_MODEL_NAME` — change which local model is used for generation
  (or set the `LLM_MODEL_NAME` environment variable). Any ungated
  causal LM on the Hugging Face Hub works, e.g.
  `microsoft/Phi-3-mini-4k-instruct` or `google/gemma-2-2b-it`
- `LLM_DEVICE` — `"auto"` (default), `"cpu"`, or `"cuda"` if you have a
  GPU (or set the `LLM_DEVICE` environment variable)
- `LLM_MAX_NEW_TOKENS` — max length of generated answers
- `TOP_K_RESULTS` — how many chunks are retrieved per question
- `SYSTEM_PROMPT` — the grounding prompt that enforces "answer only
  from context"

## Troubleshooting

- **First question is slow / seems to hang** — the LLM (a few GB) is
  downloading and loading into memory on first use; watch the terminal
  for download progress. Subsequent questions are much faster.
- **Out of memory / process killed** — the default model
  (`Qwen2.5-1.5B-Instruct`) needs roughly 4-6GB of RAM on CPU. If your
  machine is constrained, try a smaller model such as
  `Qwen/Qwen2.5-0.5B-Instruct` by setting `LLM_MODEL_NAME` in
  `src/config.py` or as an environment variable.
- **Answers are slow to generate on CPU** — this is expected without a
  GPU; reduce `LLM_MAX_NEW_TOKENS` in `src/config.py` for shorter,
  faster responses, or set `LLM_DEVICE="cuda"` if you have a
  CUDA-capable GPU with PyTorch's GPU build installed.
- **Large PDFs are slow to process** — this is expected on CPU; reduce
  `CHUNK_SIZE` or use a smaller embedding model if needed.
- **Answers seem off-topic** — increase `TOP_K_RESULTS` in
  `src/config.py`, or check that the document actually contains the
  relevant information.

## Notes on "open source only"

Every component in this stack is open source and runs on your own
hardware:
- Streamlit (Apache 2.0)
- LangChain (MIT)
- sentence-transformers models (Apache 2.0)
- FAISS (MIT)
- HuggingFace Transformers (Apache 2.0) and the open instruct models it
  loads (Qwen, Phi-3, Gemma, etc.), each under their own open licenses

No OpenAI, Anthropic, Ollama, or any other external API or server is
used or required — the entire pipeline runs inside the single Python
process started by `streamlit run app.py`.
