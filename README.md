# RAG PDF Chatbot — VS Code Ready (Windows friendly)

This starter ingests **10k+ PDF pages**, indexes with **Chroma**, and serves a chatbot via **FastAPI** + **Streamlit**. Comes with **.vscode** configs for one-click debug.

## Quick Start (VS Code on Windows)

1) **Open folder in VS Code** → File ▸ Open Folder…
2) **Terminal ▸ Run Task…** → **Install requirements** (creates `.venv` and installs deps).
3) Put PDFs in **`data/`**.
4) **Terminal ▸ Run Task…** → **Ingest PDFs**.
5) **Run**:
   - Press **F5** → select **Debug FastAPI (uvicorn)**.
   - Press **F5** again → select **Debug Streamlit UI**.
6) Open Streamlit at http://localhost:8501 and ask questions.

> If you prefer the shell:
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m rag.ingest --data ./data
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
streamlit run ui_streamlit.py
```

## Notes
- Uses PyMuPDF for text extraction. For scanned PDFs, add OCR (Tesseract) if needed.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (fast, 384-dim).
- Optional BM25 re-rank improves precision after vector retrieval.
