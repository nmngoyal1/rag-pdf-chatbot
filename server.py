import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from rag.store import get_chroma, get_or_create_collection, query
from rag.llm import answer_with_context

load_dotenv()

PERSIST = os.getenv("CHROMA_PERSIST", "./vectorstore")
COLLECTION = os.getenv("CHROMA_COLLECTION", "pdf-knowledge")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
embedder = SentenceTransformer(MODEL_NAME)

app = FastAPI(title="RAG PDF Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = get_chroma(PERSIST)
collection = get_or_create_collection(client, COLLECTION)

class ChatRequest(BaseModel):
    query: str
    top_k: int = 6
    rerank: bool = True

@app.post("/chat")
def chat(req: ChatRequest):
    q_emb = embedder.encode([req.query], normalize_embeddings=True).tolist()
    res = query(collection, query_embeddings=q_emb, n_results=req.top_k)
    raw = []
    for i in range(len(res["ids"][0])):
        raw.append({
            "id": res["ids"][0][i],
            "text": res["documents"][0][i],
            "metadata": res["metadatas"][0][i],
            "distance": res["distances"][0][i],
        })
    if req.rerank and raw:
        corpus = [r["text"] for r in raw]
        bm25 = BM25Okapi([c.split() for c in corpus])
        scores = bm25.get_scores(req.query.split())
        order = np.argsort(scores)[::-1]
        raw = [raw[i] for i in order]
    answer = answer_with_context(req.query, raw[:min(len(raw), req.top_k)])
    return {"answer": answer, "contexts": raw}

@app.get("/health")
def health():
    return {"ok": True}
