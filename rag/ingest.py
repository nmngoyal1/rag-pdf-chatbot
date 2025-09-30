import os, argparse
from dataclasses import dataclass
from typing import List, Dict, Any
from tqdm import tqdm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from .utils import extract_text_per_page, paragraph_split, chunk_paragraphs, clean_text, file_sha1, make_chunk_id
from .store import get_chroma, get_or_create_collection, add_embeddings

load_dotenv()

@dataclass
class IngestStats:
    files: int = 0
    pages: int = 0
    chunks: int = 0

def process_pdf(pdf_path: str, chunk_size=1100, chunk_overlap=180):
    file_hash = file_sha1(pdf_path)
    for page_num, raw in extract_text_per_page(pdf_path):
        text = clean_text(raw)
        if not text:
            continue
        chunks = chunk_paragraphs(paragraph_split(text), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, ch in enumerate(chunks):
            meta = {"source": pdf_path, "page": page_num, "chunk_index": idx, "file_hash": file_hash}
            id_ = make_chunk_id(file_hash, page_num, idx)
            yield id_, ch, meta

def main(data_dir: str, collection: str, persist_path: str, chunk_size: int, chunk_overlap: int, batch_size: int):
    os.makedirs(persist_path, exist_ok=True)
    client = get_chroma(persist_path)
    col = get_or_create_collection(client, collection)
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    stats = IngestStats()
    pdf_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]
    stats.files = len(pdf_files)

    ids, docs, metas = [], [], []
    for pdf in tqdm(pdf_files, desc="PDF files"):
        for id_, ch, meta in process_pdf(pdf, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            ids.append(id_); docs.append(ch); metas.append(meta)
            stats.chunks += 1
            if len(docs) >= batch_size:
                embs = embedder.encode(docs, show_progress_bar=False, batch_size=64, normalize_embeddings=True).tolist()
                add_embeddings(col, ids, docs, metas, embs)
                ids, docs, metas = [], [], []

    if docs:
        embs = embedder.encode(docs, show_progress_bar=False, batch_size=64, normalize_embeddings=True).tolist()
        add_embeddings(col, ids, docs, metas, embs)

    print(f"Ingest complete: files={stats.files}, chunks={stats.chunks}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="./data")
    ap.add_argument("--collection", type=str, default=os.getenv("CHROMA_COLLECTION","pdf-knowledge"))
    ap.add_argument("--persist", type=str, default=os.getenv("CHROMA_PERSIST","./vectorstore"))
    ap.add_argument("--chunk-size", type=int, default=1100)
    ap.add_argument("--chunk-overlap", type=int, default=180)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()
    main(args.data, args.collection, args.persist, args.chunk_size, args.chunk_overlap, args.batch)
