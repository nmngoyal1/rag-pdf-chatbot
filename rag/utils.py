import os, re, hashlib
from typing import List, Tuple
import fitz  # PyMuPDF

def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:12]

def extract_text_per_page(pdf_path: str):
    out = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text", sort=True) or ""
            out.append((i+1, text))
    return out

def clean_text(s: str) -> str:
    s = s.replace('\x00', ' ').replace('\u200b', ' ')
    s = re.sub(r'[ \t]+', ' ', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()

def paragraph_split(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if not parts:
        parts = [p.strip() for p in text.split('\n') if p.strip()]
    return parts

def chunk_paragraphs(paragraphs: List[str], chunk_size: int = 1100, chunk_overlap: int = 180) -> List[str]:
    chunks = []
    cur, cur_len = [], 0
    for p in paragraphs:
        if cur_len + len(p) + 1 <= chunk_size:
            cur.append(p); cur_len += len(p) + 1
        else:
            if cur:
                joined = "\n\n".join(cur)
                chunks.append(joined)
                tail = joined[-chunk_overlap:]
                cur = [tail, p] if tail else [p]
                cur_len = len("\n\n".join(cur))
            else:
                chunks.append(p[:chunk_size])
                tail = p[:chunk_size][-chunk_overlap:]
                cur = [tail, p[chunk_size:]] if tail else [p[chunk_size:]]
                cur_len = len("\n\n".join(cur))
    if cur:
        chunks.append("\n\n".join(cur))
    return [c.strip() for c in chunks if c.strip()]

def make_chunk_id(file_hash: str, page_num: int, idx_in_page: int) -> str:
    return f"{file_hash}-{page_num}-{idx_in_page}"
