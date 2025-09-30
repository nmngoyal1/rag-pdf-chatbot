import os
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
_client = OpenAI()
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are a precise assistant that answers using ONLY the provided context.
If the answer is not found in the context, say you don't know.
Cite page numbers and source filenames when possible. Be concise."""

def answer_with_context(question: str, context_chunks: List[Dict], model: str = None) -> str:
    model = model or DEFAULT_MODEL
    ctx = []
    for i, ch in enumerate(context_chunks, 1):
        meta = ch.get("metadata", {})
        src = meta.get("source", "unknown")
        page = meta.get("page", "?")
        ctx.append(f"[{i}] (p.{page} — {os.path.basename(src)})\n{ch.get('text','')}\n")
    context_block = "\n\n".join(ctx)
    messages = [
        {"role":"system","content": SYSTEM_PROMPT},
        {"role":"user","content": f"Question: {question}\n\nContext:\n{context_block}"}
    ]
    resp = _client.chat.completions.create(model=model, messages=messages, temperature=0.2)
    return resp.choices[0].message.content.strip()
