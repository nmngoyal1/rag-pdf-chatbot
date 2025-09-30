from typing import List, Dict, Any
import chromadb

def get_chroma(persist_path: str):
    client = chromadb.PersistentClient(path=persist_path)
    return client

def get_or_create_collection(client, name: str):
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

def add_embeddings(collection, ids: List[str], documents: List[str], metadatas: List[Dict[str, Any]], embeddings: List[List[float]]):
    if ids:
        try:
            collection.delete(ids=ids)
        except Exception:
            pass
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

def query(collection, query_embeddings, n_results=6, include=["documents","metadatas","distances","embeddings"]):
    return collection.query(query_embeddings=query_embeddings, n_results=n_results, include=include)
