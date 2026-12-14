'''

import faulthandler; faulthandler.enable()
import os
os.environ["EMBEDDING_DEVICE"] = "cpu"

print("1 embedder", flush=True)
from app.retrieval.embedding import get_embedder
e = get_embedder()
print("loaded", flush=True)
v = e.embed_query("test")
print("embed ok", len(v), flush=True)

print("2 qdrant", flush=True)
from qdrant_client import QdrantClient
c = QdrantClient(url="http://localhost:6333")
print(c.get_collections(), flush=True)
'''
from app.chat.demo import make_retriever
from app.chat.llm import OllamaLLM
from app.chat.generator import build_messages
from app.config import MIN_SCORE, LLM_MODEL

q = "فين مقر المعهد في قنا؟"
chunks = make_retriever("hybrid").retrieve(q, 5)
print("LLM_MODEL =", LLM_MODEL)
for c in chunks:
    print(round(c.score, 3), c.score >= MIN_SCORE, c.title, len(c.text))

usable = [c for c in chunks if c.score >= MIN_SCORE]
reply = OllamaLLM()(build_messages(q, usable, "ar"))
print("\nRAW REPLY:\n", repr(reply))