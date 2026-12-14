from app.config import MIN_SCORE
from app.chat.demo import make_retriever

print("MIN_SCORE =", MIN_SCORE)
r = make_retriever("hybrid").retriever

questions = [
    "هل agentic ai تراك ينفع للطلبة؟",
    "فين مقر المعهد في قنا؟",   # بدّليها بسؤال المقر اللي فشل معاكي بالظبط
]

for q in questions:
    print("\n" + "=" * 70)
    print("Q:", q)
    resp = r.retrieve(q, top_k=8)
    print("filters:", resp.query.filters.to_vector_store_kwargs())
    print("status:", resp.result_status, "| max_dense:", resp.max_dense_score)
    for h in resp.hits:
        print(f"dense_rank={h.dense_rank} sparse_rank={h.sparse_rank} "
              f"dense_score={h.dense_score} | {h.section_type} | {h.title} | "
              f"aud={h.metadata.get('audience_type')}")