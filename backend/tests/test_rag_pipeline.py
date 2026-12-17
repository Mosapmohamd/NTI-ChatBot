from app.chat.rag_pipeline import RagPipeline
from app.contract import RetrievedChunk

URL = "https://www.nti.sci.eg/dey/HireReady.html"


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks, self.args = chunks, None

    def retrieve(self, query, top_k=5):
        self.args = (query, top_k)
        return self.chunks[:top_k]


def mk(score, text="t"):
    return RetrievedChunk(text=text, url=URL, title="T", score=score)


def test_pipeline_retrieves_then_generates_with_citations():
    ret = FakeRetriever([mk(0.9)])
    p = RagPipeline(ret, lambda m: "answer [1]", top_k=3)
    r = p.answer("question", "en")
    assert ret.args == ("question", 3)
    assert not r.refused and r.citations[0].url == URL


def test_reranker_output_is_what_the_model_sees():
    seen = []
    ret = FakeRetriever([mk(0.9, "FIRST"), mk(0.8, "SECOND")])
    rerank = lambda q, chunks: list(reversed(chunks))
    llm = lambda m: (seen.append(m), "ok [1]")[1]
    RagPipeline(ret, llm, reranker=rerank).answer("q", "en")
    prompt = " ".join(x["content"] for x in seen[0])
    assert prompt.index("SECOND") < prompt.index("FIRST")


def test_empty_retrieval_refuses_without_llm():
    called = []
    r = RagPipeline(FakeRetriever([]), lambda m: called.append(1)).answer("q", "en")
    assert r.refused and not called


def test_pipeline_handles_greetings_without_calling_retriever_or_llm():
    class FailRetriever:
        def retrieve(self, q, k):
            raise AssertionError("retriever should not be called for greetings")

    called = []
    r_ar = RagPipeline(FailRetriever(), lambda m: called.append(1)).answer("سلام يا عم", "ar")
    r_en = RagPipeline(FailRetriever(), lambda m: called.append(1)).answer("How are u", "en")
    assert not r_ar.refused and not r_ar.citations and not called
    assert not r_en.refused and not r_en.citations and not called


class _ContextRetriever:
    def __init__(self, chunks, context):
        self.chunks = chunks
        self.context = context

    def retrieve_with_context(self, query, top_k=5):
        return self.chunks[:top_k], dict(self.context)


def test_pipeline_handles_needs_clarification_without_refusal():
    called = []
    retriever = _ContextRetriever(
        [],
        {"result_status": "needs_clarification", "degraded": False, "hit_details": []},
    )
    r = RagPipeline(retriever, lambda m: called.append(1)).answer("طب والسن؟", "ar")
    assert not r.refused
    assert not r.citations
    assert not called


def test_pipeline_handles_degraded_empty_distinct_from_not_found():
    called = []
    retriever = _ContextRetriever(
        [],
        {"result_status": "degraded_empty", "degraded": True, "hit_details": []},
    )
    r = RagPipeline(retriever, lambda m: called.append(1)).answer("Where is NTI?", "en")
    assert r.refused
    assert not called
    assert "not found in the available official sources" not in r.answer.lower()


def test_pipeline_separates_rrf_dense_and_bm25_score_semantics():
    # 1. Hybrid RRF hit with small RRF fusion_score=0.032 and strong dense_score=0.62 must pass.
    hybrid_chunk = RetrievedChunk(
        text="NTI Nasr City campus is at 5 Mahmoud El Miligui Street, 6th district.",
        url=URL,
        title="NTI Contact and Locations",
        score=0.032,
        kind="page",
    )
    r_rrf = RagPipeline(
        _ContextRetriever(
            [hybrid_chunk],
            {
                "result_status": "ok",
                "degraded": False,
                "hit_details": [
                    {
                        "dense_score": 0.62,
                        "sparse_score": 4.5,
                        "sparse_rank": 1,
                        "fusion_score": 0.032,
                        "retrieval_method": "hybrid",
                    }
                ],
            },
        ),
        lambda m: "NTI Nasr City campus is at 5 Mahmoud El Miligui Street [1].",
    ).answer("Where is NTI Nasr City?", "en")
    assert not r_rrf.refused and r_rrf.citations

    # 2. Weak dense-only hit below MIN_SCORE without lexical overlap must refuse without LLM call.
    called = []
    weak_chunk = RetrievedChunk(
        text="NTI Career Launch initiative helps graduates enter ICT.",
        url=URL,
        title="DEY",
        score=0.25,
        kind="page",
    )
    r_weak = RagPipeline(
        _ContextRetriever(
            [weak_chunk],
            {
                "result_status": "ok",
                "degraded": False,
                "hit_details": [
                    {
                        "dense_score": 0.25,
                        "sparse_score": 0.0,
                        "sparse_rank": None,
                        "fusion_score": 0.25,
                        "retrieval_method": "dense",
                    }
                ],
            },
        ),
        lambda m: called.append(1) or "Answer [1].",
    ).answer("Where is Hurghada branch?", "en")
    assert r_weak.refused and not called

    # 3. BM25 top-rank exact track code / lexical hit passes even if dense_score < 0.35.
    bm25_chunk = RetrievedChunk(
        text="[Program: ETA | Track: Embedded | Code: W005]\nTrack W005 runs for 4 months.",
        url=URL,
        title="ETA W005",
        score=0.31,
        kind="page",
    )
    r_bm25 = RagPipeline(
        _ContextRetriever(
            [bm25_chunk],
            {
                "result_status": "ok",
                "degraded": False,
                "hit_details": [
                    {
                        "dense_score": 0.31,
                        "sparse_score": 9.8,
                        "sparse_rank": 1,
                        "fusion_score": 0.016,
                        "retrieval_method": "sparse",
                    }
                ],
            },
        ),
        lambda m: "Track W005 runs for 4 months [1].",
    ).answer("W005 duration?", "en")
    assert not r_bm25.refused and r_bm25.citations
