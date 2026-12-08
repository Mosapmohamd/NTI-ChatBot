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
