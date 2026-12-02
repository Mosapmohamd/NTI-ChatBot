from app.chat.rag_pipeline import RagPipeline
from app.contract import RetrievedChunk

URL = "https://www.nti.sci.eg/a.html"


class R:
    def retrieve(self, q, top_k=5):
        return [RetrievedChunk(text="t", url=URL, title="T", score=0.9)]


def test_answer_with_trace_returns_response_and_the_chunks_the_model_saw():
    resp, chunks = RagPipeline(R(), lambda m: "ok [1]").answer_with_trace("q", "en")
    assert not resp.refused and [c.url for c in chunks] == [URL]
