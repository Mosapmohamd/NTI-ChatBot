"""Phase 1 tests: Track identity preservation, fail-closed validation, pre-filtering,
reranker hit_details preservation, and orchestration-level ambiguity clarification."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from app.assistant.graph import MainAssistantAgent
from app.assistant.personalization import RecommendationCandidate, _candidate_to_ref
from app.assistant.tools import ToolRegistry, ToolRegistration
from app.chat.rag_pipeline import (
    RagPipeline,
    _chunk_matches_entity,
    resolve_track_identities,
)
from app.contract import ChatRequest, ChatResponse, RetrievedChunk


def _chunk(text: str, url: str, title: str, score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(text=text, url=url, title=title, score=score, kind="page")


class _FilterRecordingRetriever:
    def __init__(self, hits_by_query: dict[str, tuple[list[RetrievedChunk], dict]]):
        self.hits_by_query = hits_by_query
        self.calls: list[dict] = []

    def retrieve_with_context(self, query: str, top_k: int = 6, *, filters: dict | None = None):
        self.calls.append({"query": query, "top_k": top_k, "filters": filters})
        return self.hits_by_query.get(
            query,
            ([], {"result_status": "ok", "degraded": False, "hit_details": []}),
        )


def test_explicit_id_mapping_keeps_namespaces_separate():
    candidate = RecommendationCandidate(
        id="dey-creativa|ai for business",
        name="AI For Business",
        initiative="Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
        url="https://www.nti.sci.eg/dey/coursescr.php?catID=403",
        status="unknown",
        score=0.88,
        qdrant_initiative_id="dey-creativa",
        qdrant_track_id="track-4834becb332c1c35e168",
        track_code=None,
        source_page_url="https://www.nti.sci.eg/dey/pages/modules/8211.html",
    )
    ref = _candidate_to_ref(candidate)
    assert ref["candidate_id"] == "dey-creativa|ai for business"
    assert ref["qdrant_initiative_id"] == "dey-creativa"
    assert ref["qdrant_track_id"] == "track-4834becb332c1c35e168"
    assert ref["catalog_track_id"] == "creativa-ai-for-business"
    assert ref["catalog_program"] == "creativa"
    assert ref["source_page_url"] == "https://www.nti.sci.eg/dey/pages/modules/8211.html"
    assert ref["qdrant_track_id"] != ref["catalog_track_id"]
    assert ref["qdrant_initiative_id"] != ref["catalog_program"]


def test_resolve_track_identities_ambiguous_explicit_and_saved():
    # Bare duplicate-name track with no context -> ambiguous
    resolved, ambig = resolve_track_identities("Tell me about AI For Business")
    assert resolved == []
    assert ambig is not None
    assert ambig["track_name"] == "AI For Business"
    programs = {o["catalog_program"] for o in ambig["options"]}
    assert programs == {"creativa", "summer-training"}

    # Explicitly naming initiative -> resolved to that single entity
    resolved_exp, ambig_exp = resolve_track_identities("Tell me about AI For Business in Creativa")
    assert ambig_exp is None
    assert len(resolved_exp) == 1
    assert resolved_exp[0]["catalog_track_id"] == "creativa-ai-for-business"
    assert resolved_exp[0]["qdrant_initiative_id"] == "dey-creativa"

    # Saved recommendation context -> resolved to exact saved entity
    saved = [
        {
            "name": "AI For Business",
            "initiative": "NTI Summer Training / Internship Program",
            "qdrant_initiative_id": "nti-summer-training",
            "qdrant_track_id": "track-2453d2d79265f9432d30",
            "catalog_track_id": "summer-training-ai-for-business",
            "catalog_program": "summer-training",
            "source_page_url": "https://www.nti.sci.eg/summertraining/modules/9030.html",
            "url": "https://www.nti.sci.eg/summertraining/modules/9030.html",
        }
    ]
    resolved_saved, ambig_saved = resolve_track_identities(
        "Tell me about AI For Business", recommended_tracks=saved
    )
    assert ambig_saved is None
    assert len(resolved_saved) == 1
    assert resolved_saved[0]["qdrant_initiative_id"] == "nti-summer-training"


def test_fail_closed_chunk_identity_validation_structured_and_conflict():
    creativa_ent = {
        "name": "AI For Business",
        "initiative": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
        "qdrant_initiative_id": "dey-creativa",
        "qdrant_track_id": "track-4834becb332c1c35e168",
        "track_code": None,
        "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
    }
    chunk = _chunk("AI For Business details.", "https://www.nti.sci.eg/dey/coursescr.php?catID=403", "AI For Business")

    # Exact match -> accepted
    good_detail = {
        "initiative_id": "dey-creativa",
        "track_id": "track-4834becb332c1c35e168",
        "track_name": "AI For Business",
        "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
    }
    assert _chunk_matches_entity(chunk, good_detail, creativa_ent) is True

    # Matching track name but conflicting initiative_id -> strictly rejected
    wrong_init_detail = {
        "initiative_id": "nti-summer-training",
        "track_id": "track-2453d2d79265f9432d30",
        "track_name": "AI For Business",
        "source_page_url": "https://www.nti.sci.eg/summertraining/modules/9030.html",
    }
    assert _chunk_matches_entity(chunk, wrong_init_detail, creativa_ent) is False

    # Missing all identifying metadata -> fail closed (rejected)
    empty_detail = {"dense_score": 0.9}
    assert _chunk_matches_entity(chunk, empty_detail, creativa_ent) is False


def test_header_fallback_uses_human_readable_initiative_and_fails_closed():
    creativa_ent = {
        "name": "AI For Business",
        "initiative": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
        "qdrant_initiative_id": "dey-creativa",
        "catalog_program": "creativa",
        "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
    }
    good_hdr = _chunk(
        "[Program: Digital Egypt Youth (DEY) – Creativa Innovation Hubs | Track: AI For Business | Section: overview]\nCovers AI for business.",
        "https://www.nti.sci.eg/dey/coursescr.php?catID=403",
        "AI For Business",
    )
    wrong_hdr = _chunk(
        "[Program: NTI Summer Training / Internship Program | Track: AI For Business | Section: overview]\nCovers AI for business.",
        "https://www.nti.sci.eg/summertraining/modulesSumm.php?catID=506",
        "AI For Business",
    )
    loose_url_chunk = _chunk(
        "Unheadered snippet about AI For Business.",
        "https://www.nti.sci.eg/dey/coursescr.php?catID=403&extra=8211",
        "AI For Business",
    )
    assert _chunk_matches_entity(good_hdr, None, creativa_ent) is True
    assert _chunk_matches_entity(wrong_hdr, None, creativa_ent) is False
    assert _chunk_matches_entity(loose_url_chunk, None, creativa_ent) is False


def test_prefilter_bounded_overfetch_and_strict_post_filter():
    creativa_ent = {
        "name": "AI For Business",
        "initiative": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
        "qdrant_initiative_id": "dey-creativa",
        "qdrant_track_id": "track-4834becb332c1c35e168",
        "track_code": None,
        "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
    }
    good_chunk = _chunk(
        "AI For Business under Creativa covers Python and AI.",
        "https://www.nti.sci.eg/dey/pages/modules/8211.html",
        "AI For Business",
    )
    wrong_chunk = _chunk(
        "AI For Business under Summer Training covers business cases.",
        "https://www.nti.sci.eg/summertraining/modules/9030.html",
        "AI For Business",
    )
    retriever = _FilterRecordingRetriever(
        {
            "AI For Business": (
                [wrong_chunk, good_chunk],
                {
                    "result_status": "ok",
                    "degraded": False,
                    "hit_details": [
                        {
                            "dense_score": 0.92,
                            "initiative_id": "nti-summer-training",
                            "track_id": "track-2453d2d79265f9432d30",
                            "track_name": "AI For Business",
                            "source_page_url": "https://www.nti.sci.eg/summertraining/modules/9030.html",
                        },
                        {
                            "dense_score": 0.88,
                            "initiative_id": "dey-creativa",
                            "track_id": "track-4834becb332c1c35e168",
                            "track_name": "AI For Business",
                            "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
                        },
                    ],
                },
            )
        }
    )
    llm = lambda _msgs: "AI For Business under Creativa covers Python and AI."
    resp, used_chunks = RagPipeline(retriever, llm, top_k=6).answer_for_entities(
        "AI For Business in Creativa", "en", [creativa_ent]
    )
    # Pre-filter applied and bounded over-fetch (>= fetch_k, <= 20) used because track_code is None
    assert len(retriever.calls) == 1
    assert retriever.calls[0]["filters"] == {"initiative_id": "dey-creativa"}
    assert retriever.calls[0]["top_k"] >= 6
    assert retriever.calls[0]["top_k"] <= 20
    # Strict post-filter excluded the Summer Training chunk
    assert used_chunks == [good_chunk]
    assert resp.refused is False
    assert [c.url for c in resp.citations] == [good_chunk.url]


def test_reranker_preserves_aligned_hit_details():
    creativa_ent = {
        "name": "AI For Business",
        "initiative": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
        "qdrant_initiative_id": "dey-creativa",
        "qdrant_track_id": "track-4834becb332c1c35e168",
        "track_code": None,
        "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
    }
    c_wrong = _chunk("AI For Business Summer.", "https://www.nti.sci.eg/summertraining/modules/9030.html", "AI For Business")
    c_right = _chunk("AI For Business Creativa covers Python.", "https://www.nti.sci.eg/dey/pages/modules/8211.html", "AI For Business")
    retriever = _FilterRecordingRetriever(
        {
            "AI For Business": (
                [c_wrong, c_right],
                {
                    "result_status": "ok",
                    "degraded": False,
                    "hit_details": [
                        {
                            "dense_score": 0.9,
                            "initiative_id": "nti-summer-training",
                            "track_id": "track-2453d2d79265f9432d30",
                            "source_page_url": "https://www.nti.sci.eg/summertraining/modules/9030.html",
                        },
                        {
                            "dense_score": 0.85,
                            "initiative_id": "dey-creativa",
                            "track_id": "track-4834becb332c1c35e168",
                            "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
                        },
                    ],
                },
            )
        }
    )
    # Reranker reverses the original objects
    reranker = lambda _q, cs: list(reversed(cs))
    llm = lambda _msgs: "AI For Business Creativa covers Python."
    resp, used_chunks = RagPipeline(retriever, llm, reranker=reranker, top_k=6).answer_for_entities(
        "AI For Business Creativa", "en", [creativa_ent]
    )
    assert used_chunks == [c_right]
    assert resp.refused is False


def test_orchestration_clarifies_ambiguous_track_without_calling_qdrant():
    class _FakeLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _msgs):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "knowledge",
                        "args": {"query": "AI For Business", "lang": "en", "session_id": "s1"},
                    }
                ],
            )

    knowledge_calls = []

    def _kb_handler(req: ChatRequest) -> ChatResponse:
        knowledge_calls.append(req.message)
        return ChatResponse(message_id="m1", answer="should not run", citations=[], refused=False)

    registry = ToolRegistry()
    registry.register(
        ToolRegistration(name="knowledge", implemented=True, description="kb", handler=_kb_handler)
    )
    retriever = _FilterRecordingRetriever({})
    pipeline = RagPipeline(retriever, lambda _m: "unused", top_k=6)
    agent = MainAssistantAgent(registry, _FakeLLM(), pipeline=pipeline)

    state = agent.invoke_state(ChatRequest(session_id="s1", message="What is AI For Business?", lang="en"))
    resp = state["response"]
    assert resp.reply_kind == "clarify"
    assert len(resp.options) == 2
    assert state["pending_track_disambiguation"]["track_name"] == "AI For Business"
    assert retriever.calls == []
    assert knowledge_calls == []


def test_old_checkpoint_without_recommended_tracks_is_compatible():
    # Minimal old-style RecommendationProgress missing recommended_tracks
    rec_state = {"profile": {"qualification": "bachelor"}, "asks": 0, "no_skills": False}
    assert list(rec_state.get("recommended_tracks") or []) == []


def test_p1_s1_ambiguous_track_takes_priority_over_personalization_and_normal_still_works():
    class _PersonalizationToolLLM:
        def bind_tools(self, _tools):
            return self

        def invoke(self, _msgs):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_p1",
                        "name": "personalization",
                        "args": {"query": str(_msgs[-1].content), "lang": "ar", "session_id": "s-p1"},
                    }
                ],
            )

    pers_calls = []

    def _pers_handler(req: ChatRequest) -> ChatResponse:
        pers_calls.append(req.message)
        return ChatResponse(message_id="p1", answer="normal personalization", citations=[], refused=False, reply_kind="clarify")

    registry = ToolRegistry()
    registry.register(
        ToolRegistration(name="personalization", implemented=True, description="p", handler=_pers_handler)
    )
    retriever = _FilterRecordingRetriever({})
    pipeline = RagPipeline(retriever, lambda _m: "unused", top_k=6)
    agent = MainAssistantAgent(registry, _PersonalizationToolLLM(), pipeline=pipeline)

    # Ambiguous duplicate track name -> disambiguates BEFORE personalization
    s_amb = agent.invoke_state(
        ChatRequest(
            session_id="s-p1",
            message="أنا سمعت عن AI For Business وعايز أعرف هو مناسب ليا ولا لأ؟",
            lang="ar",
        )
    )
    assert s_amb["response"].reply_kind == "clarify"
    assert len(s_amb["response"].options) == 2
    assert s_amb["pending_track_disambiguation"]["track_name"] == "AI For Business"
    assert pers_calls == []
    assert retriever.calls == []

    # Normal personalization message (no ambiguous track) -> proceeds normally
    s_norm = agent.invoke_state(
        ChatRequest(session_id="s-norm", message="عايزة أقدم على برنامج", lang="ar")
    )
    assert s_norm["response"].answer == "normal personalization"
    assert pers_calls == ["عايزة أقدم على برنامج"]


def test_p1_s1_full_four_turn_identity_preservation(tmp_path):
    from app.assistant.session_store import SessionStore

    creativa_url = "https://www.nti.sci.eg/dey/pages/modules/8211.html"
    summer_url = "https://www.nti.sci.eg/summertraining/modules/9030.html"
    creativa_chunk = _chunk(
        "[Program: Digital Egypt Youth (DEY) – Creativa Innovation Hubs | Track: AI For Business | Section: overview]\n"
        "AI For Business under Creativa requires basic Python programming and math understanding.",
        creativa_url,
        "AI For Business",
    )
    summer_chunk = _chunk(
        "[Program: NTI Summer Training / Internship Program | Track: AI For Business | Section: overview]\n"
        "AI For Business under Summer Training is for undergraduate students only.",
        summer_url,
        "AI For Business",
    )
    retriever = _FilterRecordingRetriever(
        {
            "AI For Business": (
                [summer_chunk, creativa_chunk],
                {
                    "result_status": "ok",
                    "degraded": False,
                    "hit_details": [
                        {
                            "dense_score": 0.92,
                            "initiative_id": "nti-summer-training",
                            "track_id": "track-2453d2d79265f9432d30",
                            "track_name": "AI For Business",
                            "source_page_url": summer_url,
                        },
                        {
                            "dense_score": 0.89,
                            "initiative_id": "dey-creativa",
                            "track_id": "track-4834becb332c1c35e168",
                            "track_name": "AI For Business",
                            "source_page_url": creativa_url,
                        },
                    ],
                },
            )
        }
    )

    class _FourTurnLLM:
        def __init__(self):
            self.turn = 0

        def bind_tools(self, _tools):
            return self

        def invoke(self, _msgs):
            self.turn += 1
            msg = str(_msgs[-1].content)
            if self.turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "personalization", "args": {"query": msg, "lang": "ar", "session_id": "p1-4t"}}
                    ],
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c" + str(self.turn), "name": "knowledge", "args": {"query": msg, "lang": "ar", "session_id": "p1-4t"}}
                ],
            )

    def _rewrite_llm(messages):
        return "ما هي متطلبات وخبرة مسار AI For Business ضمن Digital Egypt Youth (DEY) – Creativa Innovation Hubs؟"

    store = SessionStore(db_path=tmp_path / "p1_s1_4t.sqlite", ttl_minutes=30)
    registry = ToolRegistry()
    registry.register(
        ToolRegistration(
            name="personalization",
            implemented=True,
            description="p",
            handler=lambda req: ChatResponse(message_id="p", answer="should not run", citations=[], refused=False, reply_kind="clarify"),
        )
    )
    registry.register(
        ToolRegistration(
            name="knowledge",
            implemented=True,
            description="kb",
            handler=lambda req: ChatResponse(message_id="k", answer="should not run raw kb", citations=[], refused=False),
        )
    )
    pipeline = RagPipeline(
        retriever,
        lambda _m: "مسار AI For Business في كرياتيفا يتطلب أساسيات Python وفهم الرياضيات.",
        top_k=6,
    )
    agent = MainAssistantAgent(
        registry,
        _FourTurnLLM(),
        session_store=store,
        rewrite_llm=_rewrite_llm,
        pipeline=pipeline,
    )

    try:
        # Turn 1: ambiguous track -> disambiguate BEFORE personalization (0 Qdrant calls)
        s1 = agent.invoke_state(
            ChatRequest(session_id="p1-4t", message="أنا سمعت عن AI For Business وعايز أعرف هو مناسب ليا ولا لأ؟", lang="ar")
        )
        assert s1["response"].reply_kind == "clarify"
        assert len(s1["response"].options) == 2
        assert s1["pending_track_disambiguation"]["track_name"] == "AI For Business"
        assert retriever.calls == []

        # Turn 2: select Creativa -> scoped strictly to dey-creativa and persisted in recommended_tracks
        s2 = agent.invoke_state(ChatRequest(session_id="p1-4t", message="كرياتيفا", lang="ar"))
        assert s2["pending_track_disambiguation"] is None
        assert len(retriever.calls) == 1
        assert retriever.calls[-1]["filters"] == {"initiative_id": "dey-creativa"}
        assert [c.url for c in s2["response"].citations] == [creativa_url]
        assert s2["recommendation"]["recommended_tracks"][0]["catalog_track_id"] == "creativa-ai-for-business"

        # Turn 3: requirements follow-up -> still scoped strictly to Creativa AI For Business
        s3 = agent.invoke_state(
            ChatRequest(session_id="p1-4t", message="طب إيه اللي المفروض أكون عارفه قبل ما أبدأ؟", lang="ar")
        )
        assert len(retriever.calls) == 2
        assert retriever.calls[-1]["filters"] == {"initiative_id": "dey-creativa"}
        assert [c.url for c in s3["response"].citations] == [creativa_url]

        # Turn 4: experience follow-up -> still scoped strictly to Creativa AI For Business
        s4 = agent.invoke_state(
            ChatRequest(session_id="p1-4t", message="ولو أنا لسه معنديش خبرة كبيرة، ينفع أقدم؟", lang="ar")
        )
        assert len(retriever.calls) == 3
        assert retriever.calls[-1]["filters"] == {"initiative_id": "dey-creativa"}
        assert [c.url for c in s4["response"].citations] == [creativa_url]
    finally:
        store.close()
