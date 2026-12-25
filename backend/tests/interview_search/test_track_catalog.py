from __future__ import annotations

from pathlib import Path
import tempfile

from app.assistant.interview import extract_interview_params
from app.interview_search.config import InterviewSearchConfig
from app.interview_search.models import InterviewQuestionResult, SourceAttribution
from app.interview_search.providers.base import ExtractedPage, ExtractionResult, SearchHit
from app.interview_search.query_builder import (
    allocate_dual_path_queries,
    build_common_search_queries,
    load_catalog_programs,
    resolve_program,
)
from app.interview_search.ranker import diversify_by_domain
from app.interview_search.service import InterviewSearchService
from app.interview_search.store import InterviewExperienceStore
from app.interview_search.track_catalog import (
    DEFAULT_CHUNKS_PATH,
    build_track_catalog,
    load_chunk_track_catalog,
)


def test_catalog_extracts_all_programs_and_tracks_from_chunks():
    catalog = build_track_catalog(DEFAULT_CHUNKS_PATH)

    assert DEFAULT_CHUNKS_PATH.is_file()
    assert len(catalog.tracks) == 137
    assert len({t.official_name for t in catalog.tracks}) == 127

    expected_counts = {
        "hireready": 23,
        "creativa": 20,
        "career-launch": 3,
        "upskilling": 58,
        "eta": 6,
        "erp": 1,
        "summer-training": 26,
    }
    for pid, count in expected_counts.items():
        assert len(catalog.tracks_for_program(pid)) == count, f"Mismatch for {pid}"

    # Shared tracks across programs are detected accurately.
    shared = catalog.shared_track_names()
    assert len(shared) == 10
    assert shared["UI/UX Design"] == ("dey-creativa", "nti-summer-training")
    assert shared["Machine Learning"] == ("dey-upskilling-evening", "nti-summer-training")

    # Unrelated terms are never falsely classified as official NTI tracks.
    assert catalog.resolve_track("Quantum Basket Weaving") is None
    assert catalog.resolve_track("Cooking Pasta") is None


def test_every_extracted_track_resolves_and_generates_common_search_queries():
    catalog = load_chunk_track_catalog()
    programs = load_catalog_programs()

    resolved_count = 0
    common_ok_count = 0
    for entry in catalog.tracks:
        assert entry.program_id in programs, f"Unmapped program_id for {entry.official_name}"
        prog_name = programs[entry.program_id].canonical_name

        # 1. Exact official name resolution
        res = resolve_program(prog_name, track_name=entry.official_name)
        assert res.ok, f"Failed to resolve program {prog_name}"
        assert res.resolved_track_entry is not None
        assert res.resolved_track_entry.official_name == entry.official_name
        resolved_count += 1

        # 2. Path B Common Search query generation (100% coverage)
        common_qs = build_common_search_queries(res, max_queries=2)
        assert len(common_qs) >= 1, f"Empty Common queries for {prog_name} / {entry.official_name}"
        common_ok_count += 1

    assert resolved_count == len(catalog.tracks) == 137
    assert common_ok_count == len(catalog.tracks) == 137


def test_track_aliases_whitespace_case_and_program_scoping():
    # Case & extra whitespace normalization
    res1 = resolve_program("HireReady", track_name="  agentic   ai  ")
    assert res1.ok
    assert res1.normalized_track == "Agentic AI Developer"

    res2 = resolve_program("HireReady", track_name="AIOps")
    assert res2.ok
    assert res2.normalized_track == "AIOps Engineer"

    res3 = resolve_program("HireReady", track_name="SAP ERP")
    assert res3.ok
    assert res3.normalized_track == "SAP ERP: Business Processes and Applications (FICO Module)"

    # Ambiguous shared track scoped cleanly to each requested program
    res_cr = resolve_program("Creativa", track_name="UI/UX Design")
    assert res_cr.ok and res_cr.resolved_track_entry is not None
    assert res_cr.resolved_track_entry.initiative_id == "dey-creativa"

    res_st = resolve_program("Summer Training", track_name="UI/UX Design")
    assert res_st.ok and res_st.resolved_track_entry is not None
    assert res_st.resolved_track_entry.initiative_id == "nti-summer-training"

    # Unknown track still returns [] for Path B (no hallucinated mapping)
    res_unknown = resolve_program("HireReady", track_name="Quantum Basket Weaving")
    assert res_unknown.ok
    assert res_unknown.resolved_track_entry is None
    assert build_common_search_queries(res_unknown, max_queries=2) == []

    # Broad Arabic aliases remain supported
    res_ar = resolve_program("HireReady", track_name="الذكاء الاصطناعي")
    assert res_ar.ok
    assert len(build_common_search_queries(res_ar, max_queries=2)) == 2


def test_agentic_ai_regression_case_end_to_end_mocked():
    # 1. Free-text extraction from user message
    prog, track, itype = extract_interview_params(
        "عايز أسئلة مقابلة NTI لبرنامج HireReady، تراك Agentic AI Technical"
    )
    assert prog == "NTI HireReady"
    assert track == "Agentic AI Developer"
    assert itype == "technical"

    # 2. Resolution & budget allocation (preserves 4 actual + 2 common = 6)
    res = resolve_program("HireReady", track_name="Agentic AI", interview_type="technical")
    assert res.ok
    assert res.normalized_track == "Agentic AI Developer"
    actual_qs, common_qs = allocate_dual_path_queries(res, max_queries=6)
    assert len(actual_qs) == 4
    assert len(common_qs) == 2
    assert any("Agentic AI Developer" in q for q in common_qs)

    # 3. Mocked Tavily end-to-end service run (0 Actual -> falls back to Path B Common)
    class _MockTavily:
        name = "mock"

        def __init__(self) -> None:
            self.queries: list[str] = []

        def search(self, query: str, **kwargs) -> list[SearchHit]:
            self.queries.append(query)
            if "common Agentic AI Developer" in query:
                return [
                    SearchHit(
                        url="https://example.com/agentic-ai-interview-questions",
                        title="Top Agentic AI Developer Interview Questions",
                        content="Common Agentic AI Developer technical interview questions.",
                        score=0.9,
                        query=query,
                    )
                ]
            return []

        def extract(self, urls, **kwargs) -> ExtractionResult:
            return ExtractionResult(
                pages={
                    u: ExtractedPage(
                        url=u,
                        raw_content=(
                            "# Common Agentic AI Developer Technical Interview Questions\n\n"
                            "Below are frequently asked Agentic AI Developer technical interview questions:\n\n"
                            "1. How do tool-calling agents decide between multiple tools in an Agentic AI workflow?\n"
                            "2. How do you prevent infinite loops and hallucinations in multi-agent Agentic AI systems?\n"
                        ),
                        success=True,
                    )
                    for u in urls
                }
            )

    mock_provider = _MockTavily()
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test_interview.sqlite"
        cfg = InterviewSearchConfig(tavily_api_key="test-key", db_path=str(db_path))
        store = InterviewExperienceStore(db_path)
        svc = InterviewSearchService(config=cfg, provider=mock_provider, store=store)
        try:
            resp = svc.search_interview_experiences(
                program_name="HireReady",
                track_name="Agentic AI",
                interview_type="technical",
                language="ar",
            )
            assert resp.status == "success"
            assert resp.track == "Agentic AI Developer"
            assert len(resp.common_interview_questions) >= 2
            assert all(q.question_type == "common_interview_question" for q in resp.common_interview_questions)
            assert any("Agentic AI Developer" in q for q in mock_provider.queries)
        finally:
            store.close()


def test_diversify_by_domain_round_robins_sources_and_preserves_verification_tiers():
    def _item(q: str, domain: str, *, verified: bool = True) -> InterviewQuestionResult:
        return InterviewQuestionResult(
            question=q,
            original_question_text=q,
            normalized_question=q.lower(),
            question_type="common_interview_question",
            evidence_level="program_related_evidence",
            first_seen_at="2026-12-25T00:00:00Z",
            last_verified_at="2026-12-25T00:00:00Z",
            verification_status="verified" if verified else "snippet_only",
            source=SourceAttribution(
                url=f"https://{domain}/q",
                domain=domain,
                platform=domain,
                evidence_excerpt=q,
                page_verified=verified,
                verification_status="verified" if verified else "snippet_only",
            ),
        )

    # 5 verified from site A, 2 verified from site B, 2 verified from site C, 1 snippet-only from site D
    pool = [
        *[_item(f"A{i}", "verticalinstitute.com", verified=True) for i in range(1, 6)],
        *[_item(f"B{i}", "futurense.com", verified=True) for i in range(1, 3)],
        *[_item(f"C{i}", "linkedin.com", verified=True) for i in range(1, 3)],
        _item("D1", "reddit.com", verified=False),
    ]

    picked = diversify_by_domain(pool, 6)
    domains = [x.source.domain for x in picked]
    # Round-robin across the 3 verified domains: A1, B1, C1, A2, B2, C2 (never all from A!)
    assert domains == [
        "verticalinstitute.com",
        "futurense.com",
        "linkedin.com",
        "verticalinstitute.com",
        "futurense.com",
        "linkedin.com",
    ]
    # Snippet-only site D is NOT promoted ahead of verified items
    assert "reddit.com" not in domains

    # Single-domain pool still returns all items up to limit
    single = diversify_by_domain(pool[:5], 4)
    assert len(single) == 4
