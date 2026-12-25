"""Comprehensive tests for the centralized Shared Program Resolver and its 4 consumers:
- Personalization Tool (backend/app/assistant/personalization.py)
- Complaints Tool (backend/app/chat/complaint.py + backend/app/chat/intent.py)
- Interview Tool (backend/app/interview_search/query_builder.py + backend/app/assistant/interview.py)
- Session Memory (shared component: backend/app/assistant/memory.py)

Also verifies strict RAG isolation (RAG does NOT import or depend on program_resolver.py).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.assistant.interview import extract_interview_params
from app.assistant.memory import (
    _match_program,
    empty_structured_memory,
    rewrite_contextual_query,
    update_structured_state,
)
from app.assistant.personalization import (
    PersonalizationService,
    RecommendationCandidate,
    detect_requested_program,
)
from app.catalog.loader import load_programs
from app.catalog.program_resolver import (
    PROGRAM_TO_INITIATIVE_ID,
    load_program_definitions,
    resolve_program,
)
from app.chat.complaint import program_named
from app.chat.intent import find_program
from app.contract import ChatRequest
from app.interview_search.query_builder import resolve_program as interview_resolve_program


# ---- A. Shared Resolver Tests: All 13 Official Programs ----

def test_all_13_official_programs_loaded_with_distinct_ids() -> None:
    defs = load_program_definitions()
    assert len(defs) == 13
    expected_ids = set(PROGRAM_TO_INITIATIVE_ID.keys())
    assert set(defs.keys()) == expected_ids
    # Distinct programs sharing an initiative_id must remain distinct program_ids
    assert defs["diploma-engineering"].program_id != defs["diploma-professional"].program_id
    assert defs["diploma-engineering"].initiative_id == "nti-postgraduate-diploma"
    assert defs["diploma-professional"].initiative_id == "nti-postgraduate-diploma"


def test_all_13_programs_resolve_across_arabic_english_and_realistic_queries() -> None:
    cases: list[tuple[str, str, str]] = [
        # (query, expected_program_id, expected_initiative_id)
        ("HireReady", "hireready", "dey-hireready"),
        ("عايز اعرف كورسات هاير ريدى", "hireready", "dey-hireready"),
        ("ايه التركات المتاحة في هايرريدي؟", "hireready", "dey-hireready"),
        ("شروط التقديم في هاير-ريدي", "hireready", "dey-hireready"),
        ("بهاير ريدي فيه دعم مالي؟", "hireready", "dey-hireready"),
        ("هير ريدي للخريجين؟", "hireready", "dey-hireready"),
        ("Creativa", "creativa", "dey-creativa"),
        ("شروط التقديم بكرياتيفا", "creativa", "dey-creativa"),
        ("عايز تفاصيل كرياتيڤا", "creativa", "dey-creativa"),
        ("كرياتيفـا", "creativa", "dey-creativa"),
        ("مراكز إبداع مصر الرقمية", "creativa", "dey-creativa"),
        ("Career Launch", "career-launch", "dey-career-launch"),
        ("شروط كارير لانش للخريجين", "career-launch", "dey-career-launch"),
        ("مواعيد كرير لانش", "career-launch", "dey-career-launch"),
        ("كاريرلانش", "career-launch", "dey-career-launch"),
        ("Upskilling", "upskilling", "dey-upskilling-evening"),
        ("ايه كورسات ابسكيلينج؟", "upskilling", "dey-upskilling-evening"),
        ("أب سكيلنج للطلاب؟", "upskilling", "dey-upskilling-evening"),
        ("التدريب المسائي في المعهد", "upskilling", "dey-upskilling-evening"),
        ("ايه برامج التدريب الصيفي؟", "summer-training", "nti-summer-training"),
        ("للتدريب الصيفي شروط ايه؟", "summer-training", "nti-summer-training"),
        ("سمر تريننج لطلاب تانية؟", "summer-training", "nti-summer-training"),
        ("Huawei ETA", "eta", "nti-huawei-eta"),
        ("أكاديمية هواوي في NTI", "eta", "nti-huawei-eta"),
        ("ايتا للمواهب المصرية", "eta", "nti-huawei-eta"),
        ("Wazeefa-Tech", "wazeefa-tech", "wazeefa-tech"),
        ("مبادرة وظيفه تك", "wazeefa-tech", "wazeefa-tech"),
        ("وظيفةتك", "wazeefa-tech", "wazeefa-tech"),
        ("ProGIG", "progig", "nti-progig"),
        ("مبادرة بروجيج لتمويل اللابتوب", "progig", "nti-progig"),
        ("برو جيج", "progig", "nti-progig"),
        ("4-Month Diploma", "diploma-engineering", "nti-postgraduate-diploma"),
        ("دبلومة ال 4 شهور", "diploma-engineering", "nti-postgraduate-diploma"),
        ("الدبلومة الهندسية في المعهد", "diploma-engineering", "nti-postgraduate-diploma"),
        ("9-Month Diploma", "diploma-professional", "nti-postgraduate-diploma"),
        ("دبلومه 9 شهور", "diploma-professional", "nti-postgraduate-diploma"),
        ("الدبلومة المهنية", "diploma-professional", "nti-postgraduate-diploma"),
        ("International Academies", "international-academies", "nti-international-academies"),
        ("الأكاديميات الدولية في NTI", "international-academies", "nti-international-academies"),
        ("Specialized Courses", "specialized-courses", "nti-specialized-courses"),
        ("الكورسات المتخصصة في المعهد", "specialized-courses", "nti-specialized-courses"),
        ("Odoo ERP", "erp", "nti-erp-courses"),
        ("كورسات اودو في المعهد", "erp", "nti-erp-courses"),
    ]
    for query, exp_pid, exp_init in cases:
        res = resolve_program(query)
        assert res.status == "resolved", f"Expected resolved for {query!r}, got {res}"
        assert res.program_id == exp_pid, f"Query {query!r}: expected {exp_pid}, got {res.program_id}"
        assert res.initiative_id == exp_init, f"Query {query!r}: expected {exp_init}, got {res.initiative_id}"
        assert res.matched_alias
        assert res.match_method in ("exact", "normalized", "compact")


def test_ambiguous_umbrellas_multiple_mentions_and_unknown_inputs() -> None:
    # Ambiguous umbrellas
    for amb in ("DEY", "شباب مصر الرقمية", "ايه المنح المتاحة في الدبلومة؟", "diploma"):
        res = resolve_program(amb)
        assert res.status == "ambiguous", f"Expected ambiguous for {amb!r}, got {res}"
        assert len(res.candidates) >= 2

    # Multiple explicit programs
    multi = resolve_program("الفرق بين كرياتيفا وابسكيلينج")
    assert multi.status == "multiple"
    assert {m.program_id for m in multi.matches} == {"creativa", "upskilling"}

    # Unknown / cross-program / negative inputs
    for neg in (
        "Google internship",
        "Coursera Python course",
        "إيه هي منح المعهد؟",
        "مقرات المعهد في القاهرة",
        "التراك ده موجود في أي منحة؟",
    ):
        res = resolve_program(neg)
        assert res.status == "none", f"Expected none for {neg!r}, got {res}"


# ---- B. Cross-Component Consistency Tests ----

def test_cross_component_consistency_across_tools_and_shared_memory() -> None:
    programs = load_programs()
    samples = [
        ("عايز اعرف كورسات هاير ريدى", "hireready", "HireReady"),
        ("شروط التقديم بكرياتيفا", "creativa", "Creativa"),
        ("مشكلة في ابسكيلينج", "upskilling", "Upskilling"),
        ("سمر تريننج", "summer-training", "Summer Training"),
        ("وظيفه تك", "wazeefa-tech", "Wazeefa-Tech"),
    ]
    for query, exp_pid, exp_short in samples:
        # 1. Personalization Tool
        p_match = detect_requested_program(query)
        assert p_match is not None and p_match.program_id == exp_pid

        # 2. Complaints Tool (+ intent.find_program)
        c_prog = program_named(query, programs)
        assert c_prog is not None and c_prog.id == exp_pid
        f_prog = find_program(query, programs)
        assert f_prog is not None and f_prog.id == exp_pid

        # 3. Interview Tool
        iv_prog_str, _, _ = extract_interview_params(query)
        assert iv_prog_str is not None
        iv_res = interview_resolve_program(iv_prog_str)
        assert iv_res.ok and iv_res.program_id == exp_pid

        # 4. Session Memory (shared component)
        assert _match_program(query) == exp_short

    # Ambiguous inputs must NOT silently select a child program in any consumer
    for amb in ("DEY", "الدبلومة"):
        assert detect_requested_program(amb) is None
        assert program_named(amb, programs) is None
        mem_val = _match_program(amb)
        assert mem_val in (None, "DEY")  # Never silently guesses a child program
        iv_res = interview_resolve_program(amb)
        assert not iv_res.ok and iv_res.resolution_status == "ambiguous_program"


# ---- C. Memory Regression Tests ----

def test_memory_preserves_switches_and_isolates_cross_program_and_ambiguous() -> None:
    state = empty_structured_memory()
    # Arabic variant resolves cleanly
    state = update_structured_state(state, "عايز أعرف تفاصيل هاير ريدى لتراك Agentic AI")
    assert state["current_program"] == "HireReady"
    assert state["current_track"] == "Agentic AI Developer"

    # Explicit program switch in Arabic variant updates program & clears stale track
    state = update_structured_state(state, "طيب كلمني عن كرياتيڤا")
    assert state["current_program"] == "Creativa"
    assert state["current_track"] is None

    # Ambiguous umbrella must NOT overwrite active program or invent one on fresh state
    fresh = update_structured_state(empty_structured_memory(), "ايه المنح المتاحة في الدبلومة؟")
    assert fresh["current_program"] is None

    # Cross-program query does not force Creativa
    def fake_llm(_msgs: list[dict[str, str]]) -> str:
        return "REWRITE: هل تراك NLP موجود في أي من برامج المعهد؟"

    rw = rewrite_contextual_query(
        "التراك ده موجود في أي منحة؟",
        lang="ar",
        structured_state={**state, "current_track": "Natural Language Processing (NLP)"},
        rolling_summary="",
        recent_messages=[{"role": "user", "content": "كرياتيڤا"}],
        rewrite_llm=fake_llm,
    )
    assert "Creativa" not in rw.query


# ---- D. Tool-Specific Regression Tests ----

def test_personalization_scopes_to_arabic_named_program_when_candidates_match() -> None:
    class _FakeRanker:
        def candidates(self, _profile, _msg):
            return [
                RecommendationCandidate(
                    id="c1",
                    name="UI/UX Design",
                    initiative="Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
                    url="https://www.nti.sci.eg/dey/creativa.html",
                    status="open",
                    score=0.90,
                ),
                RecommendationCandidate(
                    id="c2",
                    name="Agentic AI Developer",
                    initiative="Digital Egypt Youth (DEY) – HireReady",
                    url="https://www.nti.sci.eg/dey/HireReady.html",
                    status="open",
                    score=0.80,
                ),
            ]

    class _StubLLM:
        def complete(self, *_args, **_kwargs) -> str:
            return "{}"

    svc = PersonalizationService(llm=_StubLLM(), ranker=_FakeRanker())  # type: ignore[arg-type]
    req = ChatRequest(
        session_id="p-test-1",
        message="أنا خريج حاسبات وعندي خبرة Python وعايز أقدم في هاير ريدى",
        lang="ar",
    )
    resp = svc.handle(req)
    assert not resp.refused
    assert "Agentic AI Developer" in resp.answer
    assert "UI/UX Design" not in resp.answer


def test_interview_keeps_track_detection_independent() -> None:
    prog, track, itype = extract_interview_params("عايز أسئلة مقابلة هاير ريدى لتراك Agentic AI تقني")
    assert prog == "NTI HireReady"
    assert track == "Agentic AI Developer"
    assert itype == "technical"


# ---- E. Strict RAG Isolation Verification ----

def test_generic_and_unrelated_queries_do_not_false_match_programs() -> None:
    """Negative regression tests proving generic/unrelated queries never resolve to a program."""
    # Generic training, design, job, and course questions must return status="none"
    for generic in (
        "هل فيه تدريب في المعهد؟",
        "عايز تدريب في مجال البرمجة",
        "كرياتيف ديزاين",
        "كريتيف",
        "عايز وظيفة بعد التخرج",
        "كورسات تصميم",
    ):
        res = resolve_program(generic)
        assert res.status == "none", f"Generic query {generic!r} falsely resolved to {res}"
        assert res.program_id is None
        # Session Memory must also never set current_program on generic training/design queries
        mem_state = update_structured_state(empty_structured_memory(), generic)
        assert mem_state["current_program"] is None, (
            f"Memory falsely set current_program={mem_state['current_program']!r} for {generic!r}"
        )

    # Ambiguous diploma duration ("5 شهور" is neither 4-Month nor 9-Month) must stay ambiguous
    amb_dip = resolve_program("هل فيه دبلومة 5 شهور؟")
    assert amb_dip.status == "ambiguous", f"Expected ambiguous for 5-month diploma, got {amb_dip}"
    assert amb_dip.program_id is None
    assert {c.program_id for c in amb_dip.candidates} == {
        "diploma-engineering",
        "diploma-professional",
    }


def test_no_fuzzy_matching_remains_in_program_resolver() -> None:
    src = (Path(__file__).resolve().parents[1] / "app" / "catalog" / "program_resolver.py").read_text(
        encoding="utf-8"
    )
    assert "SequenceMatcher" not in src
    assert "_fuzzy_match_fallback" not in src
    assert "allow_fuzzy" not in src


def test_rag_pipeline_does_not_import_shared_program_resolver() -> None:
    retrieval_dir = Path(__file__).resolve().parents[1] / "app" / "retrieval"
    for py_file in retrieval_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "program_resolver" not in src, f"RAG module {py_file.name} must NOT import program_resolver!"
