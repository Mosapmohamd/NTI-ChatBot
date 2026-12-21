"""Generalized regression tests for the four Link Validation Audit root-cause fixes."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from app.chat.generator import generate_answer
from app.chat.hybrid_adapter import (
    _effective_apply_url,
    _header,
    _to_retrieved_chunk,
    load_canonical_initiative_apply_urls,
)
from app.contract import RetrievedChunk
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.retriever import RetrievalHit, _apply_intent_preference


# ===========================================================================
# Issue 1: Initiative-Level Registration URLs (Data-Driven & Ambiguity-Safe)
# ===========================================================================


def test_canonical_initiative_apply_urls_loaded_from_chunks_data():
    mapping = load_canonical_initiative_apply_urls()
    # Audit cases
    assert mapping["dey-hireready"] == "https://www.nti.sci.eg/dey/modReg4m.php"
    assert mapping["dey-creativa"] == "https://www.nti.sci.eg/dey/modRegcr.php"
    # Additional unseen initiatives from the same dataset
    assert mapping["dey-career-launch"] == "https://www.nti.sci.eg/dey/modReg6m.php"
    assert mapping["dey-upskilling-evening"] == "https://www.nti.sci.eg/dey/modRegev.php"
    assert mapping["nti-huawei-eta"] == "https://www.nti.sci.eg/eta/modReghu.php"
    assert mapping["nti-erp-courses"] == "https://www.nti.sci.eg/erp/modRegERP.php"


def test_initiative_apply_url_propagates_to_initiative_chunks_and_preserves_track_urls():
    # Initiative FAQ/terms chunk (apply_url=None) inherits its initiative's canonical apply_url
    init_hit = SimpleNamespace(
        initiative="Digital Egypt Youth (DEY) – HireReady",
        initiative_id="dey-hireready",
        track_name=None,
        section_type="faq",
        track_code=None,
        registration_status=None,
        apply_url=None,
        scraped_at="2026-12-01",
        metadata={},
        text="To apply, submit required documents on the electronic platform.",
        url="https://www.nti.sci.eg/dey/HireReady.html",
        title="Digital Egypt Youth (DEY) – HireReady",
        kind="faq",
        dense_score=0.72,
        sparse_rank=1,
        adjacent_chunks=(),
    )
    chunk = _to_retrieved_chunk(init_hit)
    assert "Apply: https://www.nti.sci.eg/dey/modReg4m.php" in chunk.text

    # Unseen initiative (Huawei ETA) also receives its canonical apply_url
    eta_hit = SimpleNamespace(
        initiative="NTI–Huawei Egyptian Talents Academy (ETA)",
        initiative_id="nti-huawei-eta",
        track_name=None,
        section_type="overview",
        track_code=None,
        registration_status=None,
        apply_url=None,
        scraped_at="2026-12-01",
        metadata={},
    )
    assert "Apply: https://www.nti.sci.eg/eta/modReghu.php" in _header(eta_hit)

    # Specific track with its own apply_url is NEVER overridden
    track_hit = SimpleNamespace(
        initiative="Custom Program",
        initiative_id="dey-hireready",
        apply_url="https://www.nti.sci.eg/dey/customTrackReg.php",
    )
    assert _effective_apply_url(track_hit) == "https://www.nti.sci.eg/dey/customTrackReg.php"


def test_ambiguous_multi_url_initiative_does_not_pick_arbitrary_apply_url():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "mixed_apply.jsonl"
        records = [
            {"initiative_id": "init-unique", "record_type": "track", "apply_url": "https://www.nti.sci.eg/regA.php"},
            {"initiative_id": "init-unique", "record_type": "track", "apply_url": "https://www.nti.sci.eg/regA.php"},
            {"initiative_id": "init-ambig", "record_type": "track", "apply_url": "https://www.nti.sci.eg/reg1.php"},
            {"initiative_id": "init-ambig", "record_type": "track", "apply_url": "https://www.nti.sci.eg/reg2.php"},
            {"initiative_id": "init-ambig", "record_type": "initiative", "apply_url": None},
        ]
        p.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
        mapping = load_canonical_initiative_apply_urls(str(p))

        assert mapping == {"init-unique": "https://www.nti.sci.eg/regA.php"}
        assert "init-ambig" not in mapping

        ambig_hit = SimpleNamespace(initiative_id="init-ambig", apply_url=None)
        assert _effective_apply_url(ambig_hit, initiative_apply_urls=mapping) is None


def test_generator_returns_initiative_registration_url_from_header():
    creativa_chunk = RetrievedChunk(
        text=(
            "[Program: Digital Egypt Youth (DEY) – Creativa Innovation Hubs | Section: overview | "
            "Apply: https://www.nti.sci.eg/dey/modRegcr.php]\n\n"
            "Digital Egypt Youth (DEY) – Creativa Innovation Hubs supports freelancing and entrepreneurship."
        ),
        url="https://www.nti.sci.eg/dey/creativa.html",
        title="Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
        score=0.75,
    )
    resp = generate_answer(
        "عايز رابط التقديم في مبادرة شباب مصر الرقمية كرياتيفا",
        [creativa_chunk],
        lambda msgs: "يمكنك التقديم في مبادرة شباب مصر الرقمية كرياتيفا عبر الرابط الرسمي: https://www.nti.sci.eg/dey/modRegcr.php",
        "ar",
    )
    assert not resp.refused
    assert "https://www.nti.sci.eg/dey/modRegcr.php" in resp.answer
    assert [c.url for c in resp.citations] == ["https://www.nti.sci.eg/dey/creativa.html"]


# ===========================================================================
# Issue 2: Single-Track Questions Must Not Leak Unrelated Track Citations
# ===========================================================================


def test_single_track_answer_does_not_leak_unrelated_track_citation():
    c_agentic = RetrievedChunk(
        text=(
            "[Program: Digital Egypt Youth (DEY) – HireReady | Track: Agentic AI Developer | "
            "Section: course | Audience: graduates | Code: I017 | Status: closed | "
            "Apply: https://www.nti.sci.eg/dey/modReg4m.php]\n\n"
            "Agentic AI Developer (Code: I017) under Software Engineering. Duration: 294 Hours."
        ),
        url="https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5517",
        title="Agentic AI Developer",
        score=0.73,
    )
    c_mobile = RetrievedChunk(
        text=(
            "[Program: Digital Egypt Youth (DEY) – HireReady | Track: AI-Powered Mobile Networks | "
            "Section: course | Audience: graduates | Code: W005 | Status: closed | "
            "Apply: https://www.nti.sci.eg/dey/modReg4m.php]\n\n"
            "AI-Powered Mobile Networks targets graduates. Registration status is closed. Target audience: graduates."
        ),
        url="https://www.nti.sci.eg/dey/courses4m.php?catID=305#track-5405",
        title="AI-Powered Mobile Networks",
        score=0.56,
    )
    reply = (
        "The **Agentic AI Developer** track (Code: I017) is part of the **Digital Egypt Youth (DEY) – HireReady** program.\n"
        "* **Target Audience:** Graduates.\n"
        "* **Registration Status:** Closed.\n"
        "* **Application Link:** https://www.nti.sci.eg/dey/modReg4m.php"
    )
    resp = generate_answer(
        "Tell me about the Agentic AI Developer track in HireReady.",
        [c_agentic, c_mobile],
        lambda msgs: reply,
        "en",
    )
    assert not resp.refused
    assert [c.url for c in resp.citations] == [
        "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5517"
    ]


def test_unseen_single_track_and_legitimate_multi_track_comparison():
    c_java = RetrievedChunk(
        text=(
            "[Program: Digital Egypt Youth (DEY) – HireReady | Track: Enterprise Java Developer | "
            "Section: course | Audience: graduates | Code: I010 | Status: closed | "
            "Apply: https://www.nti.sci.eg/dey/modReg4m.php]\n\n"
            "Enterprise Java Developer covers Spring Boot and Java EE. Duration: 294 Hours."
        ),
        url="https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5510",
        title="Enterprise Java Developer",
        score=0.78,
    )
    c_test = RetrievedChunk(
        text=(
            "[Program: Digital Egypt Youth (DEY) – HireReady | Track: Software Testing Engineer | "
            "Section: course | Audience: graduates | Code: I011 | Status: closed | "
            "Apply: https://www.nti.sci.eg/dey/modReg4m.php]\n\n"
            "Software Testing Engineer covers automated QA testing. Target audience: graduates. Status: closed."
        ),
        url="https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5511",
        title="Software Testing Engineer",
        score=0.61,
    )
    c_faq = RetrievedChunk(
        text=(
            "[Program: Digital Egypt Youth (DEY) – HireReady | Section: faq]\n\n"
            "Acceptance requires passing the personal interview and submitting all required documents."
        ),
        url="https://www.nti.sci.eg/dey/HireReady.html",
        title="Digital Egypt Youth (DEY) – HireReady",
        score=0.55,
    )

    # 1. Single unseen track + legitimate FAQ claim -> cites Java track + FAQ, NOT Software Testing!
    reply_single = (
        "The **Enterprise Java Developer** track (Code: I010) covers Spring Boot and Java EE.\n"
        "* **Target Audience:** Graduates.\n"
        "* **Registration Status:** Closed.\n"
        "* Acceptance requires passing the personal interview."
    )
    r_single = generate_answer(
        "Tell me about Enterprise Java Developer and its interview.",
        [c_java, c_test, c_faq],
        lambda msgs: reply_single,
        "en",
    )
    assert not r_single.refused
    urls_single = [c.url for c in r_single.citations]
    assert "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5510" in urls_single
    assert "https://www.nti.sci.eg/dey/HireReady.html" in urls_single
    assert "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5511" not in urls_single

    # 2. Multi-track comparison -> BOTH tracks are legitimately cited
    reply_cmp = (
        "**Enterprise Java Developer** covers Spring Boot and Java EE.\n"
        "**Software Testing Engineer** covers automated QA testing."
    )
    r_cmp = generate_answer(
        "Compare Enterprise Java Developer and Software Testing Engineer.",
        [c_java, c_test],
        lambda msgs: reply_cmp,
        "en",
    )
    assert not r_cmp.refused
    assert set(c.url for c in r_cmp.citations) == {
        "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5510",
        "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5511",
    }


# ===========================================================================
# Issue 3: Multi-Track Lists Preserve Individual Track Citations
# ===========================================================================


def test_numbered_and_bulleted_multi_track_lists_preserve_all_track_citations():
    tracks = [
        ("Agentic AI Developer", "I017", "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5517"),
        ("AI in Data Analysis", "S015", "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5215"),
        ("AI-Powered Mobile Networks", "W005", "https://www.nti.sci.eg/dey/courses4m.php?catID=305#track-5405"),
        ("AIOps Engineer", "I021", "https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5521"),
    ]
    chunks = [
        RetrievedChunk(
            text=(
                f"[Program: Digital Egypt Youth (DEY) – HireReady | Track: {name} | "
                f"Section: course | Audience: graduates | Code: {code} | Status: closed]\n\n"
                f"# {name} Code: {code}\nDuration: 294 Hours."
            ),
            url=url,
            title=name,
            score=0.60 - i * 0.02,
        )
        for i, (name, code, url) in enumerate(tracks)
    ]

    # 1. Three-track Arabic numbered list (reproduces Q07 format)
    reply_3_ar = (
        "المسارات التدريبية المرتبطة بالذكاء الاصطناعي في هاير ريدي هي:\n"
        "1. **مطوّر أنظمة الذكاء الاصطناعي الوكيل (Agentic AI Developer)**\n"
        "2. **الذكاء الاصطناعي في تحليل البيانات (AI in Data Analysis)**\n"
        "3. **شبكات الجوال المدعومة بالذكاء الاصطناعي (AI-Powered Mobile Networks)**\n"
        "حالة التسجيل لجميع هذه المسارات مغلقة."
    )
    r3 = generate_answer("ايه كورسات الAI المتاحة في هاير ريدي؟", chunks[:3], lambda msgs: reply_3_ar, "ar")
    assert not r3.refused
    assert set(c.url for c in r3.citations) == {t[2] for t in tracks[:3]}

    # 2. Short 2-track bulleted list (no descriptions)
    reply_2_bullets = (
        "Available AI tracks:\n"
        "* **Agentic AI Developer**\n"
        "* **AIOps Engineer**"
    )
    r2 = generate_answer("List AI tracks", chunks, lambda msgs: reply_2_bullets, "en")
    assert not r2.refused
    assert set(c.url for c in r2.citations) == {tracks[0][2], tracks[3][2]}

    # 3. Four-track numbered list
    reply_4_num = "\n".join(f"{i}. **{name}**" for i, (name, _, _) in enumerate(tracks, 1))
    r4 = generate_answer("What AI tracks exist?", chunks, lambda msgs: reply_4_num, "en")
    assert not r4.refused
    assert set(c.url for c in r4.citations) == {t[2] for t in tracks}


# ===========================================================================
# Issue 4: General Multi-Initiative Eligibility Prioritizes Initiative Sources
# ===========================================================================


def _hit(
    cid: str,
    *,
    init_id: str,
    init_name: str,
    section: str,
    rec_type: str,
    url: str,
    score: float,
    track_name: str | None = None,
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=cid,
        record_id=cid,
        text=f"{init_name} {track_name or ''} {section}",
        url=url,
        title=track_name or init_name,
        initiative=init_name,
        initiative_id=init_id,
        track_name=track_name,
        section_type=section,
        record_type=rec_type,
        score=score,
        dense_score=score,
        fusion_score=score,
        retrieval_method="hybrid",
    )


def test_multi_initiative_general_eligibility_prioritizes_initiative_sources_over_random_tracks():
    qp = QueryProcessor()

    # 1. Career Launch / HireReady general eligibility (reproduces Q03)
    proc1 = qp.process("Who can apply to the DEY Career Launch / HireReady program?")
    candidates1 = [
        _hit("cl-faq", init_id="dey-career-launch", init_name="DEY Career Launch", section="faq", rec_type="faq", url="https://www.nti.sci.eg/dey/CareerLaunch.html", score=0.61),
        _hit("tr-ai", init_id="dey-hireready", init_name="DEY HireReady", section="course", rec_type="track", url="https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5517", score=0.60, track_name="Agentic AI Developer"),
        _hit("hr-faq", init_id="dey-hireready", init_name="DEY HireReady", section="faq", rec_type="faq", url="https://www.nti.sci.eg/dey/HireReady.html", score=0.58),
    ]
    ranked1 = _apply_intent_preference(candidates1, proc1)
    assert [h.chunk_id for h in ranked1[:2]] == ["cl-faq", "hr-faq"]
    assert ranked1[-1].chunk_id == "tr-ai"

    # 2. Unseen multi-initiative combination: Creativa + Upskilling in Arabic
    proc2 = qp.process("ايه شروط القبول في كرياتيفا و ابسكيلنج؟")
    candidates2 = [
        _hit("tr-2d", init_id="dey-creativa", init_name="DEY Creativa", section="course", rec_type="track", url="https://www.nti.sci.eg/dey/coursescr.php#track-1", score=0.63, track_name="2D Motion Graphics"),
        _hit("cr-terms", init_id="dey-creativa", init_name="DEY Creativa", section="terms", rec_type="initiative_section", url="https://www.nti.sci.eg/dey/creativa.html", score=0.59),
        _hit("up-faq", init_id="dey-upskilling-evening", init_name="DEY Upskilling", section="faq", rec_type="faq", url="https://www.nti.sci.eg/dey/specialized_programs.html", score=0.57),
    ]
    ranked2 = _apply_intent_preference(candidates2, proc2)
    assert {h.chunk_id for h in ranked2[:2]} == {"cr-terms", "up-faq"}
    assert ranked2[-1].chunk_id == "tr-2d"

    # 3. Explicit track eligibility STILL keeps the named track at the top!
    proc3 = qp.process("What are the eligibility requirements for Agentic AI Developer in HireReady?")
    candidates3 = [
        _hit("tr-ai", init_id="dey-hireready", init_name="DEY HireReady", section="course", rec_type="track", url="https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5517", score=0.75, track_name="Agentic AI Developer"),
        _hit("hr-faq", init_id="dey-hireready", init_name="DEY HireReady", section="faq", rec_type="faq", url="https://www.nti.sci.eg/dey/HireReady.html", score=0.58),
        _hit("tr-other", init_id="dey-hireready", init_name="DEY HireReady", section="course", rec_type="track", url="https://www.nti.sci.eg/dey/courses4m.php?catID=306#track-5524", score=0.62, track_name="SAP ERP"),
    ]
    ranked3 = _apply_intent_preference(candidates3, proc3)
    assert ranked3[0].chunk_id == "tr-ai"
    assert ranked3[-1].chunk_id == "tr-other"


def test_upskilling_arabic_alias_variants_and_no_false_matches():
    qp = QueryProcessor()

    # 1. Both "ابسكيلنج" and "أبسكيلنج" resolve to dey-upskilling-evening
    p1 = qp.process("ايه شروط ابسكيلنج؟")
    assert p1.filters.initiative_id == "dey-upskilling-evening"

    p2 = qp.process("ايه شروط أبسكيلنج؟")
    assert p2.filters.initiative_id == "dey-upskilling-evening"

    # 2. "كرياتيفا و ابسكيلنج" identifies BOTH initiatives (no single-initiative hard filter)
    p_both = qp.process("ايه شروط القبول في كرياتيفا و ابسكيلنج؟")
    assert p_both.filters.initiative_id is None
    mentioned = set(p_both.filters.soft_preferences.get("mentioned_initiatives") or [])
    assert mentioned == {"dey-creativa", "dey-upskilling-evening"}

    # 3. General eligibility for both retrieves general FAQ/Terms for BOTH over unrelated tracks
    candidates = [
        _hit("tr-2d", init_id="dey-creativa", init_name="DEY Creativa", section="course", rec_type="track", url="https://www.nti.sci.eg/dey/coursescr.php#track-1", score=0.63, track_name="2D Motion Graphics"),
        _hit("cr-terms", init_id="dey-creativa", init_name="DEY Creativa", section="terms", rec_type="initiative_section", url="https://www.nti.sci.eg/dey/creativa.html", score=0.59),
        _hit("up-faq", init_id="dey-upskilling-evening", init_name="DEY Upskilling", section="faq", rec_type="faq", url="https://www.nti.sci.eg/dey/specialized_programs.html", score=0.57),
    ]
    ranked = _apply_intent_preference(candidates, p_both)
    assert {h.chunk_id for h in ranked[:2]} == {"cr-terms", "up-faq"}
    assert ranked[-1].chunk_id == "tr-2d"

    # 4. Unrelated queries do NOT falsely match dey-upskilling-evening
    for unrelated in (
        "فين مقرات وفروع المعهد القومي للاتصالات؟",
        "ايه شروط التقديم في هاير ريدي؟",
        "What is the NTI Summer Training program?",
    ):
        pu = qp.process(unrelated)
        assert pu.filters.initiative_id != "dey-upskilling-evening"
        assert "dey-upskilling-evening" not in (pu.filters.soft_preferences.get("mentioned_initiatives") or [])
