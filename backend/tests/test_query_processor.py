"""Unit tests for backend/app/retrieval/query_processor.py."""

import pytest

from app.retrieval.query_processor import (
    QueryProcessor,
    detect_language,
    normalize_query,
    tokenize_for_lexical,
)


class _DummyRewriter:
    def __init__(self, output: str | None = None, fail: bool = False):
        self.output = output
        self.fail = fail
        self.calls = 0

    def rewrite(self, query, conversation_context=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("LLM unavailable")
        return self.output


# ---------------------------------------------------------------------------
# Language & dialect detection
# ---------------------------------------------------------------------------
def test_language_detection_egyptian_msa_english_mixed_and_unknown():
    assert detect_language("مين ينفع يقدم في منحة المعهد؟") == ("ar", "ar-EG")
    assert detect_language("ما هي شروط التقديم في المنحة؟") == ("ar", "ar-MSA")
    assert detect_language("What are the eligibility requirements?") == ("en", "none")
    assert detect_language("تراك Agentic AI كام ساعة تقني؟") == ("mixed", "ar-EG")
    assert detect_language("ما تفاصيل برنامج HireReady؟") == ("mixed", "ar-MSA")
    assert detect_language("") == ("unknown", "unknown")
    assert detect_language("   ??? 12345  ") == ("unknown", "unknown")


def test_language_detection_ignores_urls_and_emails():
    lang, dialect = detect_language("فين لينك https://www.nti.sci.eg/dip/ لو سمحت؟")
    assert lang == "ar"
    assert dialect == "ar-EG"

    lang2, _ = detect_language("أبعت على D4m@nti.sci.eg إزاي؟")
    assert lang2 == "ar"


# ---------------------------------------------------------------------------
# Conservative normalization & preservation rules
# ---------------------------------------------------------------------------
def test_normalization_preserves_entities_numbers_urls_emails_and_acronyms():
    q = (
        "  هل   أقدر   أقدّم في  E005  أو BGE-M3  مع AI و ML و IT و Python "
        "بنسبة 75% يوم 2026-12-01 على D4m@nti.sci.eg أو https://www.nti.sci.eg/dey/HireReady.html ؟؟؟  "
    )
    norm = normalize_query(q)
    assert "E005" in norm
    assert "BGE-M3" in norm
    assert "AI" in norm and "ML" in norm and "IT" in norm and "Python" in norm
    assert "75%" in norm
    assert "2026-12-01" in norm
    assert "D4m@nti.sci.eg" in norm
    assert "https://www.nti.sci.eg/dey/HireReady.html" in norm
    assert "؟؟؟" not in norm and norm.endswith("؟")
    assert "  " not in norm


def test_arabic_spelling_variations_diacritics_tatweel_and_alef():
    q1 = "الْمَعْهَد القومي للاتصالات — تـمـويـل أجهزة الحاسب الآلي"
    norm1 = normalize_query(q1)
    assert "َ" not in norm1 and "ْ" not in norm1 and "ـ" not in norm1
    assert "تمويل" in norm1
    assert "الالي" in norm1

    # Lexical tokenizer folds Alef, Alef Maksura, Teh Marbuta, Arabic digits, and splits لـ + Latin.
    toks_a = tokenize_for_lexical("مدّة منحة لـHireReady ٦٥")
    toks_b = tokenize_for_lexical("مده منحه لـ HireReady 65")
    assert set(toks_a) == set(toks_b)
    assert "hireready" in toks_a
    assert "65" in toks_a


def test_english_shouting_normalization_preserves_acronyms_and_track_codes():
    norm = normalize_query("WHAT ARE THE REQUIREMENTS FOR AI AND IT IN I017?")
    assert "AI" in norm
    assert "IT" in norm
    assert "I017" in norm
    assert "what are the requirements" in norm


# ---------------------------------------------------------------------------
# Query processing, rewriting, expansion, and filter extraction
# ---------------------------------------------------------------------------
def test_original_query_always_preserved_and_clear_query_not_rewritten():
    qp = QueryProcessor()
    raw = "  What are the eligibility requirements for HireReady?  "
    res = qp.process(raw)
    assert res.original_query == raw
    assert res.normalized_query == "What are the eligibility requirements for HireReady?"
    assert res.rewrite_applied is False
    assert res.rewritten_query is None
    assert res.needs_clarification is False
    assert res.filters.initiative_id == "dey-hireready"


def test_followup_without_context_does_not_hallucinate():
    qp = QueryProcessor()
    for query in ("طب والسن؟", "هل البرنامج ده للخريجين؟"):
        res = qp.process(query)
        assert res.rewrite_applied is False
        assert res.rewritten_query is None
        assert res.needs_clarification is True
        assert "unresolved_followup_without_context" in res.warnings
        assert res.filters.initiative_id is None


def test_followup_with_context_resolves_verified_entity_without_inventing_facts():
    qp = QueryProcessor()
    ctx = [{"role": "user", "content": "احكيلي عن منحة HireReady"}]
    res = qp.process("طب والسن؟", conversation_context=ctx)
    assert res.rewrite_applied is True
    assert res.needs_clarification is False
    assert res.rewritten_query is not None and "HireReady" in res.rewritten_query
    assert res.filters.initiative_id == "dey-hireready"


def test_optional_llm_rewriter_hook_and_safe_fallback():
    rw = _DummyRewriter(output="ما شروط السن في منحة HireReady؟")
    qp = QueryProcessor(llm_rewriter=rw)
    res = qp.process("طب والسن؟", conversation_context=[{"role": "user", "content": "HireReady"}])
    assert rw.calls == 1
    assert res.rewrite_applied is True
    assert "HireReady" in res.effective_query

    # Fallback to deterministic rule-based resolution if external rewriter raises.
    failing = _DummyRewriter(fail=True)
    qp_fail = QueryProcessor(llm_rewriter=failing)
    res_fail = qp_fail.process("طب والسن؟", conversation_context=[{"role": "user", "content": "HireReady"}])
    assert res_fail.rewrite_applied is True
    assert "HireReady" in res_fail.effective_query
    assert any(w.startswith("rewriter_error:") for w in res_fail.warnings)


def test_controlled_bilingual_expansion_preserves_primary_query():
    qp = QueryProcessor(enable_expansion=True)
    res = qp.process("إيه شروط التقديم في منحة للخريجين؟")
    assert res.retrieval_queries[0] == res.effective_query
    assert "eligibility" in res.expanded_terms
    assert "apply" in res.expanded_terms
    assert "graduates" in res.expanded_terms
    assert "eligibility" in res.sparse_query
    # Dense query stays natural without keyword stuffing.
    assert res.dense_query == res.effective_query


def test_metadata_filter_extraction_rules():
    qp = QueryProcessor()

    # Exact track code extraction
    r_code = qp.process("عايز تفاصيل تراك E005")
    assert r_code.filters.track_code == "E005"
    r_w005 = qp.process("تفاصيل تراك W005")
    assert r_w005.filters.track_code == "W005"

    # Account-help / portal registration query keeps initiative soft so *-account-help is not excluded
    r_acc = qp.process("إيه الخطوات اللي بعد صفحة التأكيد في تسجيل التدريب الصيفي ورفع المستندات؟")
    assert r_acc.filters.initiative_id is None
    assert "nti-summer-training" in r_acc.filters.soft_preferences.get("mentioned_initiatives", [])

    # Follow-up preserves both track_code and initiative from context
    r_fu = qp.process(
        "وكم عدد الساعات التقنية بتاعته؟",
        conversation_context=[{"role": "user", "content": "عايز أعرف تفاصيل تراك W005 في HireReady"}],
    )
    assert r_fu.rewrite_applied is True
    assert r_fu.filters.track_code == "W005"
    assert r_fu.filters.initiative_id == "dey-hireready"

    # Unverified fake code must not become a hard filter
    r_fake = qp.process("عايز تفاصيل تراك Z999")
    assert r_fake.filters.track_code is None

    # Program-target audience filter vs personal eligibility question
    r_aud = qp.process("برامج للخريجين في القاهرة")
    assert r_aud.filters.audience == "graduates"
    # Location MUST NOT become a hard filter (not indexed in VectorStore)
    assert "Cairo" in r_aud.filters.soft_preferences.get("locations", [])
    assert "location" not in r_aud.filters.to_vector_store_kwargs()

    # Personal question ("I am employed, can I apply?") must NOT restrict audience="employees"
    r_emp = qp.process("أنا موظف، ينفع أقدم في HireReady؟")
    assert r_emp.filters.initiative_id == "dey-hireready"
    assert r_emp.filters.audience is None
    assert "employees" in r_emp.filters.soft_preferences.get("mentioned_audience", [])

    # Multi-initiative comparison must NOT pick one initiative and hide the other
    r_cmp = qp.process("أنا استفدت قبل كده من HireReady، أقدر أقدم في Career Launch؟")
    assert r_cmp.filters.initiative_id is None
    assert set(r_cmp.filters.soft_preferences.get("mentioned_initiatives", [])) == {
        "dey-hireready",
        "dey-career-launch",
    }

    # Multi-initiative comparison with Arabic clitic preposition ("بالنسخة المسائية")
    r_cmp2 = qp.process("عايز أعرف مدة CCNA في Creativa مقارنة بالنسخة المسائية.")
    assert r_cmp2.filters.initiative_id is None
    assert set(r_cmp2.filters.soft_preferences.get("mentioned_initiatives", [])) == {
        "dey-creativa",
        "dey-upskilling-evening",
    }

    # Arabic trailing punctuation ("؟") must not block initiative extraction
    r_msa_punc = qp.process("ما الحد الأقصى للتمويل المذكور في وثيقة مبادرة الحاسب المحمول؟")
    assert r_msa_punc.filters.initiative_id == "nti-progig"

    # Arabic query MUST NOT auto-filter language="ar" (most KB chunks are English)
    r_ar = qp.process("مين ينفع يقدم في منحة HireReady؟")
    assert r_ar.filters.language is None


def test_student_year_and_years_since_graduation_extraction():
    qp = QueryProcessor()
    r1 = qp.process("أنا طالب في سنة تالتة، ينفع أقدم؟")
    assert r1.filters.student_year == 3

    r2 = qp.process("متخرج بقالي 4 سنين، أقدر أقدم في HireReady؟")
    assert r2.filters.years_since_graduation == 4
    assert r2.filters.initiative_id == "dey-hireready"


def test_empty_query_handling():
    qp = QueryProcessor()
    res = qp.process("   ")
    assert res.is_empty is True
    assert res.language == "unknown"
    assert res.retrieval_queries == []


def test_it_followup_detection_excludes_standalone_questions_and_it_acronym():
    qp = QueryProcessor()

    # Complete questions containing lowercase "it" or uppercase "IT" must NOT abort retrieval
    for query in (
        "Does the American University in Cairo offer a cybersecurity master's degree, and what does it cost?",
        "Where is NTI located and how can I reach it?",
        "What is IT at NTI?",
        "Does NTI offer courses in IT?",
    ):
        res = qp.process(query)
        assert res.needs_clarification is False, query
        assert "unresolved_followup_without_context" not in res.warnings

    # Genuine short deictic "it"/"its" follow-ups without context still trigger clarification
    for short_fu in ("Is it free?", "How long is it?", "What are its requirements?"):
        res = qp.process(short_fu)
        assert res.needs_clarification is True, short_fu
        assert "unresolved_followup_without_context" in res.warnings


def test_audience_comparison_and_initiative_filtration():
    qp = QueryProcessor()

    # Either/or audience comparison on a generic program must NOT restrict hard audience
    r_dey = qp.process("is digital egypt youth for graduates or students?")
    assert r_dey.filters.audience is None
    assert r_dey.filters.soft_preferences.get("audience_comparison") is True
    assert set(r_dey.filters.soft_preferences.get("mentioned_audience", [])) == {
        "graduates",
        "students",
    }

    # Audience comparison on a specific initiative MUST keep initiative_id while leaving audience=None
    for q_hr in (
        "is HireReady for students or graduates?",
        "Compare HireReady for students vs graduates",
        "هل HireReady للطلاب ولا للخريجين؟",
    ):
        r_hr = qp.process(q_hr)
        assert r_hr.filters.initiative_id == "dey-hireready", q_hr
        assert r_hr.filters.audience is None, q_hr
        assert r_hr.filters.soft_preferences.get("audience_comparison") is True, q_hr
        assert set(r_hr.filters.soft_preferences.get("mentioned_audience", [])) == {
            "students",
            "graduates",
        }

    # Single-initiative eligibility yes/no check must not hard-filter out HireReady's graduate chunks
    r_hr_stud = qp.process("is HireReady for students?")
    assert r_hr_stud.filters.initiative_id == "dey-hireready"
    assert r_hr_stud.filters.audience is None
    assert "students" in r_hr_stud.filters.soft_preferences.get("mentioned_audience", [])

    # Explicit program search phrasing keeps hard audience filtration
    r_prog = qp.process("programs for fresh graduates")
    assert r_prog.filters.audience == "graduates"


def test_location_expansion_punctuation_and_creativa_branch_filter():
    qp = QueryProcessor()

    # Trailing punctuation must not break multi-word Arabic campus expansions
    r_sv = qp.process("فين فرع القرية الذكية؟")
    assert "Smart" in r_sv.expanded_terms and "Village" in r_sv.expanded_terms

    r_nc = qp.process("فين فرع العاصمة الإدارية؟")
    assert "New" in r_nc.expanded_terms and "Capital" in r_nc.expanded_terms

    # Cairo location queries expand to verified Cairo-area campuses for sparse retrieval
    r_cairo = qp.process("where are the NTI in cairo ")
    for term in ("location", "address", "Nasr", "City", "New", "Capital", "Smart", "Village"):
        assert term in r_cairo.expanded_terms

    # Creativa physical branch/location lookups must NOT exclude nti-contact via dey-creativa filter
    for q_loc in ("Where are NTI Creativa branches?", "فين فروع كرياتيفا؟"):
        r_loc = qp.process(q_loc)
        assert r_loc.filters.initiative_id is None, q_loc
        assert "dey-creativa" in r_loc.filters.soft_preferences.get("mentioned_initiatives", [])
        assert "Creativa" in r_loc.sparse_query

    # Non-location Creativa attendance query still keeps initiative_id="dey-creativa"
    r_att = qp.process("الدراسة في Creativa في المقر ولا أونلاين؟")
    assert r_att.filters.initiative_id == "dey-creativa"


def test_all_corpus_locations_canonicalization_and_expansion():
    qp = QueryProcessor()

    cases = [
        ("فين فرع المعهد في اسكندرية؟", ["Alexandria"], ("Alexandria",)),
        ("فين فرع كرياتيفا في بني سويف؟", ["Beni Suef"], ("Bani", "sweif")),
        ("فين فرع المنوفية أو شبين الكوم؟", ["Monufia"], ("Menoufia",)),
        ("فين فرع دمياط أو رأس البر؟", ["Damietta"], ("Damietta", "Ras", "El-Bar")),
        ("فين فرع العريش في شمال سيناء؟", ["North Sinai"], ("North", "Sinai", "Arish")),
        ("فين فرع البحيرة دمنهور؟", ["Beheira", "Damanhour"], ("Beheira", "Damanhour")),
        ("فين فرع الاسماعيلية؟", ["Ismailia"], ("Ismailia",)),
        ("فين فرع أسيوط أو سوهاج أو قنا؟", ["Asyut", "Sohag", "Qena"], ("Asyut", "Sohag", "Qena")),
        ("فين فرع الوادي الجديد؟", ["New Valley"], ("New", "Valley")),
    ]
    for query, expected_locs, expected_terms in cases:
        res = qp.process(query)
        locs = res.filters.soft_preferences.get("locations", [])
        for loc in expected_locs:
            assert loc in locs, (query, locs)
        for term in expected_terms:
            assert term in res.sparse_query, (query, res.sparse_query)

    # "جامعة القاهرة" (Cairo University) maps to Giza without falsely adding Cairo
    r_cu = qp.process("فين فرع جامعة القاهرة؟")
    assert r_cu.filters.soft_preferences.get("locations") == ["Giza"]


def test_split_summer_training_query_q105_vs_ambiguous_ccna_q123():
    qp = QueryProcessor()

    r_q105 = qp.process("تدريب Network Infrastructure الصيفي مدته كام ساعة؟")
    assert r_q105.filters.initiative_id == "nti-summer-training"
    assert r_q105.needs_clarification is False

    r_q123 = qp.process("كورس CCNA مدته قد إيه؟")
    assert r_q123.needs_clarification is True


def test_cross_lingual_msa_general_nti_expansions():
    qp = QueryProcessor()

    r_isdt = qp.process("ما الخدمات التي يقدمها مركز نظم المعلومات والتحول الرقمي بالمعهد القومي للاتصالات؟")
    for t in ("Information", "Systems", "Digital", "Transformation", "ISDT"):
        assert t in r_isdt.sparse_query

    r_pub = qp.process("أين يمكن الاطلاع على الأبحاث والمنشورات العلمية الصادرة عن المعهد القومي للاتصالات؟")
    for t in ("research", "publications", "journals"):
        assert t in r_pub.sparse_query

    r_dept = qp.process("كم عدد الأقسام العلمية في المعهد القومي للاتصالات وما دور قسم تخطيط الشبكات؟")
    for t in ("scientific", "departments", "Network", "Planning"):
        assert t in r_dept.sparse_query


def test_phase23_intent_classification_and_decomposition():
    qp = QueryProcessor()

    # Specific factual queries (including narrow queries containing "all" or "tracks")
    for spec_q in (
        "What is the address of the Nasr City branch?",
        "What is the registration deadline for HireReady?",
        "What is the deadline for all HireReady tracks?",
        "Are all HireReady tracks free?",
    ):
        res = qp.process(spec_q)
        assert res.intent == "specific_fact", (spec_q, res.intent)
        assert len(res.subqueries) == 1

    # Broad organizational discovery
    for broad_q in (
        "What programs does NTI offer?",
        "nti programs",
        "nti tracks",
        "إيه البرامج والمسارات التدريبية المتاحة؟",
        "مقرات المعهد",
        "مقرات المعهد في القاهرة؟",
    ):
        res = qp.process(broad_q)
        assert res.intent == "broad_discovery", (broad_q, res.intent)
        assert len(res.subqueries) >= 2

    # Exhaustive / complete-list queries
    for list_q in (
        "What are all the eligibility requirements for HireReady?",
        "إيه شروط التقديم في برامج HireReady؟",
        "List all NTI locations",
    ):
        res = qp.process(list_q)
        assert res.intent == "complete_list", (list_q, res.intent)
        assert len(res.subqueries) >= 2

    # Comparison queries
    cmp_res = qp.process("What is the difference between HireReady and Evening Upskilling?")
    assert cmp_res.intent == "comparison"
    assert len(cmp_res.subqueries) >= 2

    # Follow-up vs ambiguous clarification
    amb = qp.process("What about its requirements?")
    assert amb.intent == "ambiguous_clarification"
    fu = qp.process(
        "What about its requirements?",
        conversation_context=[{"role": "user", "content": "Tell me about HireReady"}],
    )
    assert fu.intent == "followup"


def test_phase23_intent_boundary_regressions():
    qp = QueryProcessor()

    # Arabic word "للموظفين" contains substring "فين" — must NOT trigger location lookup
    emp_q = qp.process("هل مسموح للموظفين يقدموا في Career Launch؟")
    assert emp_q.intent == "specific_fact"
    assert not emp_q.filters.soft_preferences.get("location_lookup_cue")

    # Colloquial "فين تفاصيل تراك ..." asks for track syllabus/details, not physical branches
    track_find = qp.process("فين تفاصيل تراك Agentic AI Developer؟")
    assert track_find.intent == "specific_fact"
    assert track_find.decomposition_reason != "multi_location_decomposition"

    # Multi-adjective "all available training categories" must classify as complete_list
    cats_q = qp.process("What are all available training categories?")
    assert cats_q.intent == "complete_list"

    # Mentioning a prior initiative in an eligibility question is specific_fact, not comparison
    prior_q = qp.process("أنا استفدت قبل كده من HireReady، أقدر أقدم في Career Launch؟")
    assert prior_q.intent == "specific_fact"

    # Self-contained track query with Arabic possessive "مدته" must NOT trigger ambiguous_clarification
    named_track = qp.process("هو تراك Graphic Design مدته كام ساعة؟")
    assert not named_track.needs_clarification
    assert named_track.intent != "ambiguous_clarification"

    # Clitic-aware Arabic->English expansion covers definite/prefixed forms & financial incentives
    fin_q = qp.process("هاير ريدى بتوفر دعم مالى للطلبة؟")
    assert "financial" in fin_q.expanded_terms and "allowance" in fin_q.expanded_terms
    clitic_q = qp.process("هل في مواصلات والمكافأة الشهرية في HireReady؟")
    assert "transportation" in clitic_q.expanded_terms and "allowance" in clitic_q.expanded_terms

    # Fix 4: Department/LMS query mentioning "في الفروع" must NOT trigger multi_location_decomposition,
    # while genuine branch/location queries STILL trigger multi_location_decomposition.
    dept_q = qp.process("مين القسم المسؤول عن أنظمة الـ LMS وشبكات المعهد في الفروع؟")
    assert dept_q.decomposition_reason != "multi_location_decomposition"

    branch_q = qp.process("مقرات وفروع المعهد فين؟")
    assert branch_q.decomposition_reason == "multi_location_decomposition"

    # Fix 4: Retrieval policy-over-course preference & conditional multi-branch cap
    from app.retrieval.retriever import RetrievalHit, Retriever, _apply_intent_preference

    policy_proc = qp.process("هاير ريدي بتوفر دعم مالي للطلبة؟")
    hits = [
        RetrievalHit(
            chunk_id="c1", text="SAP ERP track", url="https://www.nti.sci.eg/dey/courses4m.php?catID=306",
            title="SAP ERP", kind="page", score=0.03, retrieval_method="hybrid", dense_score=0.48,
            initiative_id="dey-hireready", record_type="track", section_type="course", track_name="SAP ERP",
        ),
        RetrievalHit(
            chunk_id="c2", text="Monthly allowance is provided", url="https://www.nti.sci.eg/dey/HireReady.html",
            title="HireReady FAQ", kind="faq", score=0.025, retrieval_method="hybrid", dense_score=0.56,
            initiative_id="dey-hireready", record_type="faq", section_type="faq",
        ),
    ]
    ranked = _apply_intent_preference(hits, policy_proc)
    assert ranked[0].chunk_id == "c2"

    # Conditional branch expansion: capped on non-location queries, preserved on genuine branch queries
    branch_hits = [
        RetrievalHit(
            chunk_id=f"b{i}", record_id="contact-rec", text=f"Location: Branch {i}\nAddress: Street {i}",
            url="https://www.nti.sci.eg/contact_us.html", title="NTI Contact", kind="page",
            score=0.03 - i * 0.001, retrieval_method="hybrid", dense_score=0.6,
            initiative_id="nti-contact", section_type="overview",
        )
        for i in range(1, 6)
    ]
    ret = Retriever(max_chunks_per_record=2)
    sel_non_loc = ret._select_results(branch_hits, top_k=6, processed=dept_q)
    sel_loc = ret._select_results(branch_hits, top_k=6, processed=branch_q)
    assert len(sel_non_loc) == 2
    assert len(sel_loc) == 5



