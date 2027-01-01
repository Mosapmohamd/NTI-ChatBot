"""Phase 2 tests: Adaptive Personalization, Readiness Gate, Eligibility Model, and Guardrails."""

from __future__ import annotations

from datetime import date

from app.assistant.personalization import (
    PersonalizationService,
    RecommendationCandidate,
    _evaluate_candidate_eligibility,
    _evaluate_candidate_evidence,
    _extract_experience_signals,
    _extract_prereq_units,
    _extract_skills_by_intent,
    _interest_match_kind,
    _question_for_field,
    candidates_from_hits,
    extract_known_skills,
)
from app.contract import ChatRequest, Profile, Program


class _EmptyLLM:
    def complete(self, system, messages, json_schema=None) -> str:
        return '{"qualification": null, "age": null, "field_of_study": null, "skills": [], "interests": [], "goal": null}'


class _FixedRanker:
    def __init__(self, cands: list[RecommendationCandidate]):
        self.cands = cands
        self.calls = 0

    def candidates(self, profile: Profile, message: str) -> list[RecommendationCandidate]:
        self.calls += 1
        return list(self.cands)


def _cand(
    name: str,
    initiative: str,
    url: str,
    *,
    source_page_url: str | None = None,
    score: float = 0.85,
    status: str = "open",
    evidence_tier: str = "full_prereq",
    prereq_total_count: int = 1,
    prereq_matched_unit_count: int = 1,
    prereq_uncertain: bool = False,
    matched_prereq_skills: tuple[str, ...] = ("Python",),
    matched_content_skills: tuple[str, ...] = (),
    matched_interest_terms: tuple[str, ...] = (),
    qdrant_initiative_id: str = "dey-hireready",
    qdrant_track_id: str = "track-abc",
) -> RecommendationCandidate:
    return RecommendationCandidate(
        id=f"{qdrant_initiative_id}|{name.casefold()}",
        name=name,
        initiative=initiative,
        url=url,
        status=status,  # type: ignore[arg-type]
        score=score,
        source_page_url=source_page_url or url,
        matched_prereq_skills=matched_prereq_skills,
        matched_content_skills=matched_content_skills,
        matched_interest_terms=matched_interest_terms,
        prereq_total_count=prereq_total_count,
        prereq_matched_unit_count=prereq_matched_unit_count,
        prereq_uncertain=prereq_uncertain,
        evidence_tier=evidence_tier,  # type: ignore[arg-type]
        qdrant_initiative_id=qdrant_initiative_id,
        qdrant_track_id=qdrant_track_id,
    )


# --- Guardrail 2: Skill ownership, negation, question, and learning-intent validation ---


def test_skill_ownership_negation_question_and_interest_ar_and_en():
    # Confirmed
    assert "Python" in extract_known_skills("I know Python")
    assert "Python" in extract_known_skills("بعرف Python")
    # Negated
    assert "Python" not in extract_known_skills("I don't know Python")
    assert "Python" not in extract_known_skills("معنديش Python")
    # Question
    assert "Python" not in extract_known_skills("Is Python required?")
    assert "Python" not in extract_known_skills("هل Python مطلوب؟")
    # Learning interest (not confirmed skill)
    c_en, i_en, _ = _extract_skills_by_intent("I want to learn Python")
    assert "Python" not in c_en
    assert "Python" in i_en
    c_ar, i_ar, _ = _extract_skills_by_intent("نفسي أتعلم Python")
    assert "Python" not in c_ar
    assert "Python" in i_ar
    # Studied basics != practical experience
    lvl_en, _ = _extract_experience_signals("I studied Python basics", has_skills=True, explicitly_no_skills=False)
    assert lvl_en == "studied_basics"
    lvl_ar, _ = _extract_experience_signals("درست أساسيات Python", has_skills=True, explicitly_no_skills=False)
    assert lvl_ar == "studied_basics"


# --- Guardrail 3: Consistent prerequisite extraction & unit counting ---


def test_prerequisite_unit_extraction_keeps_units_consistent():
    assert _extract_prereq_units("* CCNA") == ("CCNA",)
    assert _extract_prereq_units("* Network Fundamentals (CCNA).") == ("Network Fundamentals (CCNA)",)
    assert _extract_prereq_units("CCNA, Programming Basics, Linux Basics") == (
        "CCNA",
        "Programming Basics",
        "Linux Basics",
    )
    # Degree/qualification bullets are excluded from technical skill prereqs
    assert _extract_prereq_units(
        "* Computer Science Graduate\n* Communications Engineering Department\n* CCNA"
    ) == ("CCNA",)


# --- Guardrail 1: Practical evidence never overrides partial prerequisite coverage ---


def test_practical_evidence_does_not_promote_partial_prereq_to_full():
    profile = Profile(qualification="bachelor", field_of_study="computer_science", skills=["CCNA"])
    prereq_text = "* CCNA\n* Linux Basics\n* Cloud Foundations"
    content_text = "Cloud architecture and deployment labs."
    _, _, _, total, matched_units, uncertain, tier_no_prac, score_no_prac = _evaluate_candidate_evidence(
        profile, prereq_text, content_text, 0.70, practical_evidence=False
    )
    _, _, _, total_p, matched_p, _, tier_prac, score_prac = _evaluate_candidate_evidence(
        profile, prereq_text, content_text, 0.70, practical_evidence=True
    )
    assert total == 3 and matched_units == 1 and uncertain is False
    assert tier_no_prac == "partial_prereq"
    assert tier_prac == "partial_prereq"  # practical evidence MUST NOT promote to full_prereq
    assert total_p == 3 and matched_p == 1
    assert score_prac > score_no_prac  # practical evidence improves ranking tiebreak


# --- Discovery flow, beginner states, and stale no_skills clearing ---


def test_beginner_with_existing_skill_keeps_skill_and_asks_interest():
    ranker = _FixedRanker([_cand("DataOps Engineering", "HireReady", "https://www.nti.sci.eg/dey/pages/modules/5523.html")])
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker)
    resp, state = svc.run(
        ChatRequest(session_id="s1", message="أنا خريجة حاسبات ومبتدئة بس بعرف Python", lang="ar"),
        None,
    )
    assert resp.reply_kind == "clarify"
    assert ranker.calls == 0  # needs_discovery never calls Qdrant
    assert "Python" in state["profile"]["skills"]
    assert state["no_skills"] is False
    assert state["experience_level"] == "beginner_skills"
    assert resp.profile_missing == ["interests"]


def test_beginner_with_no_skills_asks_interest_and_clears_stale_no_skills():
    ranker = _FixedRanker([])
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker)
    resp1, s1 = svc.run(
        ChatRequest(session_id="s2", message="أنا خريجة حاسبات ومعنديش مهارات ومبتدئة", lang="ar"),
        None,
    )
    assert resp1.reply_kind == "clarify"
    assert ranker.calls == 0
    assert s1["no_skills"] is True
    assert s1["experience_level"] == "none"

    resp2, s2 = svc.run(
        ChatRequest(session_id="s2", message="عندي أساسيات Python", lang="ar"),
        s1,
    )
    assert s2["no_skills"] is False  # stale no_skills cleared
    assert "Python" in s2["profile"]["skills"]
    assert s2["experience_level"] == "studied_basics"


def test_project_work_reaches_ready_directly_without_extra_questions():
    track_url = "https://www.nti.sci.eg/dey/pages/modules/5523.html"
    ranker = _FixedRanker([_cand("DataOps Engineering", "HireReady", track_url, source_page_url=track_url)])
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker)
    resp, state = svc.run(
        ChatRequest(
            session_id="s3",
            message="I am a computer science graduate, I know Python and built projects",
            lang="en",
        ),
        None,
    )
    assert resp.reply_kind == "answer"
    assert ranker.calls == 1
    assert state["experience_level"] == "project_work"
    assert state["has_projects"] is True
    assert "provisionally ready" in resp.answer
    assert "satisfies the rules currently documented in our catalog" in resp.answer
    assert len(state["recommended_tracks"]) == 1
    assert state["recommended_tracks"][0]["catalog_program"] == "hireready"


# --- Semantic-only exclusion, content-only labeling, and eligibility model ---


def test_semantic_only_candidates_are_never_displayed_even_in_preliminary():
    ranker = _FixedRanker(
        [
            _cand(
                "Some Track",
                "HireReady",
                "https://www.nti.sci.eg/dey/pages/modules/5523.html",
                evidence_tier="insufficient",
                matched_prereq_skills=(),
                matched_content_skills=(),
                matched_interest_terms=(),
                prereq_total_count=0,
                prereq_matched_unit_count=0,
                score=0.95,
            )
        ]
    )
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker)
    resp, state = svc.run(
        ChatRequest(
            session_id="s4",
            message="I am a computer science graduate, I know Python and built projects",
            lang="en",
        ),
        None,
    )
    assert resp.reply_kind == "not_found"
    assert state["recommended_tracks"] == []


def test_content_only_match_labeled_weak_and_not_prerequisite():
    track_url = "https://www.nti.sci.eg/dey/pages/modules/5523.html"
    ranker = _FixedRanker(
        [
            _cand(
                "DataOps Engineering",
                "HireReady",
                track_url,
                source_page_url=track_url,
                evidence_tier="weak_content_only",
                matched_prereq_skills=(),
                matched_content_skills=("Python",),
                prereq_total_count=0,
                prereq_matched_unit_count=0,
                prereq_uncertain=True,
            )
        ]
    )
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker)
    resp, _ = svc.run(
        ChatRequest(
            session_id="s5",
            message="I am a computer science graduate, I know Python and built projects",
            lang="en",
        ),
        None,
    )
    assert resp.reply_kind == "answer"
    assert "curriculum content overlap only (prerequisites unverified)" in resp.answer
    assert "Readiness: not confirmed" in resp.answer


def test_eligibility_distinguishes_no_rules_missing_unmet_and_documented_met():
    today = date(2027, 1, 1)
    # 1) Program with zero documented rules -> unknown (no_rules_documented), never eligible!
    upskilling_cand = _cand(
        "Machine Learning",
        "Upskilling",
        "https://www.nti.sci.eg/dey/pages/modules/2581.html",
        source_page_url="https://www.nti.sci.eg/dey/pages/modules/2581.html",
        qdrant_initiative_id="dey-upskilling-evening",
    )
    no_rule_prog = Program(
        id="upskilling",
        name_ar="رفع الكفاءة",
        name_en="Upskilling",
        kind="training",
        track="AI",
        apply_url="https://www.nti.sci.eg/apply",
        source_url="https://www.nti.sci.eg/dey/coursesev.php",
        approved=True,
    )
    s, r, m = _evaluate_candidate_eligibility(
        Profile(qualification="bachelor", field_of_study="computer_science"),
        upskilling_cand,
        {"upskilling": no_rule_prog},
        today,
    )
    assert s == "unknown" and r == "no_rules_documented" and m == ()

    # 2) Program with max_age -> missing_user_info when age missing, not_eligible when exceeded
    hireready_cand = _cand(
        "DataOps Engineering",
        "HireReady",
        "https://www.nti.sci.eg/dey/pages/modules/5523.html",
        source_page_url="https://www.nti.sci.eg/dey/pages/modules/5523.html",
    )
    age_prog = Program(
        id="hireready",
        name_ar="هاير ريدي",
        name_en="HireReady",
        kind="program",
        track="Tech",
        min_qualification="bachelor",
        max_age=25,
        apply_url="https://www.nti.sci.eg/apply",
        source_url="https://www.nti.sci.eg/dey/courses4m.php",
        approved=True,
    )
    s_miss, r_miss, m_miss = _evaluate_candidate_eligibility(
        Profile(qualification="bachelor"), hireready_cand, {"hireready": age_prog}, today
    )
    assert s_miss == "unknown" and r_miss == "missing_user_info" and m_miss == ("age",)

    s_fail, r_fail, m_fail = _evaluate_candidate_eligibility(
        Profile(qualification="bachelor", age=30), hireready_cand, {"hireready": age_prog}, today
    )
    assert s_fail == "not_eligible" and r_fail == "unmet_documented_rule" and "age" in m_fail

    s_met, r_met, _ = _evaluate_candidate_eligibility(
        Profile(qualification="bachelor", age=23), hireready_cand, {"hireready": age_prog}, today
    )
    assert s_met == "documented_rules_met" and r_met == "all_documented_rules_met"


def test_confirmed_facts_preserved_when_background_changes():
    ranker = _FixedRanker([_cand("DataOps Engineering", "HireReady", "https://www.nti.sci.eg/dey/pages/modules/5523.html")])
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker)
    held = {
        "profile": {
            "qualification": "undergraduate",
            "field_of_study": "computer_science",
            "skills": ["Python"],
            "interests": ["Data"],
            "goal": None,
            "age": None,
        },
        "no_skills": False,
        "experience_level": "project_work",
        "has_projects": True,
        "asks": 0,
        "asked_fields": ["qualification", "field_of_study"],
        "confirmed_fields": ["qualification", "field_of_study", "skills", "experience_level"],
        "clarification_attempts": {"qualification": 1},
        "recommended_tracks": [{"name": "Old Track"}],
    }
    _resp, updated = svc.run(
        ChatRequest(session_id="s6", message="I graduated in engineering", lang="en"),
        held,
    )
    # Changed facts updated, unrelated confirmed facts preserved
    assert updated["profile"]["qualification"] == "bachelor"
    assert updated["profile"]["field_of_study"] == "engineering"
    assert "Python" in updated["profile"]["skills"]
    assert updated["experience_level"] == "project_work"
    assert updated["has_projects"] is True


def test_safety_max_asks_prevents_infinite_loop_and_old_checkpoint_loads():
    ranker = _FixedRanker([_cand("DataOps Engineering", "HireReady", "https://www.nti.sci.eg/dey/pages/modules/5523.html")])
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker)
    state = {"profile": {"qualification": "bachelor"}, "asks": 0, "no_skills": False}
    for _ in range(5):
        resp, state = svc.run(ChatRequest(session_id="s7", message="مش متأكد", lang="ar"), state)
    # After at most SAFETY_MAX_ASKS=4 clarifying turns, must proceed to preliminary answer
    assert resp.reply_kind == "answer"
    assert "ترشيح مبدئي" in resp.answer


def test_arbitrary_llm_skills_respect_negation_question_interest_and_ownership():
    class _FixedSkillLLM:
        def __init__(self, skill: str):
            self.skill = skill

        def complete(self, system, messages, json_schema=None) -> str:
            return (
                f'{{"qualification": null, "age": null, "field_of_study": null, '
                f'"skills": ["{self.skill}"], "interests": [], "goal": null}}'
            )

    ranker = _FixedRanker([])
    # Negated / questioned arbitrary skills outside _KNOWN_SKILLS must never enter profile.skills
    for msg, skill in (
        ("I don't know Golang.", "Golang"),
        ("I haven't used PyTorch.", "PyTorch"),
        ("Is Rust required?", "Rust"),
        ("معنديش خبرة في PyTorch.", "PyTorch"),
        ("هل Golang مطلوب؟", "Golang"),
    ):
        svc = PersonalizationService(_FixedSkillLLM(skill), ranker=ranker)
        _resp, state = svc.run(ChatRequest(session_id="arb", message=msg, lang="en"), None)
        assert skill not in state["profile"]["skills"], f"{skill!r} leaked into skills for {msg!r}"

    # Learning intent must route arbitrary skill to interests, NOT skills
    svc_int = PersonalizationService(_FixedSkillLLM("Rust"), ranker=ranker)
    _resp_i, state_i = svc_int.run(
        ChatRequest(session_id="arb-int", message="نفسي أتعلم Rust.", lang="ar"), None
    )
    assert "Rust" not in state_i["profile"]["skills"]
    assert "Rust" in state_i["profile"]["interests"]

    # Explicit positive ownership must still keep the arbitrary skill
    svc_own = PersonalizationService(_FixedSkillLLM("Golang"), ranker=ranker)
    _resp_o, state_o = svc_own.run(
        ChatRequest(session_id="arb-own", message="I know Golang.", lang="en"), None
    )
    assert "Golang" in state_o["profile"]["skills"]


def test_multiturn_max_age_discovery_and_over_age_exclusion():
    age_prog = Program(
        id="hireready",
        name_ar="هاير ريدي",
        name_en="HireReady",
        kind="program",
        track="Tech",
        min_qualification="bachelor",
        max_age=25,
        apply_url="https://www.nti.sci.eg/apply",
        source_url="https://www.nti.sci.eg/dey/courses4m.php",
        approved=True,
    )
    track_url = "https://www.nti.sci.eg/dey/pages/modules/5523.html"
    ranker = _FixedRanker([_cand("DataOps Engineering", "HireReady", track_url, source_page_url=track_url)])
    svc = PersonalizationService(_EmptyLLM(), ranker=ranker, programs=[age_prog])

    # Turn 1: profile complete except age -> asks for age with 0 Qdrant calls
    resp1, s1 = svc.run(
        ChatRequest(
            session_id="age-flow",
            message="I am a computer science graduate, I know Python and built projects",
            lang="en",
        ),
        None,
    )
    assert resp1.reply_kind == "clarify"
    assert resp1.profile_missing == ["age"]
    assert ranker.calls == 0

    # Turn 2: user provides age 28 (> max_age=25) -> candidate excluded -> not_found
    resp2, s2 = svc.run(
        ChatRequest(session_id="age-flow", message="I am 28 years old", lang="en"),
        s1,
    )
    assert s2["profile"]["age"] == 28
    assert ranker.calls == 1
    assert resp2.reply_kind == "not_found"
    assert s2["recommended_tracks"] == []


def test_generic_application_goal_does_not_skip_interest_discovery():
    class _TwoTurnGoalLLM:
        def __init__(self):
            self.turn = 0

        def complete(self, system, messages, json_schema=None) -> str:
            self.turn += 1
            if self.turn == 1:
                return (
                    '{"qualification": null, "age": null, "field_of_study": null, '
                    '"skills": [], "interests": [], "goal": "أقدم على برنامج"}'
                )
            return (
                '{"qualification": "bachelor", "age": null, "field_of_study": "computer_science", '
                '"skills": [], "interests": [], "goal": null}'
            )

    ranker = _FixedRanker([])
    svc = PersonalizationService(_TwoTurnGoalLLM(), ranker=ranker)

    resp1, s1 = svc.run(
        ChatRequest(session_id="s1-goal", message="عايزة أقدم على برنامج", lang="ar"),
        None,
    )
    assert resp1.reply_kind == "clarify"
    assert s1["profile"]["goal"] == "أقدم على برنامج"
    assert ranker.calls == 0

    resp2, s2 = svc.run(
        ChatRequest(
            session_id="s1-goal",
            message="أنا خريجة حاسبات ومعلومات ومعنديش مهارات ومبتدئة",
            lang="ar",
        ),
        s1,
    )
    assert resp2.reply_kind == "clarify"
    assert resp2.profile_missing == ["interests"]
    assert ranker.calls == 0
    # Original goal is preserved, not cleared
    assert s2["profile"]["goal"] == "أقدم على برنامج"
    assert s2["no_skills"] is True
    assert s2["experience_level"] == "none"


def test_p2_s1_negated_practical_experience_never_produces_ready_state():
    track_url = "https://www.nti.sci.eg/dey/pages/modules/8211.html"
    ranker = _FixedRanker(
        [
            _cand(
                "AI For Business",
                "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
                track_url,
                source_page_url=track_url,
                evidence_tier="interest_guided",
                matched_prereq_skills=(),
                matched_content_skills=(),
                matched_interest_terms=("Data Analysis",),
                qdrant_initiative_id="dey-creativa",
            )
        ]
    )
    class _DataInterestLLM:
        def complete(self, system, messages, json_schema=None) -> str:
            return '{"qualification": null, "age": null, "field_of_study": null, "skills": [], "interests": ["Data Analysis"], "goal": null}'

    svc = PersonalizationService(_DataInterestLLM(), ranker=ranker)

    # Arabic beginner with negated practical experience
    resp_ar, s_ar = svc.run(
        ChatRequest(
            session_id="p2s1-ar",
            message="أنا خريج تجارة ومعنديش خبرة عملية ولسه مبتدئ ومش متأكد من مهاراتي ومهتم بتحليل البيانات",
            lang="ar",
        ),
        None,
    )
    assert s_ar["experience_level"] == "none"
    assert s_ar["has_projects"] is False
    assert resp_ar.reply_kind == "answer"
    assert "خبرتك العملية/مشاريعك" not in resp_ar.answer
    assert "خلفية أساسيات فقط" in resp_ar.answer

    # English beginner with negated practical experience
    _resp_en, s_en = svc.run(
        ChatRequest(
            session_id="p2s1-en",
            message="I am a commerce graduate, I have no practical experience and I am a beginner interested in Data Analysis",
            lang="en",
        ),
        None,
    )
    assert s_en["experience_level"] == "none"
    assert s_en["has_projects"] is False

    # Negated practical experience + separate positive project evidence MUST preserve project_work
    resp_mix, s_mix = svc.run(
        ChatRequest(
            session_id="p2s1-mix",
            message="أنا خريج حاسبات، معنديش خبرة عملية بس عملت مشروع Python",
            lang="ar",
        ),
        None,
    )
    assert s_mix["experience_level"] == "project_work"
    assert s_mix["has_projects"] is True
    assert "Python" in s_mix["profile"]["skills"]


def test_p2_s5_scope_aware_skill_negation_preserves_python_with_no_projects():
    track_url = "https://www.nti.sci.eg/dey/pages/modules/8211.html"
    ranker = _FixedRanker(
        [
            _cand(
                "AI For Business",
                "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
                track_url,
                source_page_url=track_url,
                evidence_tier="partial_prereq",
                prereq_total_count=3,
                prereq_matched_unit_count=1,
                matched_prereq_skills=("Python",),
                matched_content_skills=("Python",),
                qdrant_initiative_id="dey-creativa",
            )
        ]
    )
    class _CSGradLLM:
        def complete(self, system, messages, json_schema=None) -> str:
            return '{"qualification": "bachelor", "age": null, "field_of_study": "computer_science", "skills": ["Python"], "interests": ["Data Analysis"], "goal": null}'

    svc = PersonalizationService(_CSGradLLM(), ranker=ranker)

    # Arabic: "بدون مشاريع" must NOT block "Python"
    resp_ar, s_ar = svc.run(
        ChatRequest(
            session_id="p2s5-ar",
            message="أنا خريج حاسبات ومعلومات، درست أساسيات Python بدون مشاريع ومهتم بتحليل البيانات",
            lang="ar",
        ),
        None,
    )
    assert "Python" in s_ar["profile"]["skills"]
    assert s_ar["experience_level"] == "studied_basics"
    assert s_ar["has_projects"] is False
    assert resp_ar.reply_kind == "answer"
    assert "خلفية أساسيات فقط" in resp_ar.answer
    assert "خبرتك العملية/مشاريعك" not in resp_ar.answer

    # English: "with no projects" must NOT block "Python"
    resp_en, s_en = svc.run(
        ChatRequest(
            session_id="p2s5-en",
            message="I am a computer science graduate, I studied Python basics with no projects",
            lang="en",
        ),
        None,
    )
    assert "Python" in s_en["profile"]["skills"]
    assert s_en["experience_level"] == "studied_basics"
    assert s_en["has_projects"] is False
    assert "studied basics only" in resp_en.answer

    # Direct negation AFTER skill name must still block it
    _r_after_ar, s_after_ar = svc.run(
        ChatRequest(session_id="neg-after-ar", message="Python مش بعرفها", lang="ar"),
        None,
    )
    assert "Python" not in s_after_ar["profile"]["skills"]

    _r_after_en, s_after_en = svc.run(
        ChatRequest(session_id="neg-after-en", message="Python not familiar", lang="en"),
        None,
    )
    assert "Python" not in s_after_en["profile"]["skills"]


def test_p2_s5_llm_returning_python_with_post_negation_is_rejected():
    class _PythonLLM:
        def complete(self, system, messages, json_schema=None) -> str:
            return '{"qualification": null, "age": null, "field_of_study": null, "skills": ["Python"], "interests": [], "goal": null}'

    svc = PersonalizationService(_PythonLLM(), ranker=_FixedRanker([]))
    _resp, state = svc.run(
        ChatRequest(session_id="llm-post-neg", message="Python مش بعرفها", lang="ar"),
        None,
    )
    assert "Python" not in state["profile"]["skills"]


def test_recommendation_progress_with_only_recommended_tracks_does_not_raise_keyerror():
    svc = PersonalizationService(_EmptyLLM(), ranker=_FixedRanker([]))
    held = {
        "recommended_tracks": [
            {
                "name": "AI For Business",
                "initiative": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
                "qdrant_initiative_id": "dey-creativa",
                "catalog_track_id": "creativa-ai-for-business",
            }
        ]
    }
    resp, state = svc.run(
        ChatRequest(session_id="no-profile-key", message="اه ياريت", lang="ar"),
        held,
    )
    assert resp.reply_kind == "clarify"
    assert resp.profile_missing == ["qualification"]
    assert state["profile"]["qualification"] is None


# --- Fix 1: Field-of-study clarification retry (distinct retry then move on) ---


def test_field_of_study_retry_is_distinct_then_moves_to_next_field():
    class _StudentAILLM:
        def __init__(self):
            self.turn = 0

        def complete(self, system, messages, json_schema=None) -> str:
            self.turn += 1
            if self.turn == 1:
                return (
                    '{"qualification": "undergraduate", "age": null, "field_of_study": null, '
                    '"skills": [], "interests": ["AI"], "goal": null}'
                )
            return (
                '{"qualification": null, "age": null, "field_of_study": null, '
                '"skills": [], "interests": [], "goal": null}'
            )

    svc = PersonalizationService(_StudentAILLM(), ranker=_FixedRanker([]))

    # Turn 1: student with AI interest -> asks field_of_study with student wording
    resp1, s1 = svc.run(ChatRequest(session_id="fos-retry", message="أنا طالبة وبدرس AI", lang="ar"), None)
    assert resp1.reply_kind == "clarify"
    assert resp1.profile_missing == ["field_of_study"]
    assert resp1.answer == "بتدرسي في كلية إيه؟"
    assert s1["profile"]["qualification"] == "undergraduate"
    assert s1["profile"]["field_of_study"] is None
    assert s1["clarification_attempts"]["field_of_study"] == 1

    # Turn 2: vague/repeated "AI" -> distinct explanatory retry, keeps qualification
    resp2, s2 = svc.run(ChatRequest(session_id="fos-retry", message="مانا قولت بدرس AI", lang="ar"), s1)
    assert resp2.reply_kind == "clarify"
    assert resp2.profile_missing == ["field_of_study"]
    assert resp2.answer != resp1.answer
    assert "اسم الكلية أو التخصص الأكاديمي" in resp2.answer
    assert s2["profile"]["qualification"] == "undergraduate"
    assert s2["profile"]["field_of_study"] is None
    assert s2["clarification_attempts"]["field_of_study"] == 2

    # Turn 3: "مانا قولت درست AI." -> MUST NOT become field_of_study="other", proceeds without repeating field_of_study
    resp3, s3 = svc.run(ChatRequest(session_id="fos-retry", message="مانا قولت درست AI.", lang="ar"), s2)
    assert resp3.profile_missing != ["field_of_study"]
    assert s3["profile"]["qualification"] == "undergraduate"
    assert s3["profile"]["field_of_study"] is None
    assert "field_of_study" not in s3["confirmed_fields"]
    assert s3["clarification_attempts"]["field_of_study"] == 2


def test_field_of_study_extraction_rejects_standalone_studied_verb_and_keeps_faculties():
    from app.chat.profile import extract_profile

    class _NoopLLM:
        def complete(self, system, messages, json_schema=None) -> str:
            return '{"qualification": null, "age": null, "field_of_study": null, "skills": [], "interests": [], "goal": null}'

    # Studying a technical topic must NOT produce field_of_study="other"
    for msg in ("بدرس AI", "مانا قولت درست AI"):
        prof = extract_profile(msg, Profile(), _NoopLLM())
        assert prof.field_of_study is None, f"Expected None for {msg!r}, got {prof.field_of_study!r}"

    # Legitimate academic faculties must still be extracted accurately
    assert extract_profile("حاسبات ومعلومات", Profile(), _NoopLLM()).field_of_study == "computer_science"
    assert extract_profile("هندسة", Profile(), _NoopLLM()).field_of_study == "engineering"
    assert extract_profile("علوم", Profile(), _NoopLLM()).field_of_study == "science"
    assert extract_profile("تجارة", Profile(), _NoopLLM()).field_of_study == "commerce"


def test_negated_faculty_mentions_never_become_other_while_real_faculties_work():
    from app.chat.profile import extract_profile

    class _FixedFieldLLM:
        def __init__(self, fos: str | None):
            self.fos = fos

        def complete(self, system, messages, json_schema=None) -> str:
            fos_json = f'"{self.fos}"' if self.fos is not None else "null"
            return (
                f'{{"qualification": null, "age": null, "field_of_study": {fos_json}, '
                f'"skills": [], "interests": [], "goal": null}}'
            )

    # Negated / declined / forgotten faculty mentions MUST return None even if LLM proposes "other"
    for msg in (
        "أنا درست AI ومش بقول اسم الكلية",
        "مش هقول اسم الكلية، أنا درست Python",
        "مش فاكرة اسم الكلية",
        "أنا مش عارفة اسم التخصص",
        "I am not saying my faculty name",
    ):
        assert extract_profile(msg, Profile(), _FixedFieldLLM(None)).field_of_study is None, msg
        assert extract_profile(msg, Profile(), _FixedFieldLLM("other")).field_of_study is None, msg

    # Real academic faculties MUST still be extracted properly
    assert extract_profile("درست في كلية تجارة", Profile(), _FixedFieldLLM("commerce")).field_of_study == "commerce"
    assert extract_profile("خريجة كلية حاسبات ومعلومات", Profile(), _FixedFieldLLM("computer_science")).field_of_study == "computer_science"
    assert extract_profile("أنا في كلية هندسة", Profile(), _FixedFieldLLM("engineering")).field_of_study == "engineering"
    assert extract_profile("درست في كلية سياحة وفنادق", Profile(), _FixedFieldLLM("other")).field_of_study == "other"
    assert extract_profile("درست في كلية سياحة وفنادق", Profile(), _FixedFieldLLM(None)).field_of_study == "other"

    # Full multi-turn flow: negated faculty mention must NOT confirm field_of_study="other"
    svc = PersonalizationService(_FixedFieldLLM(None), ranker=_FixedRanker([]))
    r1, s1 = svc.run(ChatRequest(session_id="neg-fos-flow", message="أنا طالبة.", lang="ar"), None)
    assert r1.reply_kind == "clarify"
    assert r1.profile_missing == ["field_of_study"]
    assert s1["profile"]["qualification"] == "undergraduate"

    r2, s2 = svc.run(ChatRequest(session_id="neg-fos-flow", message="أنا درست AI ومش بقول اسم الكلية", lang="ar"), s1)
    assert r2.reply_kind == "clarify"
    assert r2.profile_missing == ["field_of_study"]
    assert s2["profile"]["field_of_study"] is None
    assert "field_of_study" not in s2["confirmed_fields"]
    assert s2["clarification_attempts"]["field_of_study"] == 2
    assert s2["profile"]["qualification"] == "undergraduate"

    r3, s3 = svc.run(ChatRequest(session_id="neg-fos-flow", message="مش فاكرة اسم الكلية", lang="ar"), s2)
    assert r3.profile_missing != ["field_of_study"]
    assert s3["profile"]["field_of_study"] is None
    assert "field_of_study" not in s3["confirmed_fields"]
    assert s3["profile"]["qualification"] == "undergraduate"


def test_catalog_ai_interest_classification_on_real_chunks():
    import json
    from collections import defaultdict
    from pathlib import Path

    chunks_path = Path(__file__).resolve().parents[2] / "data" / "chunked" / "chunks.jsonl"
    if not chunks_path.exists():
        return

    by_track: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with chunks_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("record_type") == "track":
                by_track[(rec.get("initiative_id") or "", rec.get("track_name") or "")].append(rec)

    profile = Profile(qualification="bachelor", field_of_study="computer_science", interests=["AI"])

    must_be_direct = [
        ("dey-creativa", "AI For Business"),
        ("nti-summer-training", "AI For Business"),
        ("nti-huawei-eta", "Artificial Intelligence (AI)"),
        ("dey-hireready", "AIOps Engineer"),
        ("nti-summer-training", "Computer Vision"),
    ]
    must_not_be_direct = [
        ("dey-creativa", "Video Production and Editing"),
        ("dey-upskilling-evening", "RTOS and Automotive"),
        ("dey-upskilling-evening", "C and Embedded C programming"),
        ("dey-upskilling-evening", "Embedded Linux"),
        ("dey-upskilling-evening", "Internet of Things (IoT)"),
        ("nti-summer-training", "MEAN-Stack Web Development"),
    ]

    for key in must_be_direct:
        recs = by_track[key]
        cands = candidates_from_hits(recs, profile=profile)
        assert len(cands) == 1, f"Expected 1 candidate for {key}"
        assert cands[0].evidence_tier == "interest_guided", f"{key} got {cands[0].evidence_tier}"

    for key in must_not_be_direct:
        recs = by_track[key]
        cands = candidates_from_hits(recs, profile=profile)
        assert len(cands) == 1, f"Expected 1 candidate for {key}"
        assert cands[0].evidence_tier != "interest_guided", (
            f"{key} was falsely promoted to interest_guided"
        )


def test_beginner_answer_to_skills_question_confirms_no_skills_with_exceptions():
    class _StudentCSAILLM:
        def __init__(self):
            self.turn = 0

        def complete(self, system, messages, json_schema=None) -> str:
            self.turn += 1
            if self.turn == 1:
                return (
                    '{"qualification": "undergraduate", "age": null, "field_of_study": "computer_science", '
                    '"skills": [], "interests": ["AI"], "goal": null}'
                )
            return '{"qualification": null, "age": null, "field_of_study": null, "skills": [], "interests": [], "goal": null}'

    # 1-3: Skills question -> "مبتدئ", "أنا مبتدئة", "beginner" confirm no_skills and do NOT repeat skills
    for reply, lang in (("مبتدئ", "ar"), ("أنا مبتدئة", "ar"), ("beginner", "en")):
        svc = PersonalizationService(_StudentCSAILLM(), ranker=_FixedRanker([]))
        r1, s1 = svc.run(
            ChatRequest(session_id=f"beg-{reply}", message="أنا طالبة في كلية حاسبات ومعلومات ومهتمة بالـAI.", lang=lang),
            None,
        )
        assert r1.reply_kind == "clarify"
        assert r1.profile_missing == ["skills"]

        r2, s2 = svc.run(ChatRequest(session_id=f"beg-{reply}", message=reply, lang=lang), s1)
        assert s2["no_skills"] is True, reply
        assert s2["experience_level"] == "none", reply
        assert "skills" in s2["confirmed_fields"], reply
        assert r2.profile_missing != ["skills"], reply

    # 4: Skills question -> "مبتدئ وبعرف Python" preserves Python and keeps no_skills=False
    svc4 = PersonalizationService(_StudentCSAILLM(), ranker=_FixedRanker([]))
    _r1_4, s1_4 = svc4.run(
        ChatRequest(session_id="beg-py", message="أنا طالبة في كلية حاسبات ومعلومات ومهتمة بالـAI.", lang="ar"),
        None,
    )
    _r2_4, s2_4 = svc4.run(ChatRequest(session_id="beg-py", message="مبتدئ وبعرف Python", lang="ar"), s1_4)
    assert "Python" in s2_4["profile"]["skills"]
    assert s2_4["no_skills"] is False
    assert s2_4["experience_level"] == "beginner_skills"

    # 5: Skills question -> "مبتدئة وعندي أساسيات Python" preserves Python and studied_basics
    svc5 = PersonalizationService(_StudentCSAILLM(), ranker=_FixedRanker([]))
    _r1_5, s1_5 = svc5.run(
        ChatRequest(session_id="beg-basics", message="أنا طالبة في كلية حاسبات ومعلومات ومهتمة بالـAI.", lang="ar"),
        None,
    )
    _r2_5, s2_5 = svc5.run(
        ChatRequest(session_id="beg-basics", message="مبتدئة وعندي أساسيات Python", lang="ar"), s1_5
    )
    assert "Python" in s2_5["profile"]["skills"]
    assert s2_5["no_skills"] is False
    assert s2_5["experience_level"] == "studied_basics"

    # 6: Initial message "أنا مبتدئ" without a preceding skills question does NOT assume no_skills=True
    svc6 = PersonalizationService(_EmptyLLM(), ranker=_FixedRanker([]))
    _r_init, s_init = svc6.run(ChatRequest(session_id="beg-init", message="أنا مبتدئ", lang="ar"), None)
    assert s_init["no_skills"] is False
    assert s_init["experience_level"] == "none"

    # 7: Explicit no-skills wording still works
    svc7 = PersonalizationService(_StudentCSAILLM(), ranker=_FixedRanker([]))
    _r1_7, s1_7 = svc7.run(
        ChatRequest(session_id="beg-exp", message="أنا طالبة في كلية حاسبات ومعلومات ومهتمة بالـAI.", lang="ar"),
        None,
    )
    r2_7, s2_7 = svc7.run(
        ChatRequest(
            session_id="beg-exp",
            message="مبتدئة، معنديش خبرة سابقة في أي أدوات أو مهارات تقنية",
            lang="ar",
        ),
        s1_7,
    )
    assert s2_7["no_skills"] is True
    assert s2_7["experience_level"] == "none"
    assert "skills" in s2_7["confirmed_fields"]
    assert r2_7.profile_missing != ["skills"]

    # 8: Later message introducing Python after earlier no_skills clears no_skills and keeps Python
    svc8 = PersonalizationService(_StudentCSAILLM(), ranker=_FixedRanker([]))
    _r1_8, s1_8 = svc8.run(
        ChatRequest(session_id="beg-later-py", message="أنا طالبة في كلية حاسبات ومعلومات ومهتمة بالـAI.", lang="ar"),
        None,
    )
    _r2_8, s2_8 = svc8.run(ChatRequest(session_id="beg-later-py", message="مبتدئ", lang="ar"), s1_8)
    assert s2_8["no_skills"] is True
    _r3_8, s3_8 = svc8.run(ChatRequest(session_id="beg-later-py", message="عندي أساسيات Python", lang="ar"), s2_8)
    assert s3_8["no_skills"] is False
    assert "Python" in s3_8["profile"]["skills"]
    assert s3_8["experience_level"] == "studied_basics"


# --- Fix 2: Qualification-aware field_of_study wording (AR & EN) ---


def test_field_of_study_wording_adapts_to_all_qualifications_ar_and_en():
    # Undergraduate (student)
    assert _question_for_field("field_of_study", "ar", "undergraduate") == "بتدرسي في كلية إيه؟"
    assert _question_for_field("field_of_study", "en", "undergraduate") == "What faculty or major are you studying?"

    # Graduates (bachelor, master, phd, technical_diploma)
    for qual in ("bachelor", "master", "phd", "technical_diploma"):
        assert _question_for_field("field_of_study", "ar", qual) == "اتخرجتي من كلية إيه؟"
        assert _question_for_field("field_of_study", "en", qual) == "What faculty or major did you graduate from?"

    # Secondary / unknown keep general wording
    for qual in ("secondary", None):
        assert _question_for_field("field_of_study", "ar", qual) == "بتدرس إيه أو اتخرجت من إيه؟"
        assert _question_for_field("field_of_study", "en", qual) == "What do you study, or what did you graduate in?"

    # Retry wording overrides qualification-specific wording
    assert "اسم الكلية أو التخصص الأكاديمي" in _question_for_field(
        "field_of_study", "ar", "undergraduate", is_retry=True
    )
    assert "faculty or academic major" in _question_for_field(
        "field_of_study", "en", "bachelor", is_retry=True
    )


# --- Fix 3: Direct vs. incidental program relevance ---


def test_interest_relevance_distinguishes_direct_from_incidental():
    # Direct: interest in track name
    assert (
        _interest_match_kind("AI", "AI For Business", "i-Lance Tracks", "", "Covers business automation.")
        == "direct"
    )
    assert (
        _interest_match_kind("AI", "Artificial Intelligence (AI)", "DEY", "", "Core AI concepts.")
        == "direct"
    )

    # Incidental: Video Production and Editing mentioning AI only as an auxiliary editing tool
    assert (
        _interest_match_kind(
            "AI",
            "Video Production and Editing",
            "i-Lance Tracks",
            "Basic computer skills.",
            "* Camera basics.\n* Using AI Technology in Video and Audio Editing.",
        )
        == "incidental"
    )
    assert (
        _interest_match_kind(
            "AI",
            "Graphic Design Essentials",
            "Design",
            "",
            "Includes AI-powered background removal for product photos.",
        )
        == "incidental"
    )

    # Direct: concise AI track mentioning AI once centrally (NOT auxiliary-tool)
    assert (
        _interest_match_kind(
            "AI",
            "Future Tech Track",
            "DEY",
            "",
            "Learn applied AI foundations in one intensive module.",
        )
        == "direct"
    )
    # Direct: AI-powered / Using AI when paired with core AI/ML learning objectives
    assert (
        _interest_match_kind(
            "AI",
            "Applied Analytics Track",
            "DEY",
            "",
            "Build AI-powered predictive analytics and machine learning models.",
        )
        == "direct"
    )

    # End-to-end evidence tier check via candidates_from_hits:
    # Video Production and Editing must NOT be promoted to interest_guided for AI interest.
    profile = Profile(qualification="bachelor", field_of_study="computer_science", interests=["AI"])
    cands = candidates_from_hits(
        [
            {
                "record_type": "track",
                "initiative_id": "dey-creativa",
                "initiative": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
                "track_code": "8204",
                "track_name": "Video Production and Editing",
                "category": "i-Lance Tracks",
                "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8204.html",
                "score": 0.90,
                "scraped_at": "2026-12-16",
                "text": "Program: DEY\nTrack: Video Production and Editing\n* Using AI Technology in Video and Audio Editing.",
            },
            {
                "record_type": "track",
                "initiative_id": "dey-creativa",
                "initiative": "Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
                "track_code": "8211",
                "track_name": "AI For Business",
                "category": "i-Lance Tracks",
                "source_page_url": "https://www.nti.sci.eg/dey/pages/modules/8211.html",
                "score": 0.80,
                "scraped_at": "2026-12-16",
                "text": "Program: DEY\nTrack: AI For Business\nApplied AI for business decisions.",
            },
        ],
        profile=profile,
    )
    by_name = {c.name: c for c in cands}
    assert by_name["AI For Business"].evidence_tier == "interest_guided"
    assert by_name["Video Production and Editing"].evidence_tier == "insufficient"
    assert cands[0].name == "AI For Business"


