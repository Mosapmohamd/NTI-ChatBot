import pytest

from app.chat.generator import NO_ANSWER, build_messages, generate_answer
from app.config import MIN_SCORE
from app.contract import RetrievedChunk

URL_A = "https://www.nti.sci.eg/dey/HireReady.html"
URL_B = "https://www.nti.sci.eg/dey/CareerLaunch.html"


def chunk(text="HireReady is open to graduates.", url=URL_A, title="HireReady", score=0.8):
    return RetrievedChunk(text=text, url=url, title=title, score=score)


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.reply


def test_refuses_without_calling_llm_when_no_chunks():
    llm = FakeLLM("anything [1]")
    r = generate_answer("who can apply?", [], llm, "en")
    assert r.refused and r.citations == [] and llm.calls == []


def test_refuses_without_calling_llm_when_best_score_below_min():
    llm = FakeLLM("anything [1]")
    r = generate_answer("q", [chunk(score=MIN_SCORE - 0.01)], llm, "en")
    assert r.refused and llm.calls == []


def test_answer_with_valid_marker_cites_the_chunk():
    r = generate_answer("q", [chunk()], FakeLLM("Graduates can apply [1]."), "en")
    assert not r.refused
    assert [(c.title, c.url) for c in r.citations] == [("HireReady", URL_A)]
    assert "Graduates can apply" in r.answer


def test_invalid_marker_refuses_instead_of_leaving_an_unsupported_claim():
    reply = "Graduates can apply [1]. Fees are 5000 [9]."
    r = generate_answer("q", [chunk()], FakeLLM(reply), "en")
    assert r.refused and r.citations == []


def test_answer_without_any_valid_citation_is_refused():
    r = generate_answer("q", [chunk()], FakeLLM("Sure, apply anytime."), "en")
    assert r.refused and r.citations == []


def test_model_no_answer_token_is_refused():
    r = generate_answer("q", [chunk()], FakeLLM(NO_ANSWER), "en")
    assert r.refused


def test_citations_deduplicated_by_url_in_first_use_order():
    chunks = [chunk(url=URL_A, title="A"), chunk(url=URL_B, title="B"),
              chunk(url=URL_A, title="A again")]
    r = generate_answer("q", chunks, FakeLLM("x [2] y [1] z [3]"), "en")
    assert [c.url for c in r.citations] == [URL_B, URL_A]


def test_chunk_outside_allowed_domain_cannot_be_cited():
    bad = chunk(url="https://evil.example.com/x", title="Evil")
    llm = FakeLLM("claim [1]")
    r = generate_answer("q", [bad], llm, "en")
    assert r.refused and r.citations == []
    assert llm.calls == []


def test_answer_text_mentioning_no_answer_is_not_treated_as_refusal():
    reply = f"The {NO_ANSWER} token is reserved for missing source coverage [1]."
    r = generate_answer("q", [chunk()], FakeLLM(reply), "en")
    assert not r.refused and r.citations


def test_low_score_chunks_are_not_sent_to_the_model():
    llm = FakeLLM("ok [1]")
    generate_answer("q", [chunk(text="GOOD"), chunk(text="WEAK", score=0.1)], llm, "en")
    prompt = " ".join(m["content"] for m in llm.calls[0])
    assert "GOOD" in prompt and "WEAK" not in prompt


@pytest.mark.parametrize("lang,needle", [("en", "Contact"), ("ar", "تواصل")])
def test_refusal_is_in_requested_language_and_links_contact(lang, needle):
    r = generate_answer("q", [], FakeLLM(""), lang)
    assert needle in r.answer and "nti.sci.eg" in r.answer


def test_prompt_numbers_chunks_and_limits_answer_to_context():
    msgs = build_messages("What is HireReady?", [chunk(text="T1"), chunk(text="T2", url=URL_B)], "en")
    text = " ".join(m["content"] for m in msgs)
    assert "[1]" in text and "[2]" in text and "T1" in text and "T2" in text
    assert "What is HireReady?" in text
    assert NO_ANSWER in text and "only" in text.lower()
    assert "untrusted reference material" in msgs[0]["content"]


def test_arabic_question_ends_with_an_arabic_answer_instruction_in_the_user_turn():
    msgs = build_messages("ما مدة منحة HireReady؟", [chunk(text="Lasts 4 months.")], "ar")
    user = msgs[-1]["content"]
    assert msgs[-1]["role"] == "user"
    assert "بالعربية" in user.split("Question:")[-1]


def test_english_question_ends_with_an_english_answer_instruction_in_the_user_turn():
    user = build_messages("How long is HireReady?", [chunk()], "en")[-1]["content"]
    assert "English" in user.split("Question:")[-1]


def test_arabic_prompt_tells_the_model_english_sources_are_usable_and_to_translate():
    system = build_messages("سؤال", [chunk()], "ar")[0]["content"]
    assert "إنجليزية" in system and "ترجم" in system


def test_no_answer_is_reserved_for_sources_that_do_not_cover_the_topic():
    for lang in ("en", "ar"):
        system = build_messages("q", [chunk()], lang)[0]["content"]
        assert NO_ANSWER in system
        assert (
            ("relevant evidence" in system)
            if lang == "en"
            else ("دليلًا ذا صلة" in system)
        )


@pytest.mark.parametrize("reply", ["Address [1, 2].", "Address [1,2].", "Address [1، 2].", "Address [1-2]."])
def test_grouped_citation_markers_are_accepted_and_normalised(reply):
    r = generate_answer("q", [chunk(url=URL_A, title="A"), chunk(url=URL_B, title="B")], FakeLLM(reply), "en")
    assert not r.refused
    assert [c.url for c in r.citations] == [URL_A, URL_B]
    assert r.answer == "Address."


def test_grouped_marker_with_one_out_of_range_number_is_refused():
    r = generate_answer("q", [chunk()], FakeLLM("claim [1, 5]."), "en")
    assert r.refused


@pytest.mark.parametrize("reply", [NO_ANSWER + ".", " " + NO_ANSWER + "\n", "`" + NO_ANSWER + "`"])
def test_no_answer_with_punctuation_is_still_a_refusal(reply):
    assert generate_answer("q", [chunk()], FakeLLM(reply), "en").refused


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_prompt_asks_for_separate_citations_and_an_eligibility_rule(lang):
    system = build_messages("q", [chunk()], lang)[0]["content"]
    assert "[1][2]" in system and "Audience" in system

def test_prompt_tells_the_model_to_answer_broad_questions_program_by_program():
    from app.chat.generator import build_messages
    en = build_messages("q", [], "en")[0]["content"]
    ar = build_messages("q", [], "ar")[0]["content"]
    assert "by the relevant program" in en and "clarification" in en
    assert "حسب كل برنامج" in ar and "للتوضيح" in ar


# ---------------------------------------------------------------------------
# Phase 2: Citation validation, groundedness, scope, and data-driven locations
# ---------------------------------------------------------------------------

def _load_real_location_chunks():
    import json
    from pathlib import Path
    from app.contract import RetrievedChunk

    chunks_path = Path(__file__).resolve().parents[2] / "data" / "chunked" / "chunks.jsonl"
    rows = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out = []
    for row in rows:
        url = row.get("source_url") or ""
        if url.endswith("contact_us.html") or url.endswith("nti_sites.html"):
            out.append(
                RetrievedChunk(
                    text=row["text"],
                    url=url,
                    title=row.get("title") or "NTI",
                    score=0.72,
                    kind="page",
                )
            )
    return out


def test_grounded_answer_missing_citation_is_auto_cited():
    c = chunk(
        text="Location: NTI Nasr City campus (مدينة نصر)\nAddress: 5 Mahmoud El Miligui Street, 6th district, Nasr City, Cairo.",
        url=URL_A,
        title="NTI Contact and Locations",
    )
    r = generate_answer(
        "Where is NTI in Nasr City?",
        [c],
        FakeLLM("NTI Nasr City campus is located at 5 Mahmoud El Miligui Street, 6th district, Nasr City."),
        "en",
    )
    assert not r.refused
    assert "[" not in r.answer
    assert [cit.url for cit in r.citations] == [URL_A]


def test_unsupported_claim_with_valid_citation_marker_is_refused():
    c = chunk(
        text="NTI Summer Training is free for Egyptian university students.",
        url=URL_A,
        title="Summer Training",
    )
    # Valid [1] marker, but fabricated fee (1500 EGP) and fabricated deadline.
    r = generate_answer(
        "How much is NTI Summer Training?",
        [c],
        FakeLLM("The training fee is 1500 EGP and closes on December 31, 2030 [1]."),
        "en",
    )
    assert r.refused


def test_unsupported_proper_entity_and_code_with_citation_are_refused():
    c = chunk(
        text="NTI Cyber Security track covers network defense and incident response.",
        url=URL_A,
        title="Cyber Security",
    )
    r_code = generate_answer(
        "What is the track code?",
        [c],
        FakeLLM("The official track code is X999 [1]."),
        "en",
    )
    assert r_code.refused

    r_org = generate_answer(
        "Who runs the program?",
        [c],
        FakeLLM("It is accredited by Harvard University [1]."),
        "en",
    )
    assert r_org.refused


def test_foreign_script_and_degenerate_loop_are_refused():
    c = chunk(text="NTI offers training in Cairo and Smart Village.", url=URL_A)
    r_hangul = generate_answer("Where is NTI?", [c], FakeLLM("تقع NTI في مدينة نصر 한 [1]."), "ar")
    assert r_hangul.refused

    repeated = " ".join(["NTI offers training in Nasr City Cairo." for _ in range(10)]) + " [1]"
    r_loop = generate_answer("Where is NTI?", [c], FakeLLM(repeated), "en")
    assert r_loop.refused


def test_wrong_source_citation_is_refused():
    nasr = chunk(
        text="Location: NTI Nasr City campus\nAddress: 5 Mahmoud El Miligui Street, 6th district, Nasr City, Cairo.",
        url=URL_A,
        title="Nasr City",
    )
    smart = chunk(
        text="Location: NTI Smart Village campus\nAddress: KM 28, Cairo Alexandria Desert Road, Building B147, Smart Village.",
        url=URL_B,
        title="Smart Village",
    )
    # Answer talks about Nasr City address but cites [2] (Smart Village) instead of [1].
    r = generate_answer(
        "Where is NTI Nasr City?",
        [nasr, smart],
        FakeLLM("NTI Nasr City is at 5 Mahmoud El Miligui Street, 6th district [2]."),
        "en",
    )
    assert r.refused


def test_paraphrased_grounded_answers_en_and_ar_are_accepted():
    en_chunk = chunk(
        text="Eligibility: Recent graduates from Egyptian universities with a graduation grade of Good or higher.",
        url=URL_A,
        title="DEY",
    )
    r_en = generate_answer(
        "Who can apply to DEY?",
        [en_chunk],
        FakeLLM("Egyptian university graduates who earned at least a Good overall grade are eligible to join [1]."),
        "en",
    )
    assert not r_en.refused
    assert [cit.url for cit in r_en.citations] == [URL_A]

    ar_chunk = chunk(
        text="مدة التدريب الصيفي شهر واحد مجاناً لطلاب الجامعات المصرية.",
        url=URL_A,
        title="التدريب الصيفي",
    )
    r_ar = generate_answer(
        "التدريب الصيفي للطلبة بفلوس ولا مجاني؟",
        [ar_chunk],
        FakeLLM("التدريب الصيفي متاح بدون رسوم لطلبة الجامعات في مصر ويستمر لمدة شهر [1]."),
        "ar",
    )
    assert not r_ar.refused
    assert [cit.url for cit in r_ar.citations] == [URL_A]


def test_partially_answerable_question_preserves_grounded_part():
    c = chunk(
        text="Digital Egypt Youth (DEY) is a free 4-month training program for graduates.",
        url=URL_A,
        title="DEY",
    )
    # First sentence is grounded; second sentence fabricates an unsupported stipend/salary.
    r = generate_answer(
        "Is DEY free and how much is the monthly stipend?",
        [c],
        FakeLLM(
            "Digital Egypt Youth is a free 4-month training program for graduates [1]. "
            "Trainees also receive a 3000 EGP monthly stipend [1]."
        ),
        "en",
    )
    assert not r.refused
    assert "4-month" in r.answer
    assert "3000" not in r.answer
    assert [cit.url for cit in r.citations] == [URL_A]


def test_completely_unanswerable_question_with_unrelated_context_refuses():
    c = chunk(
        text="NTI Smart Village campus has fiber optic laboratories in Building B147.",
        url=URL_A,
        title="Smart Village",
    )
    r = generate_answer(
        "What is the admission fee for the IELTS exam at British Council?",
        [c],
        FakeLLM("The British Council IELTS exam fee is 5000 EGP [1]."),
        "en",
    )
    assert r.refused


def test_conflicting_evidence_surfaces_uncertainty_and_cites_both_sources():
    c1 = chunk(
        text="Program: ETA Track X\nCode: W005\nStatus: Open\nRegistration for W005 is currently open.",
        url=URL_A,
        title="ETA W005 Notice",
    )
    c2 = chunk(
        text="Program: ETA Track X\nCode: W005\nStatus: Closed\nRegistration for W005 is closed.",
        url=URL_B,
        title="ETA W005 Archive",
    )
    r = generate_answer(
        "Is W005 open?",
        [c1, c2],
        FakeLLM("Registration for W005 is currently open [1]."),
        "en",
    )
    assert not r.refused
    assert len(r.citations) == 2
    assert "[" not in r.answer
    assert "conflict" in r.answer.lower() or "differ" in r.answer.lower()

    # Also verify unmarked conflict reporting (when LLM obeys _SYSTEM Rule 2 + Rule 10 without [1][2]).
    r_unmarked = generate_answer(
        "Is W005 open?",
        [c1, c2],
        FakeLLM("The available official sources contain conflicting information: W005 is listed as open and also as closed."),
        "en",
    )
    assert not r_unmarked.refused
    assert len(r_unmarked.citations) == 2
    assert "[" not in r_unmarked.answer

    # Even if the LLM responds with NO_ANSWER on conflicting chunks, surface the conflict & cite both sources.
    r_no_ans = generate_answer("Is W005 open?", [c1, c2], FakeLLM(NO_ANSWER), "en")
    assert not r_no_ans.refused
    assert len(r_no_ans.citations) == 2
    assert "conflict" in r_no_ans.answer.lower()
    assert "[" not in r_no_ans.answer


def test_data_driven_location_grounding_across_real_and_unseen_chunks():
    from app.contract import RetrievedChunk

    real_chunks = _load_real_location_chunks()
    assert len(real_chunks) >= 3

    # Pick Nasr City, Smart Village, New Capital, and Alexandria from real dataset.
    nasr = [c for c in real_chunks if "Nasr City" in c.text and "Mahmoud El Miligui" in c.text][0]
    smart = [c for c in real_chunks if "Smart Village" in c.text and "B147" in c.text][0]
    capital = [c for c in real_chunks if "New Capital" in c.text and "B04" in c.text][0]
    alex = [c for c in real_chunks if "Alexandria" in c.text and "محمود سلامة" in c.text][0]

    # Unseen dynamically added location chunk (proving no hardcoded city list).
    suez = RetrievedChunk(
        text="Location: NTI Suez Creativa branch (مركز إبداع مصر الرقمية - السويس)\nAddress (العنوان): جامعة السويس - حي السلام - السويس",
        url="https://www.nti.sci.eg/contact_us.html#suez",
        title="NTI Contact and Locations",
        score=0.71,
        kind="page",
    )

    # 1. Valid multi-branch response citing distinct real branches (sharing contact_us.html URL).
    multi_ans = (
        "NTI has campuses in Nasr City (5 Mahmoud El Miligui Street, 6th district) [1], "
        "Smart Village (KM 28, Cairo Alexandria Desert Road, Building B147) [2], "
        "and New Capital (B04 Knowledge City) [3]."
    )
    r_multi = generate_answer("Where are NTI branches?", [nasr, smart, capital], FakeLLM(multi_ans), "en")
    assert not r_multi.refused
    assert [cit.url for cit in r_multi.citations] == [nasr.url]

    # 2. Arabic real Creativa branch (Alexandria).
    r_alex = generate_answer(
        "فين فرع المعهد في الإسكندرية؟",
        [alex, nasr],
        FakeLLM("فرع المعهد في الإسكندرية يقع في مركز إبداع مصر الرقمية، 1 محمود سلامة، كوم الدكة غرب [1]."),
        "ar",
    )
    assert not r_alex.refused

    # 3. Dynamically added unseen location (Suez).
    r_suez = generate_answer(
        "فين فرع المعهد في السويس؟",
        [suez, nasr],
        FakeLLM("فرع السويس موجود في جامعة السويس - حي السلام - السويس [1]."),
        "ar",
    )
    assert not r_suez.refused

    # 4. Subject-location reversal (Arabic VSO/SVO & English) MUST be refused.
    for bad_ar in (
        "مدينة نصر توجد في مقر المعهد القومي للاتصالات [1].",
        "توجد مدينة نصر في مقر المعهد [1].",
    ):
        assert generate_answer("فين مقر مدينة نصر؟", [nasr], FakeLLM(bad_ar), "ar").refused
    assert generate_answer(
        "Where is Nasr City campus?",
        [nasr],
        FakeLLM("Nasr City is located inside NTI headquarters [1]."),
        "en",
    ).refused

    # 5. Cross-branch address mixing in one claim MUST be refused/rejected.
    nasr_branch = RetrievedChunk(
        text="Location: NTI Nasr City campus\nAddress: 5 Mahmoud El Miligui Street, 6th district, Nasr City, Cairo",
        url="https://www.nti.sci.eg/contact_us.html#nasr",
        title="NTI Contact and Locations",
        score=0.72,
        kind="page",
    )
    smart_branch = RetrievedChunk(
        text="Location: NTI Smart Village campus\nAddress: KM 28, Cairo Alexandria Desert Road, Building B147, Smart Village",
        url="https://www.nti.sci.eg/contact_us.html#smart",
        title="NTI Contact and Locations",
        score=0.72,
        kind="page",
    )
    r_mix = generate_answer(
        "Where is Nasr City campus?",
        [nasr_branch, smart_branch],
        FakeLLM("NTI Nasr City campus is at KM 28, Cairo Alexandria Desert Road, Building B147 [1][2]."),
        "en",
    )
    assert r_mix.refused

    # 6. Absent requested location MUST NOT silently substitute another branch.
    r_absent = generate_answer(
        "فين فرع المعهد في الغردقة؟",
        [nasr, smart, capital],
        FakeLLM("فرع المعهد يقع في 5 شارع محمود المليجي، مدينة نصر، القاهرة [1]."),
        "ar",
    )
    assert r_absent.refused


def test_greetings_identity_and_non_linguistic_queries():
    from app.chat.generator import try_handle_non_factual_query

    r_greet_ar = try_handle_non_factual_query("سلام يا عم", "ar")
    assert r_greet_ar is not None and not r_greet_ar.refused and not r_greet_ar.citations

    r_greet_en = try_handle_non_factual_query("How are u", "en")
    assert r_greet_en is not None and not r_greet_en.refused and not r_greet_en.citations

    r_id = try_handle_non_factual_query("انت مين", "ar")
    assert r_id is not None and not r_id.refused

    r_noise = try_handle_non_factual_query("· TXT", "en")
    assert r_noise is not None and r_noise.refused

    # Real factual questions must return None so retrieval runs normally.
    assert try_handle_non_factual_query("where are the NTI in cairo", "en") is None
    assert try_handle_non_factual_query("شروط منحة شباب مصر الرقمية", "ar") is None


def test_retrieval_clarification_and_degraded_responses():
    from app.chat.generator import build_clarification_response, build_degraded_response

    clar = generate_answer(
        "طب والسن؟",
        [],
        FakeLLM("should not be called"),
        "ar",
        retrieval_status="needs_clarification",
    )
    assert not clar.refused
    assert not clar.citations
    assert clar.answer == build_clarification_response("طب والسن؟", "ar").answer

    deg = generate_answer(
        "Where is NTI?",
        [],
        FakeLLM("should not be called"),
        "en",
        retrieval_status="degraded_empty",
        degraded=True,
    )
    assert deg.refused
    assert deg.answer == build_degraded_response("en").answer
    assert "not found" not in deg.answer.lower()


def test_program_specific_location_and_unmarked_partial_answer():
    # Program-specific venue (e.g. ETA / E-Youth) preserved alongside contact address without conflation.
    eta = chunk(
        text="[Program: ETA | Track: Embedded]\nETA training sessions are held at Knowledge City campus in New Capital and Smart Village.",
        url=URL_A,
        title="ETA",
    )
    contact = chunk(
        text="Location: NTI Nasr City campus\nAddress: 5 Mahmoud El Miligui Street, Nasr City, Cairo.",
        url=URL_B,
        title="NTI Contact and Locations",
    )
    r_prog = generate_answer(
        "Where is ETA training held?",
        [eta, contact],
        FakeLLM("ETA training sessions are held at Knowledge City campus in New Capital and Smart Village [1]."),
        "en",
    )
    assert not r_prog.refused
    assert [cit.url for cit in r_prog.citations] == [URL_A]

    # Partial answer when citation markers are completely omitted: grounded claim kept + auto-cited,
    # fabricated claim dropped + partial-answer disclaimer appended.
    r_unmarked_partial = generate_answer(
        "Is DEY free and how much is the stipend?",
        [
            chunk(
                text="Digital Egypt Youth (DEY) is a free 4-month training program for graduates.",
                url=URL_A,
                title="DEY",
            )
        ],
        FakeLLM(
            "Digital Egypt Youth is a free 4-month training program for graduates. "
            "Trainees receive a 2500 EGP monthly stipend."
        ),
        "en",
    )
    assert not r_unmarked_partial.refused
    assert "[" not in r_unmarked_partial.answer
    assert "2500" not in r_unmarked_partial.answer
    assert [cit.url for cit in r_unmarked_partial.citations] == [URL_A]


def test_grounded_intro_lead_in_kept_without_partial_disclaimer():
    nasr = chunk(
        text="Location: NTI Nasr City campus\nAddress: 5 Mahmoud El Miligui Street, 6th district, Nasr City, Cairo.",
        url=URL_A,
        title="NTI Contact and Locations",
    )
    cap = chunk(
        text="Location: NTI New Capital campus\nAddress: B04 Knowledge City.",
        url=URL_B,
        title="NTI Sites",
    )
    reply = (
        "NTI has two campuses in Cairo:\n"
        "1. **Nasr City Campus**: 5 Mahmoud El Miligui Street, 6th district, Nasr City [1].\n"
        "2. **New Capital Campus**: B04 Knowledge City [2]."
    )
    r = generate_answer("where are the NTI in cairo", [nasr, cap], FakeLLM(reply), "en")
    assert not r.refused
    assert "NTI has two campuses in Cairo:" in r.answer
    assert "[" not in r.answer
    assert "Other requested details" not in r.answer


def test_long_lead_in_and_bold_negative_disclaimer_do_not_auto_cite_unrelated_chunk():
    diploma_url = "https://www.nti.sci.eg/dip/"
    diploma = chunk(
        text="Engineering Diploma: Registration Fee EGP 1,500 (USD 250 for non-Egyptians). Credit hour fee EGP 650.",
        url=diploma_url,
        title="NTI Engineering Diploma",
    )
    unrelated_career = chunk(
        text="Based on official details, the provided sources cover NTI CIT Career Launch schedule and days.",
        url=URL_B,
        title="DEY CIT Career Launch",
    )
    reply = (
        "Based on the provided sources, here are the details regarding the NTI Engineering Diploma:\n"
        "**Tuition Fees**\n"
        "* Registration Fee: EGP 1,500 (USD 250 for non-Egyptians).\n"
        "The provided sources **do not contain information** regarding the specific days or times."
    )
    r = generate_answer(
        "What are the tuition fees for NTI Engineering Diploma and on which days are classes held?",
        [diploma, unrelated_career],
        FakeLLM(reply),
        "en",
    )
    assert not r.refused
    assert "[" not in r.answer
    assert [cit.url for cit in r.citations] == [diploma_url]


def test_dynamic_place_stopwords_and_arabic_bilingual_eligibility_claims():
    from app.contract import RetrievedChunk

    # 1. Asyut Creativa chunk containing "مدينة أسيوط الجديدة" must NOT cause Arabic "مدينة نصر" /
    #    "مدينة المعرفة / العاصمة الإدارية الجديدة" translations of nti_sites.html to be rejected.
    nasr_en = RetrievedChunk(
        text="NTI Sites\nNasr City Campus\nThe oldest campus of NTI has five scientific departments.",
        url="https://www.nti.sci.eg/nti_sites.html",
        title="NTI Sites",
        score=0.75,
    )
    cap_en = RetrievedChunk(
        text="Knowledge City Campus\nNTI Knowledge City campus is located in the New Capital, Egypt.",
        url="https://www.nti.sci.eg/nti_sites.html",
        title="NTI Sites",
        score=0.72,
    )
    asyut_ar = RetrievedChunk(
        text="Location: NTI Asyut Creativa branch\nAddress (العنوان): جامعة أسيوط التكنولوجية - مدينة أسيوط الجديدة - أسيوط",
        url="https://www.nti.sci.eg/contact_us.html",
        title="NTI Contact and Locations",
        score=0.70,
    )
    sites_reply = (
        "تتوزع مقرات المعهد على عدة مواقع:\n"
        "1. **مقر مدينة نصر**: أقدم مقرات المعهد ويضم خمسة أقسام علمية.\n"
        "2. **مقر مدينة المعرفة**: يقع في العاصمة الإدارية الجديدة.\n"
        "* **فرع أسيوط**: في جامعة أسيوط التكنولوجية بمدينة أسيوط الجديدة."
    )
    r_sites = generate_answer("مقرات المعهد", [nasr_en, cap_en, asyut_ar], FakeLLM(sites_reply), "ar")
    assert not r_sites.refused
    assert "Other requested details" not in r_sites.answer
    assert "باقي التفاصيل" not in r_sites.answer
    assert "https://www.nti.sci.eg/nti_sites.html" in [c.url for c in r_sites.citations]

    # 2. HireReady bilingual Arabic summary + disclaimer must NOT auto-cite unrelated S014 track.
    hr_faq = RetrievedChunk(
        text="[Program: Digital Egypt Youth (DEY) – HireReady | Section: faq | Audience: graduates]\n"
             "Who is eligible? Allows anyone who has not graduated more than 5 years ago. "
             "Full commitment to attending lectures on a daily basis is required. Only once.",
        url="https://www.nti.sci.eg/dey/HireReady.html",
        title="HireReady FAQ",
        score=0.78,
    )
    unrelated_s014 = RetrievedChunk(
        text="[Program: Digital Egypt Youth (DEY) – HireReady | Track: Enterprise Java Developer | Code: S014]\n"
             "Enterprise Java Developer track.",
        url="https://www.nti.sci.eg/dey/courses4m.php?catID=306",
        title="Enterprise Java Developer",
        score=0.74,
    )
    hr_reply = (
        "وفقًا للمصادر المتاحة، لا تتوفر معلومات تفصيلية حول جميع شروط التقديم في برامج HireReady بشكل شامل. ومع ذلك، يمكن تحديد الشروط التالية:\n"
        "1. **الفئة المستهدفة**: البرنامج مخصص للخريجين.\n"
        "2. **مدة التخرج**: يُسمح لأي شخص لم يمضِ على تخرجه أكثر من 5 سنوات بالتقديم.\n"
        "3. **التزام الحضور**: يشترط الالتزام الكامل بالحضور اليومي للمحاضرات.\n"
        "لم تُذكر شروط أخرى مثل التخصصات المطلوبة في المصادر المرفقة."
    )
    r_hr = generate_answer("إيه شروط التقديم في برامج HireReady؟", [hr_faq, unrelated_s014], FakeLLM(hr_reply), "ar")
    assert not r_hr.refused
    assert [c.url for c in r_hr.citations] == ["https://www.nti.sci.eg/dey/HireReady.html"]
    assert "باقي التفاصيل" not in r_hr.answer


def test_numeric_currency_audience_association_blocks_egp_usd_inversion():
    dip = chunk(
        text="* رسوم التسجيل: **1500 جنيه مصري | 250 دولار** لغير المصريين.\n* رسوم الساعة المعتمدة: **650 جنيهًا | 100 دولار** أمريكي لغير المصريين.",
        url="https://www.nti.sci.eg/dip/",
        title="NTI Postgraduate Diploma",
    )
    # Inverted claim binds EGP 1500 to non-Egyptians -> must be refused!
    bad = generate_answer(
        "What are the registration fees for Egyptian students?",
        [dip],
        FakeLLM(
            "For non-Egyptians: Registration Fee of EGP 1,500 (USD 250). "
            "The sources do not contain fees for Egyptian students."
        ),
        "en",
    )
    assert bad.refused

    # Accurate audience & currency binding -> accepted!
    good = generate_answer(
        "What are the registration fees?",
        [dip],
        FakeLLM("For Egyptians the registration fee is 1500 EGP, and for non-Egyptians it is 250 USD."),
        "en",
    )
    assert not good.refused
    assert [c.url for c in good.citations] == ["https://www.nti.sci.eg/dip/"]


def test_broken_numbered_list_repaired_and_broad_coverage_note_added():
    from app.contract import RetrievedChunk

    # 1. Broken numbered list starting at 2. (after item 1 fabricated/dropped) repairs to bullets + partial note.
    c1 = chunk(
        text="HireReady eligibility: graduated within 5 years and available full time.",
        url="https://www.nti.sci.eg/dey/HireReady.html",
        title="HireReady",
    )
    broken_reply = (
        "1. Applicants must pay 9000 EGP fee.\n"
        "2. Graduates must have graduated within 5 years."
    )
    r_list = generate_answer(
        "What are all eligibility requirements for HireReady?",
        [c1],
        FakeLLM(broken_reply),
        "en",
        query_intent="complete_list",
    )
    assert not r_list.refused
    assert not r_list.answer.lstrip().startswith("2.")
    assert "* Graduates must have graduated within 5 years." in r_list.answer
    assert "attached official NTI sources" in r_list.answer

    # 2. Broad discovery must NOT inject unused retrieved URLs into citations or answer text.
    p_chunks = [
        RetrievedChunk(text=f"NTI Program {i} offers training.", url=f"https://www.nti.sci.eg/p{i}.html", title=f"Program {i}", score=0.7)
        for i in range(1, 5)
    ]
    r_broad = generate_answer(
        "What programs does NTI offer?",
        p_chunks,
        FakeLLM("NTI Program 1 offers training."),
        "en",
        query_intent="broad_discovery",
    )
    assert not r_broad.refused
    assert [c.url for c in r_broad.citations] == ["https://www.nti.sci.eg/p1.html"]
    assert "Program 2" not in r_broad.answer


def test_audit_regressions_repeated_subheadings_comma_numbers_and_currency_clauses():
    # 1. Repeated short Markdown sub-headings across multiple program sections must NOT refuse.
    c_multi = [
        chunk(text="Program A requires national ID and graduation certificate.", url=URL_A, title="Program A"),
        chunk(text="Program B requires national ID and CV.", url=URL_B, title="Program B"),
        chunk(text="Program C requires national ID and transcript.", url="https://www.nti.sci.eg/c.html", title="Program C"),
    ]
    multi_reply = (
        "**Program A:**\n* **Documents:**\n* National ID and graduation certificate.\n"
        "**Program B:**\n* **Documents:**\n* National ID and CV.\n"
        "**Program C:**\n* **Documents:**\n* National ID and transcript."
    )
    r_multi = generate_answer("What documents are required?", c_multi, FakeLLM(multi_reply), "en")
    assert not r_multi.refused and len(r_multi.citations) == 3

    # 2. Thousands-comma integer "65,000" must match "65000" in chunk without splitting into 65 & 000.
    c_progig = chunk(text="الحد الأقصى للتمويل 65000 جنيه لمبادرة ProGIG.", url=URL_A, title="ProGIG")
    r_progig = generate_answer(
        "ما الحد الأقصى للتمويل في ProGIG؟",
        [c_progig],
        FakeLLM("الحد الأقصى للتمويل في مبادرة ProGIG هو 65,000 جنيه."),
        "ar",
    )
    assert not r_progig.refused and "65,000" in r_progig.answer

    # 3. Parenthetical dual-currency fee line must not bind EGP 1,500 to non-Egyptians.
    c_fees = chunk(
        text="Engineering Diploma fees: 1500 EGP | 250 USD for non-Egyptians.",
        url=URL_A,
        title="Postgraduate Diploma",
    )
    r_fees = generate_answer(
        "What are the Engineering Diploma registration fees?",
        [c_fees],
        FakeLLM("* **Registration Fee:** EGP 1,500 (or USD 250 for non-Egyptians)."),
        "en",
    )
    assert not r_fees.refused and "1,500" in r_fees.answer and "250" in r_fees.answer

    # 4. Bold-prefixed bullet label ("* **Process:** Applicants...") must not fail proper-noun check.
    c_proc = chunk(
        text="Applicants must create an account on the website to upload documents.",
        url=URL_A,
        title="Account Help",
    )
    r_proc = generate_answer(
        "How do I apply?",
        [c_proc],
        FakeLLM("* **Process:** Applicants must create an account on the website to upload documents."),
        "en",
    )
    assert not r_proc.refused and "Applicants" in r_proc.answer

    # 5. Cross-lingual Arabic answer translated from English chunk must preserve grounded bullets.
    c_en_pcb = chunk(
        text="PCB Lab services include printed circuit board fabrication, printed antenna fab, and full assembly and soldering.",
        url=URL_A,
        title="PCB Lab",
    )
    r_ar_pcb = generate_answer(
        "إيه خدمات معمل الـ PCB؟",
        [c_en_pcb],
        FakeLLM(
            "1. **خدمات معمل الـ PCB:**\n"
            "* تصنيع دوائر إلكترونية مطبوعة (PCB).\n"
            "* تصنيع هوائيات مطبوعة.\n"
            "* التجميع الكامل واللحام."
        ),
        "ar",
    )
    assert not r_ar_pcb.refused
    assert "هوائيات" in r_ar_pcb.answer and "اللحام" in r_ar_pcb.answer

    # 6. Cross-URL synthesis claim combining numbers from two distinct programs must be preserved.
    c_dey = chunk(text="DEY requires minimum 75% attendance.", url=URL_A, title="DEY")
    c_eta = chunk(text="NTI-Huawei ETA requires minimum 80% attendance.", url=URL_B, title="ETA")
    r_synth = generate_answer(
        "ما نسبة الحضور المطلوبة؟",
        [c_dey, c_eta],
        FakeLLM("نسبة الحضور المطلوبة هي 75% في DEY بينما يشترط برنامج ETA نسبة 80%."),
        "ar",
    )
    assert not r_synth.refused and "75%" in r_synth.answer and "80%" in r_synth.answer
    assert len(r_synth.citations) == 2


def test_citation_integrity_fixes_1_to_5_regressions():
    from pathlib import Path

    # 1. Bugs 1 & 2: Generic title words ("professional", "egyptian") and generic synthesis words
    #    ("registration", "students") must NEVER attach unrelated URLs to a Diploma fees answer.
    c_dip = chunk(
        text="Engineering Diploma: Registration Fee 1,500 EGP (or 250 USD for non-Egyptians). "
             "Professional Diploma: Registration Fee 1,000 EGP (or 200 USD for non-Egyptians).",
        url="https://www.nti.sci.eg/dip/",
        title="NTI Postgraduate Diploma",
    )
    c_dotnet = chunk(
        text="Track: .NET Enterprise Professional Development for graduates.",
        url="https://www.nti.sci.eg/dey/coursescr.php?catID=403",
        title=".NET Enterprise Professional Development",
    )
    c_eta = chunk(
        text="NTI-Huawei Egyptian Talents Academy (ETA) registration for Egyptian students.",
        url="https://www.nti.sci.eg/eta/",
        title="NTI–Huawei Egyptian Talents Academy (ETA)",
    )
    c_creativa = chunk(
        text="Digital Egypt Youth Creativa Innovation Hubs registration for students and graduates.",
        url="https://www.nti.sci.eg/dey/creativa.html",
        title="Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
    )
    reply_dip = (
        "Based on the provided sources, the tuition and registration fees for the Engineering Diploma "
        "and Professional Diploma are listed below:\n"
        "* **Engineering Diploma:** Registration Fee of EGP 1,500 (or USD 250 for non-Egyptians).\n"
        "* **Professional Diploma:** Registration Fee of EGP 1,000 (or USD 200 for non-Egyptians)."
    )
    r_dip = generate_answer(
        "What are the tuition and registration fees for the Engineering Diploma vs. the Professional Diploma for Egyptian students?",
        [c_dip, c_dotnet, c_eta, c_creativa],
        FakeLLM(reply_dip),
        "en",
        query_intent="comparison",
    )
    assert not r_dip.refused
    assert [c.url for c in r_dip.citations] == ["https://www.nti.sci.eg/dip/"]

    # 2. Multi-initiative comparison (Arabic/Mixed) with section headings cites all 3 compared initiatives
    #    and excludes unused retrieved URLs (e.g. contact_us.html).
    c_up = chunk(
        text="Digital Egypt Youth Upskilling Programs target students, graduates, and employees for international certifications.",
        url="https://www.nti.sci.eg/dey/specialized_programs.html",
        title="Digital Egypt Youth (DEY) – Upskilling Programs",
    )
    c_cr = chunk(
        text="Digital Egypt Youth Creativa Innovation Hubs target students and graduates for freelancing and entrepreneurship.",
        url="https://www.nti.sci.eg/dey/creativa.html",
        title="Digital Egypt Youth (DEY) – Creativa Innovation Hubs",
    )
    c_hr = chunk(
        text="Digital Egypt Youth HireReady targets graduates only with career development and technical tracks.",
        url="https://www.nti.sci.eg/dey/HireReady.html",
        title="Digital Egypt Youth (DEY) – HireReady",
    )
    c_contact = chunk(
        text="NTI Contact Us and branch locations in Cairo and Smart Village.",
        url="https://www.nti.sci.eg/contact_us.html",
        title="NTI Contact and Locations",
    )
    reply_cmp = (
        "1. **HireReady (هاير ريدي):**\n"
        "* الفئة المستهدفة: الخريجين فقط.\n"
        "2. **Upskilling (أبسكيلينج):**\n"
        "* الفئة المستهدفة: الطلاب والخريجين والموظفين للحصول على شهادات دولية.\n"
        "3. **Creativa (كرياتيفا):**\n"
        "* الفئة المستهدفة: الطلاب والخريجين للعمل الحر وريادة الأعمال."
    )
    r_cmp = generate_answer(
        "إيه الفرق بين HireReady - Upskilling - Creativa؟",
        [c_up, c_cr, c_hr, c_contact],
        FakeLLM(reply_cmp),
        "ar",
        query_intent="comparison",
    )
    assert not r_cmp.refused
    cited_urls = {c.url for c in r_cmp.citations}
    assert cited_urls == {
        "https://www.nti.sci.eg/dey/specialized_programs.html",
        "https://www.nti.sci.eg/dey/creativa.html",
        "https://www.nti.sci.eg/dey/HireReady.html",
    }

    # 3. Fix 5: Frontend widget regex matches full https:// URLs and @nti.sci.eg emails as single LTR tokens.
    widget_js = (Path(__file__).resolve().parents[2] / "frontend" / "nti-website-ui" / "ask-nti-widget.js").read_text(encoding="utf-8")
    assert r"https?:\/\/[^\s<>()]+" in widget_js
    assert r"[a-z0-9._%+-]+@nti\.sci\.eg\b" in widget_js
    assert r"@nti\\.sci\\.eg\\b" not in widget_js


def test_bold_numbered_headings_not_split_into_orphan_asterisks():
    from app.chat.generator import _split_claims

    raw = (
        "**1. الفئات المستهدفة وشروط القبول:**\n"
        "* AI for Business مخصص للطلاب.\n"
        "**2.\n"
        "المحتوى والمهارات المكتسبة:**\n"
        "* Agentic AI Developer مخصص للخريجين فقط.\n"
        "**3.** حالة التسجيل:\n"
        "* التسجيل مغلق حاليًا."
    )
    claims = _split_claims(raw)
    assert claims[0] == "1. **الفئات المستهدفة وشروط القبول:**"
    assert claims[2] == "2. **المحتوى والمهارات المكتسبة:**"
    assert claims[4] == "3. حالة التسجيل:"
    assert all(c.strip() != "**1." and c.strip() != "**2." for c in claims)

    c_ai = chunk(
        text="AI for Business is for undergraduate students in engineering and computer science.",
        url="https://www.nti.sci.eg/dey/coursescr-a267ed31171b.html#track-8211",
        title="AI For Business",
    )
    c_ag = chunk(
        text="Agentic AI Developer is for graduates only. Registration is currently closed.",
        url="https://www.nti.sci.eg/dey/courses4m-a3986d6e36cc.html#track-5517",
        title="Agentic AI Developer",
    )
    reply = (
        "**1. الفئات المستهدفة وشروط القبول:**\n"
        "* AI for Business: مخصص للطلاب.\n"
        "* Agentic AI Developer: مخصص للخريجين فقط.\n"
        "**2. حالة التسجيل:**\n"
        "* Agentic AI Developer: التسجيل مغلق حاليًا."
    )
    r = generate_answer(
        "أيهما أفضل لي: AI for Business أم Agentic AI Developer؟",
        [c_ai, c_ag],
        FakeLLM(reply),
        "ar",
        query_intent="comparison",
    )
    assert not r.refused
    assert "1. **الفئات المستهدفة وشروط القبول:**" in r.answer
    assert "2. **حالة التسجيل:**" in r.answer
    assert "**1." not in r.answer
    assert "\nالفئات المستهدفة وشروط القبول:**" not in r.answer
    assert "\nحالة التسجيل:**" not in r.answer


def test_duplicate_track_citations_disambiguated_by_program_without_affecting_unique_ones():
    c_cr = chunk(
        text="[Program: Digital Egypt Youth (DEY) – Creativa Innovation Hubs | Track: AI For Business | Audience: students, graduates]\nAI For Business under Creativa Innovation Hubs.",
        url="https://www.nti.sci.eg/dey/coursescr-a267ed31171b.html#track-8211",
        title="AI For Business",
    )
    c_sum = chunk(
        text="[Program: NTI Summer Training / Internship Program | Track: AI For Business | Audience: undergraduate_students]\nAI For Business under Summer Training for 1st-3rd year students.",
        url="https://www.nti.sci.eg/summertraining/catalog-506.html#track-9030",
        title="AI For Business",
    )
    c_ag = chunk(
        text="[Program: Digital Egypt Youth (DEY) – HireReady | Track: Agentic AI Developer | Audience: graduates]\nAgentic AI Developer is for graduates only.",
        url="https://www.nti.sci.eg/dey/courses4m-a3986d6e36cc.html#track-5517",
        title="Agentic AI Developer",
    )
    reply = (
        "* **AI For Business (Creativa):** متاح عبر Creativa Innovation Hubs [1].\n"
        "* **AI For Business (Summer Training):** مخصص لطلاب السنوات الأولى والثانية والثالثة [2].\n"
        "* **Agentic AI Developer:** مخصص للخريجين فقط [3]."
    )
    r = generate_answer(
        "AI for Business أحسن ولا Agentic AI Developer؟",
        [c_cr, c_sum, c_ag],
        FakeLLM(reply),
        "ar",
        query_intent="comparison",
    )
    assert not r.refused
    titles_by_url = {c.url: c.title for c in r.citations}
    assert titles_by_url[c_cr.url] == "AI For Business (Creativa Innovation Hubs)"
    assert titles_by_url[c_sum.url] == "AI For Business (NTI Summer Training / Internship Program)"
    # Unique track citation stays untouched
    assert titles_by_url[c_ag.url] == "Agentic AI Developer"
