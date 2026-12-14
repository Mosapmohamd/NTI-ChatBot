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
    assert "الإنجليزية" in system and "ترجم" in system


def test_no_answer_is_reserved_for_sources_that_do_not_cover_the_topic():
    for lang in ("en", "ar"):
        system = build_messages("q", [chunk()], lang)[0]["content"]
        assert NO_ANSWER in system
        assert ("any of the sources" in system) if lang == "en" else ("أي من المصادر" in system)


@pytest.mark.parametrize("reply", ["Address [1, 2].", "Address [1,2].", "Address [1، 2].", "Address [1-2]."])
def test_grouped_citation_markers_are_accepted_and_normalised(reply):
    r = generate_answer("q", [chunk(url=URL_A, title="A"), chunk(url=URL_B, title="B")], FakeLLM(reply), "en")
    assert not r.refused
    assert [c.url for c in r.citations] == [URL_A, URL_B]
    assert r.answer == "Address [1][2]."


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
    assert "program by program" in en and "ask which" in en
    assert "برنامج برنامج" in ar and "اسأل" in ar
