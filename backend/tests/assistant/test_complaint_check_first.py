"""Before it drafts a complaint email, the complaints tool looks for a documented solution: if the
official sources already answer the problem, the visitor sees that answer first and decides whether
they still want to complain."""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from app.assistant.complaint import ComplaintContext, run_complaint
from app.assistant.tools import build_default_registry
from app.chat.intent import solved_my_problem
from app.catalog.loader import load_programs
from app.contract import ChatRequest, ChatResponse, Choice, Citation
from tests.assistant.test_complaints_tool import _ScriptedToolLLM, _agent, _ask, _calls, store  # noqa: F401

CONTACT = "https://www.nti.sci.eg/contact_us.html"
PROBLEM = "عايز اغير التراك بتاعي بعد ما سجلت في برنامج HireReady ومعرفش اعمل ازاي"
SOLUTION = ChatResponse(
    message_id="rag", answer="تقدر تغير التراك قبل بداية الدراسة من صفحة البرنامج.",
    refused=False, citations=[Citation(title="HireReady", url="https://nti.sci.eg/dey/hireready.html")])


class _Finder:
    """find_solution(problem, lang): records what it was asked and returns what it was given."""

    def __init__(self, result=SOLUTION, error: Exception | None = None) -> None:
        self.result, self.error, self.asked = result, error, []

    def __call__(self, problem, lang):
        self.asked.append((problem, lang))
        if self.error:
            raise self.error
        return self.result


class _Writer:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, messages):
        self.calls += 1
        raise RuntimeError("no model")


def _ctx(finder, writer=None) -> ComplaintContext:
    return ComplaintContext(programs=load_programs(), contact_us_url=CONTACT,
                            text_llm=writer, find_solution=finder)


def _say(ctx, text, held=None, lang="ar"):
    return run_complaint(ctx, ChatRequest(session_id="s", message=text, lang=lang), held)


# ---- the lookup ----

def test_a_documented_solution_is_shown_before_any_draft():
    finder, writer = _Finder(), _Writer()
    response, progress = _say(_ctx(finder, writer), PROBLEM)
    assert response.complaint is None and not response.refused
    assert SOLUTION.answer in response.answer
    assert response.citations == SOLUTION.citations
    assert "اشتكي" in response.answer or "الشكوى" in response.answer  # offers to go on with the complaint
    assert progress is not None and progress["checked"] is True
    assert writer.calls == 0


def test_the_lookup_gets_the_scrubbed_problem_not_the_phone_number():
    finder = _Finder()
    _say(_ctx(finder), PROBLEM + " رقمي 01012345678")
    assert len(finder.asked) == 1
    assert "01012345678" not in finder.asked[0][0]
    assert finder.asked[0][1] == "ar"


def test_no_lookup_while_the_problem_is_still_missing():
    finder = _Finder()
    response, progress = _say(_ctx(finder), "عايز اقدم شكوى")
    assert finder.asked == []
    assert progress == {"program_id": None, "problem": "", "asks": 1}


def test_the_lookup_comes_before_the_question_about_the_program():
    finder = _Finder()
    response, progress = _say(_ctx(finder), "عايز اغير التراك بتاعي ومعرفش اعمل ازاي")  # no program named
    assert SOLUTION.answer in response.answer
    assert progress["program_id"] is None and progress["asks"] == 0


def test_no_documented_solution_goes_on_to_the_draft_as_before():
    refused = ChatResponse(message_id="r", answer="x", refused=True)
    unavailable = ChatResponse(message_id="r", answer="x", refused=False, unavailable=True,
                               citations=SOLUTION.citations)
    uncited = ChatResponse(message_id="r", answer="x", refused=False)
    clarify = ChatResponse(message_id="r", answer="x", refused=False, citations=SOLUTION.citations,
                           options=[Choice(label="a", value="a")])
    for result in (None, refused, unavailable, uncited, clarify):
        response, progress = _say(_ctx(_Finder(result)), PROBLEM)
        assert response.complaint is not None, result
        assert progress is None


def test_a_failing_lookup_never_blocks_the_complaint():
    response, progress = _say(_ctx(_Finder(error=TimeoutError("down"))), PROBLEM)
    assert response.complaint is not None and progress is None


def test_without_a_lookup_nothing_changes():
    response, progress = _say(_ctx(None), PROBLEM)
    assert response.complaint is not None and progress is None


# ---- the visitor's answer ----

def _offered(finder=None):
    finder = finder or _Finder()
    ctx = _ctx(finder)
    _response, held = _say(ctx, PROBLEM)
    return ctx, held, finder


def test_still_complaining_drafts_without_a_second_lookup():
    ctx, held, finder = _offered()
    response, progress = _say(ctx, "لا لسه عايز اشتكي", held)
    assert response.complaint is not None and progress is None
    assert len(finder.asked) == 1


def test_thanks_closes_the_complaint_without_a_draft():
    ctx, held, _ = _offered()
    response, progress = _say(ctx, "شكرا", held)
    assert response.complaint is None and progress is None
    assert not response.refused


def test_cancel_still_cancels():
    ctx, held, _ = _offered()
    response, progress = _say(ctx, "خلاص", held)
    assert response.complaint is None and progress is None


def test_still_complaining_without_a_program_asks_for_it_once_then_drafts():
    finder = _Finder()
    ctx = _ctx(finder)
    _r, held = _say(ctx, "عايز اغير التراك بتاعي ومعرفش اعمل ازاي")  # no program named
    response, held = _say(ctx, "لسه مش حل", held)
    assert response.complaint is None and held["asks"] == 1  # asks which program
    response, held = _say(ctx, "HireReady", held)
    assert response.complaint is not None and held is None
    assert len(finder.asked) == 1


def test_solved_my_problem_rule():
    for yes in ("شكرا", "تمام شكرا", "اتحلت", "thanks", "thank you", "solved"):
        assert solved_my_problem(yes), yes
    for no in ("لا لسه", "مش حل", "لسه عايز اشتكي", "ابعت الايميل", "شكرا بس لسه المشكلة موجودة", "no",
               "still not working", "", "مشكلتي ان الموقع مبيفتحش ومحدش رد عليا"):
        assert not solved_my_problem(no), no


# ---- wired to the knowledge pipeline and the graph ----

class _Rag:
    """The knowledge pipeline: answers every question with SOLUTION and records the questions."""

    def __init__(self, result=SOLUTION) -> None:
        self.result, self.calls = result, []

    def answer(self, question, lang):
        self.calls.append(question)
        return self.result


def test_the_default_registry_looks_the_solution_up_in_the_knowledge_pipeline():
    rag = _Rag()
    response = build_default_registry(rag).get("complaints").execute(
        ChatRequest(session_id="s", message=PROBLEM, lang="ar"))
    assert SOLUTION.answer in response.answer and response.complaint is None
    assert len(rag.calls) == 1 and "التراك" in rag.calls[0]


def test_a_complaint_over_two_turns_in_the_graph_looks_up_once(store):
    rag = _Rag()
    llm = _ScriptedToolLLM([_calls("complaints", PROBLEM, n=1), _calls("complaints", "لا لسه عايز اشتكي", n=2)])
    agent = _agent(llm, store=store, rag=rag)
    first = _ask(agent, PROBLEM)
    assert SOLUTION.answer in first["response"].answer and first["response"].complaint is None
    assert first["complaint"]["checked"] is True
    second = _ask(agent, "لا لسه عايز اشتكي")
    assert second["response"].complaint is not None
    assert second["complaint"] is None
    assert len(rag.calls) == 1


def test_thanks_in_the_graph_ends_the_complaint_without_a_draft(store):
    llm = _ScriptedToolLLM([_calls("complaints", PROBLEM, n=1), _calls("complaints", "شكرا", n=2)])
    agent = _agent(llm, store=store, rag=_Rag())
    _ask(agent, PROBLEM)
    second = _ask(agent, "شكرا")
    assert second["response"].complaint is None and second["complaint"] is None


def test_asking_to_complain_in_english_is_not_a_problem_to_look_up():
    # "I want to submit a complaint" used to leave "I want to submit a" as the problem, and the lookup
    # would have answered that with whatever the sources match best.
    from app.chat.intent import complaint_problem
    finder = _Finder()
    for text in ("I want to submit a complaint", "I would like to make a complaint", "I need to file a complaint",
                 "I want to raise a complaint. Goodbye!", "I wish to lodge a complaint"):
        assert len(complaint_problem(text).replace("Goodbye!", "").split()) == 0, text
        _response, progress = _say(_ctx(finder), text, lang="en")
        assert progress["problem"] in ("", "Goodbye!"), text
    assert finder.asked == []
    assert complaint_problem("I want to submit a complaint about the website not opening") == "about the website not opening"


def test_the_agent_is_told_the_answer_was_shown_and_the_visitor_is_deciding(store):
    llm = _ScriptedToolLLM([_calls("complaints", PROBLEM, n=1), _calls("complaints", "شكرا", n=2)])
    agent = _agent(llm, store=store, rag=_Rag())
    _ask(agent, PROBLEM)
    _ask(agent, "شكرا")
    system = "\n\n".join(m.content for m in llm.invocations[1] if isinstance(m, SystemMessage))
    assert "COMPLAINT IN PROGRESS" in system and "still wants to file a complaint" in system


# ---- "thanks" only closes a complaint when a solution was actually shown ----

def test_thanks_does_not_close_the_complaint_when_no_solution_was_shown():
    from app.chat import copy

    ctx = _ctx(_Finder(result=None))
    _r, held = _say(ctx, "عايز اغير التراك بتاعي ومعرفش اعمل ازاي")  # lookup finds nothing
    assert held["checked"] and not held.get("offered")
    response, progress = _say(ctx, "شكرا", held)
    assert response.answer != copy.complaint_solved("ar")
    assert progress is not None  # still collecting what the email needs


def test_the_email_card_copy_no_longer_sends_personal_details_to_the_email_body():
    from app.chat import copy

    for lang in ("ar", "en"):
        text = copy.complaint_ready(lang, True, CONTACT)
        assert "مش هنا" not in text and "not here in the chat" not in text
