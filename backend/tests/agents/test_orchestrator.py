import pytest

from app.agents.base import AgentContext
from app.agents.orchestrator import Orchestrator
from app.catalog.loader import load_programs
from app.catalog.locations import load_locations
from app.catalog.tracks import load_tracks
from app.contract import ChatRequest, ChatResponse

CONTACT = "https://www.nti.sci.eg/contact_us.html"


class Question:
    """A stand-in for the RAG agent that records what reached it."""

    def __init__(self):
        self.messages = []

    def __call__(self, ctx, request, session):
        self.messages.append(request.message)
        return ChatResponse(message_id="q", answer="from rag", refused=False)


@pytest.fixture
def question():
    return Question()


@pytest.fixture
def bot(question):
    ctx = AgentContext(programs=load_programs(), tracks=load_tracks(),
                       locations=load_locations(), contact_us_url=CONTACT, llm=None)
    return Orchestrator(ctx, question)


def ask(bot, text, sid="s1", lang="ar"):
    return bot.handle(ChatRequest(session_id=sid, message=text, lang=lang))


def test_the_orchestrator_answers_through_the_langgraph_graph(bot):
    start = {"request": ChatRequest(session_id="g", message="السلام عليكم", lang="ar")}
    visited = [node for step in bot.graph.stream(start, stream_mode="updates") for node in step]
    assert visited == ["detect", "courtesy", "finish"]


def test_a_greeting_gets_a_fixed_reply_and_never_reaches_the_rag(bot, question):
    r = ask(bot, "السلام عليكم")
    assert r.reply_kind == "chat" and not r.refused
    assert question.messages == []


def test_small_talk_does_not_create_a_session(bot):
    ask(bot, "مرحبا", sid="nobody")
    assert bot.sessions.peek("nobody") is None


def test_thanks_asks_for_feedback_once_the_chat_has_none(bot):
    assert ask(bot, "شكرا").ask_feedback is True


def test_a_plain_question_goes_to_the_rag_agent(bot, question):
    r = ask(bot, "ايه شروط التقديم في دبلومة الذكاء الاصطناعي؟")
    assert r.answer == "from rag"
    assert len(question.messages) == 1


def test_a_where_question_is_answered_from_the_locations_catalog(bot, question):
    r = ask(bot, "فين مقر المعهد في العاصمة الادارية؟")
    assert question.messages == []
    assert r.citations and r.citations[0].url == CONTACT


def test_a_track_list_question_is_answered_from_the_tracks_catalog(bot, question):
    r = ask(bot, "ايه التراكات المتاحة في ProGIG؟")
    assert question.messages == []
    assert r.answer


def test_a_complaint_asks_for_the_problem_first(bot, question):
    r = ask(bot, "عايز اقدم شكوى")
    assert question.messages == [] and not r.refused and r.complaint is None
    assert bot.sessions.get("s1").pending == "complaint"


def test_a_complaint_ends_in_a_draft_the_visitor_sends_themselves(bot):
    ask(bot, "عايز اقدم شكوى")
    r = ask(bot, "الموقع مبيفتحش ومحدش رد عليا من اسبوعين في برنامج ProGIG")
    assert r.complaint is not None
    assert r.complaint.subject and r.complaint.body
    assert bot.sessions.get("s1").complaint is None  # cleared once drafted


def test_a_complaint_can_be_cancelled(bot):
    ask(bot, "عايز اقدم شكوى")
    ask(bot, "خلاص")
    assert bot.sessions.get("s1").complaint is None


def test_sessions_are_separate(bot):
    ask(bot, "عايز اقدم شكوى", sid="a")
    assert bot.sessions.get("b").pending is None


def test_prepare_for_a_named_program_is_answered_from_the_catalog(bot, question):
    r = ask(bot, "عايز اقدم في هاير ريدي")
    assert question.messages == [] and not r.refused
    assert r.answer and r.cards
    assert bot.sessions.get("s1").pending == "prepare"


def test_an_answer_to_prepare_continues_the_same_request(bot, question):
    ask(bot, "عايز اقدم في هاير ريدي")
    r = ask(bot, "انا خريج كلية حاسبات ومعلومات")
    assert question.messages == []
    assert r.answer and r.cards


def test_what_programs_are_open_is_a_catalog_list_not_a_rag_question(bot, question):
    r = ask(bot, "ايه البرامج المتاحة دلوقتي؟")
    assert question.messages == []
    assert r.answer


def test_an_unrelated_reply_while_pending_is_handed_to_the_rag_agent(bot, question):
    ask(bot, "عايز اقدم في هاير ريدي")
    ask(bot, "هل في شهادة بعد التخرج؟")
    assert question.messages  # it told us nothing about the profile: a question of its own
    assert bot.sessions.get("s1").pending is None


def test_a_recommendation_request_goes_to_the_rag_agent(bot, question):
    r = ask(bot, "رشحلي تراك مناسب ليا")
    assert r.answer == "from rag"
    assert len(question.messages) == 1
    assert bot.sessions.get("s1").pending is None
