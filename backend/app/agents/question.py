"""Questions about NTI: the team's RAG pipeline (retrieve -> rerank -> generate), unchanged."""

from app.agents.base import AgentContext
from app.agents.session import SessionState
from app.chat.rag_pipeline import RagPipeline
from app.contract import ChatRequest, ChatResponse


def make_question_agent(pipeline: RagPipeline):
    def question(ctx: AgentContext, request: ChatRequest, session: SessionState) -> ChatResponse:
        session.pending = None
        response = pipeline.answer(request.message, request.lang)
        return response.model_copy(update={"reply_kind": response.reply_kind})
    return question
