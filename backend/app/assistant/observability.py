"""Optional Langfuse observability / tracing for the LangGraph Main Assistant Agent.

Enabled ONLY when ``LANGFUSE_ENABLED=true`` AND both ``LANGFUSE_PUBLIC_KEY`` and
``LANGFUSE_SECRET_KEY`` are configured in the environment / ``.env``.

When enabled, every chat turn is wrapped in a root Langfuse observation that records:
- ``tool_used`` (``knowledge`` | ``personalization`` | ``complaints`` | ``interview`` | ``none``)
- ``execution_status`` (``executed`` | ``not_implemented`` | ``direct`` | ``clarification``)
- ``before_rewrite`` & ``after_rewrite`` queries
- ``refused``, ``citations_count``, and final answer
- Trace tags ``tool:<name>`` and ``lang:<ar|en>`` so traces are filterable by tool in Langfuse.
- A child ``semantic-cache`` span for each knowledge-tool call, including cache status and latency.

When disabled (default in tests and local runs without keys), every helper is a zero-cost
no-op and never attempts network calls.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import logging
import os
from typing import Any

from app import config

logger = logging.getLogger(__name__)


def is_langfuse_enabled() -> bool:
    """Return True only when Langfuse is explicitly enabled and credentials are present."""
    enabled = os.environ.get("LANGFUSE_ENABLED")
    is_on = config.LANGFUSE_ENABLED if enabled is None else enabled.strip().lower() in {"1", "true", "yes", "on"}
    if not is_on:
        return False
    pub = os.environ.get("LANGFUSE_PUBLIC_KEY", config.LANGFUSE_PUBLIC_KEY).strip()
    sec = os.environ.get("LANGFUSE_SECRET_KEY", config.LANGFUSE_SECRET_KEY).strip()
    return bool(pub and sec)


def _sync_langfuse_env() -> None:
    """Ensure Langfuse SDK sees LANGFUSE_HOST / LANGFUSE_BASE_URL consistently."""
    host = (
        os.environ.get("LANGFUSE_HOST", "").strip()
        or os.environ.get("LANGFUSE_BASE_URL", "").strip()
        or config.LANGFUSE_HOST
    )
    if host:
        os.environ.setdefault("LANGFUSE_HOST", host)
        os.environ.setdefault("LANGFUSE_BASE_URL", host)


def build_langfuse_callback() -> Any | None:
    """Create a Langfuse LangChain/LangGraph CallbackHandler if enabled, else return None."""
    if not is_langfuse_enabled():
        return None
    _sync_langfuse_env()
    try:
        from langfuse.langchain import CallbackHandler  # Langfuse v3+ / v5+

        return CallbackHandler()
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler as V2CallbackHandler  # Langfuse v2 fallback

            return V2CallbackHandler(
                public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", config.LANGFUSE_PUBLIC_KEY),
                secret_key=os.environ.get("LANGFUSE_SECRET_KEY", config.LANGFUSE_SECRET_KEY),
                host=os.environ.get("LANGFUSE_HOST", config.LANGFUSE_HOST),
            )
        except Exception:
            logger.warning("Langfuse is enabled but CallbackHandler could not be imported.", exc_info=True)
            return None
    except Exception:
        logger.warning("Failed to initialize Langfuse CallbackHandler; tracing skipped.", exc_info=True)
        return None


def build_langgraph_invoke_config(
    *,
    session_id: str,
    lang: str,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Build the LangGraph ``config`` dict with optional thread_id and Langfuse callbacks."""
    cfg: dict[str, Any] = {}
    if thread_id is not None:
        cfg["configurable"] = {"thread_id": thread_id}

    handler = build_langfuse_callback()
    if handler is not None:
        cfg["callbacks"] = [handler]
        cfg["run_name"] = "nti-chatbot-turn"
        cfg["metadata"] = {
            "langfuse_session_id": session_id,
            "langfuse_tags": [f"lang:{lang}", "nti-chatbot"],
            "lang": lang,
        }
    return cfg


@contextmanager
def trace_chat_turn(
    *,
    session_id: str,
    lang: str,
    message: str,
):
    """Wrap one chat turn in a Langfuse trace recording ``tool_used`` and final metadata."""

    def _noop(_result: dict[str, Any]) -> None:
        return None

    if not is_langfuse_enabled():
        yield _noop
        return

    _sync_langfuse_env()
    try:
        from langfuse import get_client, propagate_attributes

        client = get_client()
    except Exception:
        logger.warning("Failed to initialize Langfuse client; tracing skipped.", exc_info=True)
        yield _noop
        return

    with propagate_attributes(
        session_id=session_id,
        tags=[f"lang:{lang}", "nti-chatbot"],
        trace_name="nti-chatbot-turn",
    ):
        with client.start_as_current_observation(
            name="nti-chatbot-turn",
            as_type="agent",
            input={"message": message, "lang": lang, "session_id": session_id},
        ) as span:

            def _record(result: dict[str, Any]) -> None:
                try:
                    tool_used = result.get("selected_tool") or "none"
                    status = result.get("execution_status") or "unknown"
                    resp = result.get("response")
                    answer = getattr(resp, "answer", None) if resp is not None else None
                    refused = bool(getattr(resp, "refused", False)) if resp is not None else None
                    citations = [
                        {"title": c.title, "url": c.url}
                        for c in (getattr(resp, "citations", None) or [])
                    ]
                    rewritten = result.get("rewritten_query")

                    span.update(
                        output={
                            "tool_used": tool_used,
                            "execution_status": status,
                            "answer": answer,
                            "refused": refused,
                            "citations": citations,
                        },
                        metadata={
                            "tool_used": tool_used,
                            "execution_status": status,
                            "before_rewrite": message,
                            "after_rewrite": rewritten or message,
                            "memory_rewrite": rewritten is not None,
                            "refused": refused,
                            "citations_count": len(citations),
                        },
                    )
                    with propagate_attributes(
                        tags=[f"tool:{tool_used}", f"status:{status}"],
                        metadata={"tool_used": str(tool_used), "execution_status": str(status)},
                    ):
                        pass
                except Exception:
                    logger.debug("Failed to record Langfuse trace result.", exc_info=True)

            yield _record


@contextmanager
def trace_semantic_cache():
    """Create a child observation for one knowledge-cache lookup and its outcome."""

    def _noop(_result: dict[str, Any]) -> None:
        return None

    if not is_langfuse_enabled():
        yield _noop
        return

    _sync_langfuse_env()
    try:
        from langfuse import get_client

        client = get_client()
        observation_context = client.start_as_current_observation(
            name="semantic-cache",
            as_type="span",
            input={"component": "knowledge-answer-cache"},
        )
        span = observation_context.__enter__()
    except Exception:
        logger.warning("Failed to initialize Langfuse cache span; tracing skipped.", exc_info=True)
        yield _noop
        return

    def _record(result: dict[str, Any]) -> None:
        try:
            span.update(output=result, metadata=result)
        except Exception:
            logger.debug("Failed to record Langfuse cache result.", exc_info=True)

    try:
        yield _record
    except BaseException as exc:
        try:
            observation_context.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:
            logger.debug("Failed to close Langfuse cache span.", exc_info=True)
        raise
    else:
        try:
            observation_context.__exit__(None, None, None)
        except Exception:
            logger.debug("Failed to close Langfuse cache span.", exc_info=True)


def flush_langfuse() -> None:
    """Flush pending Langfuse traces cleanly on application shutdown."""
    if not is_langfuse_enabled():
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:
        logger.debug("Langfuse flush skipped or failed.", exc_info=True)
