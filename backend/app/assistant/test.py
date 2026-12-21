"""Does the agent's LLM pick the right tool from what the visitor means?

    cd backend
    python eval_tool_routing.py            # uses the LLM from .env (Groq or Ollama)

It runs ONLY the agent's tool choice (no tool, no Qdrant, no RAG): each labeled message goes to the
agent node exactly as a real turn would, with the session state a real turn would have (a
recommendation or a complaint waiting for an answer), and the tool the LLM picked is compared with
the expected one. `none` means the LLM answered a greeting itself.

To check a change of the system prompt or of a tool description, run it before and after and compare
the accuracy and the lines marked MISS.
"""

from __future__ import annotations

import sys
from typing import Any

from langchain_core.messages import HumanMessage

from app.assistant.graph import MainAssistantAgent
from app.chat.demo import detect_lang

_ASKED_BACKGROUND: dict[str, Any] = {
    "recommendation": {"profile": {"interests": ["cloud"]}, "asks": 1},
}
_ASKED_PROBLEM: dict[str, Any] = {
    "complaint": {"program_id": None, "problem": "", "asks": 1},
}

# (message, expected tool, extra session state)
CASES: list[tuple[str, str, dict[str, Any]]] = [
    # facts about NTI -> knowledge
    ("ما شروط القبول في HireReady؟", "knowledge", {}),
    ("How do I apply to DEY?", "knowledge", {}),
    ("فين فرع الإسكندرية؟", "knowledge", {}),
    ("كام مصاريف الـ Upskilling؟", "knowledge", {}),
    ("إيه التراكات الموجودة في Creativa؟", "knowledge", {}),
    ("إيه الأوراق المطلوبة للتقديم؟", "knowledge", {}),
    # about the visitor themself -> personalization
    ("أنا خريج هندسة وعايز أقدم في ايه؟", "personalization", {}),
    ("أقدر أقدم وأنا عندي 23 سنة؟", "personalization", {}),
    ("رشحلي تراك مناسب", "personalization", {}),
    ("Recommend a program for me", "personalization", {}),
    ("I am 22 and want to apply", "personalization", {}),
    ("عايزة أقدم", "personalization", {}),
    # a problem or a complaint -> complaints
    ("عايز اقدم شكوى", "complaints", {}),
    ("الموقع مبيفتحش ومحدش رد عليا من اسبوعين", "complaints", {}),
    ("I want to complain about the training staff", "complaints", {}),
    # only a greeting -> no tool
    ("السلام عليكم", "none", {}),
    ("شكراً", "none", {}),
    # a recommendation waits for an answer
    ("خريج هندسة", "personalization", _ASKED_BACKGROUND),
    ("طالب في سنة تالتة حاسبات", "personalization", _ASKED_BACKGROUND),
    ("عندي 24 سنة وبعرف Python", "personalization", _ASKED_BACKGROUND),
    ("فين فرع الإسكندرية؟", "knowledge", _ASKED_BACKGROUND),
    ("عايز اقدم شكوى", "complaints", _ASKED_BACKGROUND),
    # a complaint waits for an answer
    ("الموقع مبيفتحش ومحدش بيرد", "complaints", _ASKED_PROBLEM),
    ("ما شروط HireReady؟", "knowledge", _ASKED_PROBLEM),
    ("رشحلي تراك مناسب", "personalization", _ASKED_PROBLEM),
]


def run_eval(
    agent: MainAssistantAgent, cases: list[tuple[str, str, dict[str, Any]]] = CASES
) -> list[tuple[str, str, str, bool]]:
    """(message, expected, chosen, ok) for every case. Only the agent node runs."""
    results = []
    for message, expected, extra in cases:
        state: dict[str, Any] = {
            "messages": [HumanMessage(content=message)],
            "session_id": "eval",
            "message": message,
            "lang": detect_lang(message),
            "rewritten_query": None,
            "response": None,
            **extra,
        }
        out = agent._node_agent(state)  # noqa: SLF001 - the point is the tool choice of this node
        chosen = out.get("selected_tool") or "none"
        results.append((message, expected, chosen, chosen == expected))
    return results


def main() -> int:
    from app.assistant.graph import build_main_assistant
    from app.chat.llm import make_llm

    class _Pipeline:  # the tools are never run here; the registry only needs these two
        llm = make_llm()

        def answer(self, question: str, lang: str):
            raise RuntimeError("the evaluation does not run the tools")

    agent = build_main_assistant(
        _Pipeline(),
        enable_memory=False,
        summary_llm=lambda m: "",
        rewrite_llm=lambda m: "",
        complaint_llm=lambda m: "",
    )
    results = run_eval(agent)
    for message, expected, chosen, ok in results:
        print(f"{'ok  ' if ok else 'MISS'} expected={expected:<16} got={chosen:<16} | {message}")
    right = sum(1 for *_, ok in results if ok)
    print(f"\n{right}/{len(results)} correct ({right / len(results):.0%})")
    return 0 if right == len(results) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())