"""Comprehensive tests for the chunk-derived SQLite Interview Question Bank,
entry classification, dynamic SQLite-backed resolution, idempotent seeding,
dynamic SQL extensibility (questions + tracks), multi-turn session clarification,
LangGraph MainAssistantAgent integration, and RAG isolation.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage

from app.assistant.graph import MainAssistantAgent
from app.assistant.interview_tool import run_interview_turn
from app.assistant.tools import ToolRegistry, make_interview_tool, make_knowledge_tool
from app.contract import ChatRequest, ChatResponse
from app.interview_bank.catalog_extractor import extract_catalog_from_chunks
from app.interview_bank.db import (
    backup_db,
    insert_question,
    list_initiatives_from_db,
    list_tracks_from_db,
    migrate_integrity_constraints,
    normalize_question_key,
    query_approved_questions,
    sync_catalog_to_db,
)
from app.interview_bank.resolver import (
    resolve_category_filter,
    resolve_difficulty_filter,
    resolve_initiative_and_track,
)
from scripts.seed_interview_questions import seed_database


def test_chunk_catalog_extraction_and_classification() -> None:
    initiatives, tracks = extract_catalog_from_chunks()
    assert len(initiatives) == 14
    assert len(tracks) == 163

    by_type = Counter(t.entry_type for t in tracks)
    assert by_type["training_track"] == 137
    assert by_type["diploma_specialization"] == 7
    assert by_type["academy_program"] == 12
    assert by_type["exam_specialization"] == 7

    eligible = [t for t in tracks if t.interview_eligible]
    excluded = [t for t in tracks if not t.interview_eligible]
    assert len(eligible) == 144
    assert len(excluded) == 19
    assert all(t.entry_type in ("training_track", "diploma_specialization") for t in eligible)
    assert all(t.entry_type in ("academy_program", "exam_specialization") for t in excluded)

    # Verify both diploma initiatives have their exact chunk-derived specializations
    eng_specs = {t.name for t in eligible if t.initiative_id == "diploma-engineering"}
    prof_specs = {t.name for t in eligible if t.initiative_id == "diploma-professional"}
    assert len(eng_specs) == 4
    assert "Cybersecurity" in eng_specs
    assert "Embedded Systems" in eng_specs
    assert len(prof_specs) == 3
    assert "Artificial Intelligence and Data Science" in prof_specs
    assert "Applied Cybersecurity" in prof_specs


def test_idempotent_seeding_and_dynamic_sql_extensibility(tmp_path: Path) -> None:
    db = tmp_path / "interview_test.sqlite"

    # 1. First seed run: 14 initiatives, 163 catalog entries, 144 eligible tracks -> 576 questions
    s1 = seed_database(db)
    assert s1["initiatives_synced"] == 14
    assert s1["total_catalog_entries"] == 163
    assert s1["eligible_tracks_seeded"] == 144
    assert s1["excluded_entries"] == 19
    assert s1["questions_inserted"] == 576
    assert s1["duplicates_skipped"] == 0
    assert s1["errors"] == 0

    # 2. Verify 0 questions exist for excluded entry types (academy_program & exam_specialization)
    all_db_tracks = list_tracks_from_db(db, eligible_only=False)
    excluded_tracks = [t for t in all_db_tracks if not t.interview_eligible]
    assert len(excluded_tracks) == 19
    for excl in excluded_tracks:
        assert query_approved_questions(track_id=excl.id, db_path=db) == []

    # 3. Verify every eligible track has exactly 4 questions with 2 Beginner, 1 Intermediate, 1 Advanced
    eligible_tracks = list_tracks_from_db(db, eligible_only=True)
    assert len(eligible_tracks) == 144
    for tr in eligible_tracks:
        qs = query_approved_questions(track_id=tr.id, db_path=db)
        assert len(qs) == 4, f"Expected 4 questions for {tr.id}, got {len(qs)}"
        diffs = Counter(q.difficulty for q in qs)
        assert diffs == {"Beginner": 2, "Intermediate": 1, "Advanced": 1}, f"Bad difficulty mix for {tr.id}: {diffs}"
        assert all(q.status == "approved" and q.source_type == "ai_generated_sample" for q in qs)

    # 4. Insert a 5th approved question + a pending question via raw SQL (simulating DB Browser)
    track_id = "hireready-agentic-ai-developer"
    initial = query_approved_questions(track_id=track_id, db_path=db)
    manual_q = "How do you prevent infinite tool-calling loops in an Agentic AI workflow?"
    manual_a = "Enforce a strict max-step budget, track visited tool states, and fall back gracefully."
    with sqlite3.connect(str(db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO questions (
                initiative_id, track_id, question, normalized_question, expected_answer,
                category, difficulty, topic, language, status, source_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "hireready",
                track_id,
                manual_q,
                normalize_question_key(manual_q),
                manual_a,
                "Practical",
                "Advanced",
                "Agent Safety",
                "en",
                "approved",
                "manual_curator",
                "2026-12-26T00:00:00Z",
                "2026-12-26T00:00:00Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO questions (
                initiative_id, track_id, question, normalized_question, expected_answer,
                category, difficulty, topic, language, status, source_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "hireready",
                track_id,
                "Draft pending question that must stay hidden?",
                normalize_question_key("Draft pending question that must stay hidden?"),
                "Pending answer",
                "Technical",
                "Beginner",
                "Draft",
                "en",
                "pending",
                "ai_generated_llm",
                "2026-12-26T00:00:00Z",
                "2026-12-26T00:00:00Z",
            ),
        )
        conn.commit()

    # 5. Interview Tool immediately returns 5th approved question (and hides pending)
    resp, _ = run_interview_turn(
        ChatRequest(session_id="dyn-1", message="عايز أسئلة Agentic AI في HireReady", lang="ar"),
        db_path=db,
    )
    assert resp.interview_questions is not None
    assert resp.interview_questions.total_questions == 5
    returned_texts = [q.question for q in resp.interview_questions.questions]
    assert manual_q in returned_texts
    assert "Draft pending question that must stay hidden?" not in returned_texts

    # 6. Insert a BRAND-NEW track + question directly into SQLite (zero Python code changes!)
    new_tid = "hireready-quantum-cryptography"
    new_q = "What makes lattice-based cryptography resistant to Shor's algorithm?"
    with sqlite3.connect(str(db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO tracks (
                id, initiative_id, name, entry_type, interview_eligible,
                code, categories, url, aliases, source_chunk_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_tid,
                "hireready",
                "Quantum Cryptography",
                "training_track",
                1,
                None,
                '["Cybersecurity"]',
                "",
                '["Post-Quantum Security"]',
                "manual-sql",
                "2026-12-26T00:00:00Z",
                "2026-12-26T00:00:00Z",
            ),
        )
        conn.execute(
            """
            INSERT INTO questions (
                initiative_id, track_id, question, normalized_question, expected_answer,
                category, difficulty, topic, language, status, source_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "hireready",
                new_tid,
                new_q,
                normalize_question_key(new_q),
                "Lattice problems like LWE have no known polynomial-time quantum algorithm.",
                "Technical",
                "Advanced",
                "Post-Quantum Crypto",
                "en",
                "approved",
                "manual_curator",
                "2026-12-26T00:00:00Z",
                "2026-12-26T00:00:00Z",
            ),
        )
        conn.commit()

    # Dynamic SQLite resolver immediately finds the brand-new track without restart or code edits!
    resp_new_track, _ = run_interview_turn(
        ChatRequest(session_id="dyn-track", message="أسئلة Quantum Cryptography في HireReady", lang="ar"),
        db_path=db,
    )
    assert resp_new_track.reply_kind == "answer"
    assert resp_new_track.interview_questions is not None
    assert resp_new_track.interview_questions.track_id == new_tid
    assert resp_new_track.interview_questions.total_questions == 1
    assert resp_new_track.interview_questions.questions[0].question == new_q

    # 7. Edit one seeded row manually, then re-run seed script -> 0 duplicates, manual edits untouched!
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            "UPDATE questions SET expected_answer = 'MANUALLY_EDITED_ANSWER' WHERE id = ?",
            (initial[0].id,),
        )
        conn.commit()

    s2 = seed_database(db)
    assert s2["questions_inserted"] == 0
    assert s2["duplicates_skipped"] == 576
    assert s2["errors"] == 0

    after = query_approved_questions(track_id=track_id, db_path=db)
    assert len(after) == 5
    edited = next(q for q in after if q.id == initial[0].id)
    assert edited.expected_answer == "MANUALLY_EDITED_ANSWER"


def test_identical_question_allowed_across_different_tracks(tmp_path: Path) -> None:
    db = tmp_path / "shared_q.sqlite"
    sync_catalog_to_db(db)
    same_q = "What is the bias-variance tradeoff?"
    ok1 = insert_question(
        initiative_id="hireready",
        track_id="hireready-agentic-ai-developer",
        question=same_q,
        expected_answer="Answer for Agentic AI",
        category="Fundamentals",
        difficulty="Beginner",
        status="approved",
        db_path=db,
    )
    ok2 = insert_question(
        initiative_id="hireready",
        track_id="hireready-ai-in-data-analysis",
        question=same_q,
        expected_answer="Answer for AI in Data Analysis",
        category="Fundamentals",
        difficulty="Beginner",
        status="approved",
        db_path=db,
    )
    dup = insert_question(
        initiative_id="hireready",
        track_id="hireready-agentic-ai-developer",
        question="  what is the bias-variance tradeoff  ",
        expected_answer="Should be ignored",
        category="Fundamentals",
        difficulty="Beginner",
        status="approved",
        db_path=db,
    )
    assert ok1 is True
    assert ok2 is True
    assert dup is False


def test_general_program_and_track_resolution_arabic_english_and_diplomas(tmp_path: Path) -> None:
    db = tmp_path / "resolve.sqlite"
    seed_database(db)

    # 1. Ambiguous category in HireReady: AI matches multiple real catalog tracks
    res_ai = resolve_initiative_and_track(message="عايز أسئلة انترفيو في AI في هاير ريدى", db_path=db)
    assert res_ai.status == "ambiguous_track"
    assert res_ai.initiative is not None and res_ai.initiative.id == "hireready"
    cand_names = {t.name for t in res_ai.candidate_tracks}
    assert "Agentic AI Developer" in cand_names
    assert "Computer Vision and LLM Engineering" in cand_names
    assert len(res_ai.candidate_tracks) >= 3

    # 2. Ambiguous category in another domain (Cybersecurity in HireReady) — general, not AI-only!
    res_cyber = resolve_initiative_and_track(message="أسئلة Cybersecurity في هايرريدي", db_path=db)
    assert res_cyber.status == "ambiguous_track"
    assert res_cyber.initiative is not None and res_cyber.initiative.id == "hireready"
    assert len(res_cyber.candidate_tracks) >= 2

    # 3. Track belonging to multiple initiatives (NLP -> Upskilling & Summer Training)
    res_nlp = resolve_initiative_and_track(message="عايز أسئلة انترفيو NLP", db_path=db)
    assert res_nlp.status == "ambiguous_initiative"
    assert {p.id for p in res_nlp.candidate_initiatives} == {"upskilling", "summer-training"}

    # 4. Unique track + Arabic initiative alias resolves directly
    res_direct = resolve_initiative_and_track(message="أسئلة مقابلة UI/UX Design بكرياتيفا", db_path=db)
    assert res_direct.status == "resolved"
    assert res_direct.initiative is not None and res_direct.initiative.id == "creativa"
    assert res_direct.track is not None and res_direct.track.id == "creativa-ui-ux-design"

    # 5. Diploma specializations (Arabic & English) resolve directly!
    res_dip_eng = resolve_initiative_and_track(message="أسئلة Cybersecurity في البرنامج الهندسي", db_path=db)
    assert res_dip_eng.status == "resolved"
    assert res_dip_eng.initiative is not None and res_dip_eng.initiative.id == "diploma-engineering"
    assert res_dip_eng.track is not None and res_dip_eng.track.name == "Cybersecurity"

    res_dip_prof = resolve_initiative_and_track(
        message="Practice questions for Applied Cybersecurity in Professional Diploma",
        db_path=db,
    )
    assert res_dip_prof.status == "resolved"
    assert res_dip_prof.initiative is not None and res_dip_prof.initiative.id == "diploma-professional"
    assert res_dip_prof.track is not None and res_dip_prof.track.name == "Applied Cybersecurity"

    # 6. Unknown track never guesses
    res_unknown = resolve_initiative_and_track(
        message="عايز أسئلة Quantum Warp Drive في HireReady",
        initiative_hint="HireReady",
        track_hint="Quantum Warp Drive",
        db_path=db,
    )
    assert res_unknown.status == "unknown_track"
    assert res_unknown.track is None

    # 7. Category & difficulty filters in Arabic and English
    assert resolve_category_filter("أسئلة تقنية") == "Technical"
    assert resolve_category_filter("HR questions") == "HR & Behavioral"
    assert resolve_difficulty_filter("مستوى متقدم") == "Advanced"
    assert resolve_difficulty_filter("Beginner") == "Beginner"
    assert len(list_initiatives_from_db(db)) == 14


def test_session_clarification_flow_and_langgraph_integration(tmp_path: Path) -> None:
    db = tmp_path / "chat_flow.sqlite"
    seed_database(db)

    class _MockToolLLM:
        def __init__(self, responses):
            self._responses = list(responses)

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            return self._responses.pop(0)

    class _StubRag:
        def answer(self, q, lang):
            return ChatResponse(message_id="kb", answer=f"RAG:{q}", citations=[], refused=False)

    reg = ToolRegistry()
    reg.register(make_knowledge_tool(_StubRag(), cache=None))  # type: ignore[arg-type]
    reg.register(make_interview_tool(db_path=str(db)))

    mock_llm = _MockToolLLM([
        AIMessage(
            content="",
            tool_calls=[{
                "id": "call_iv_1",
                "name": "interview",
                "args": {"query": "عايز أسئلة انترفيو في AI في HireReady", "initiative": "HireReady", "track": "AI"},
            }],
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "call_iv_2",
                "name": "interview",
                "args": {"query": "Computer Vision", "track": "Computer Vision"},
            }],
        ),
    ])

    from app.assistant.session_store import SessionStore
    store = SessionStore(db_path=tmp_path / "sessions.sqlite")
    try:
        agent = MainAssistantAgent(reg, mock_llm, session_store=store)  # type: ignore[arg-type]

        r1 = agent.handle(ChatRequest(session_id="iv-sess-1", message="عايز أسئلة انترفيو في AI في HireReady", lang="ar"))
        assert r1.reply_kind == "clarify"
        assert r1.interview_questions is None
        assert any("Computer Vision" in opt.label for opt in r1.options)

        r2 = agent.handle(ChatRequest(session_id="iv-sess-1", message="Computer Vision", lang="ar"))
        assert r2.reply_kind == "answer"
        assert r2.interview_questions is not None
        assert r2.interview_questions.initiative_id == "hireready"
        assert r2.interview_questions.track_id == "hireready-computer-vision-and-llm-engineering"
        assert r2.interview_questions.total_questions == 4
        assert all(q.expected_answer for q in r2.interview_questions.questions)
    finally:
        store.close()


def test_runtime_interview_modules_make_no_llm_or_tavily_calls() -> None:
    import ast

    root = Path(__file__).resolve().parents[1] / "app"
    for rel in (
        "assistant/interview_tool.py",
        "interview_bank/db.py",
        "interview_bank/resolver.py",
        "interview_bank/terminology.py",
        "interview_bank/catalog_extractor.py",
    ):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name.lower() for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module.lower())
        for mod in imported_modules:
            assert "tavily" not in mod, f"{rel} must not import Tavily ({mod})"
            assert "interview_search" not in mod, f"{rel} must not depend on unmerged interview_search ({mod})"
            assert "chat.llm" not in mod and "httpx" not in mod and "openai" not in mod, (
                f"{rel} must not import LLM/HTTP client ({mod})"
            )


def test_database_integrity_constraints_and_triggers(tmp_path: Path) -> None:
    db = tmp_path / "integrity.sqlite"
    sync_catalog_to_db(db)

    # 1. Valid question referencing the correct Initiative and eligible Track is accepted
    ok = insert_question(
        initiative_id="hireready",
        track_id="hireready-agentic-ai-developer",
        question="What is a ReAct agent loop?",
        expected_answer="It alternates between reasoning steps and tool actions until reaching a final answer.",
        category="Fundamentals",
        difficulty="Beginner",
        topic="Agentic AI",
        status="approved",
        source_type="manual_curator",
        db_path=db,
    )
    assert ok is True

    with sqlite3.connect(str(db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")

        # 2. Inserting a question referencing a DIFFERENT Initiative than the Track's owner -> IntegrityError
        try:
            conn.execute(
                """
                INSERT INTO questions (
                    initiative_id, track_id, question, normalized_question, expected_answer,
                    category, difficulty, topic, language, status, source_type, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "creativa",
                    "hireready-agentic-ai-developer",
                    "Cross initiative invalid insert?",
                    "cross initiative invalid insert",
                    "Should fail",
                    "Technical",
                    "Intermediate",
                    "Test",
                    "en",
                    "approved",
                    "manual_curator",
                    "2026-12-27T00:00:00Z",
                    "2026-12-27T00:00:00Z",
                ),
            )
            raise AssertionError("Expected IntegrityError for cross-initiative INSERT")
        except sqlite3.IntegrityError:
            pass

        # 3. Updating a question to an invalid Initiative-Track relationship -> IntegrityError
        try:
            conn.execute(
                "UPDATE questions SET initiative_id = ? WHERE track_id = ?",
                ("creativa", "hireready-agentic-ai-developer"),
            )
            raise AssertionError("Expected IntegrityError for cross-initiative UPDATE")
        except sqlite3.IntegrityError:
            pass

        # Pick an ineligible track (interview_eligible = 0)
        ineligible = conn.execute(
            "SELECT id, initiative_id FROM tracks WHERE interview_eligible = 0 LIMIT 1"
        ).fetchone()
        assert ineligible is not None
        inelig_tid, inelig_iid = ineligible[0], ineligible[1]

        # 4. Inserting a question for an ineligible Track -> IntegrityError (trigger)
        try:
            conn.execute(
                """
                INSERT INTO questions (
                    initiative_id, track_id, question, normalized_question, expected_answer,
                    category, difficulty, topic, language, status, source_type, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inelig_iid,
                    inelig_tid,
                    "Ineligible track question?",
                    "ineligible track question",
                    "Should fail",
                    "Fundamentals",
                    "Beginner",
                    "Test",
                    "en",
                    "approved",
                    "manual_curator",
                    "2026-12-27T00:00:00Z",
                    "2026-12-27T00:00:00Z",
                ),
            )
            raise AssertionError("Expected IntegrityError for ineligible track INSERT")
        except sqlite3.IntegrityError:
            pass

        # 5. Updating an existing valid question to reference an ineligible Track -> IntegrityError (trigger)
        try:
            conn.execute(
                "UPDATE questions SET initiative_id = ?, track_id = ? WHERE track_id = ?",
                (inelig_iid, inelig_tid, "hireready-agentic-ai-developer"),
            )
            raise AssertionError("Expected IntegrityError for ineligible track UPDATE")
        except sqlite3.IntegrityError:
            pass


def test_legacy_migration_preserves_records_and_refresh_preserves_manual_edits(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite"

    # Build a legacy SQLite DB WITHOUT UNIQUE(id, initiative_id), composite FK, or triggers
    with sqlite3.connect(str(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE initiatives (
                id TEXT PRIMARY KEY, name_en TEXT NOT NULL, name_ar TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'program', source_url TEXT NOT NULL DEFAULT '',
                aliases TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE tracks (
                id TEXT PRIMARY KEY, initiative_id TEXT NOT NULL, name TEXT NOT NULL,
                entry_type TEXT NOT NULL DEFAULT 'training_track',
                interview_eligible INTEGER NOT NULL DEFAULT 1, code TEXT,
                categories TEXT NOT NULL DEFAULT '[]', url TEXT NOT NULL DEFAULT '',
                aliases TEXT NOT NULL DEFAULT '[]', source_chunk_id TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                FOREIGN KEY (initiative_id) REFERENCES initiatives(id) ON DELETE CASCADE
            );
            CREATE TABLE questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, initiative_id TEXT NOT NULL,
                track_id TEXT NOT NULL, question TEXT NOT NULL, normalized_question TEXT NOT NULL,
                expected_answer TEXT NOT NULL, category TEXT NOT NULL, difficulty TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT '', language TEXT NOT NULL DEFAULT 'en',
                status TEXT NOT NULL DEFAULT 'pending', source_type TEXT NOT NULL DEFAULT 'ai_generated_sample',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                UNIQUE(track_id, normalized_question),
                FOREIGN KEY (initiative_id) REFERENCES initiatives(id) ON DELETE CASCADE,
                FOREIGN KEY (track_id) REFERENCES tracks(id) ON DELETE CASCADE
            );
            INSERT INTO initiatives VALUES ('hireready', 'HireReady', 'هاير ريدي', 'program', '', '[]', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO initiatives VALUES ('creativa', 'Creativa', 'كرياتيفا', 'program', '', '[]', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO tracks VALUES ('hireready-agentic-ai-developer', 'hireready', 'Agentic AI Developer', 'training_track', 1, NULL, '["AI"]', '', '[]', 'c1', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO questions (id, initiative_id, track_id, question, normalized_question, expected_answer, category, difficulty, topic, language, status, source_type, created_at, updated_at)
            VALUES (42, 'hireready', 'hireready-agentic-ai-developer', 'Manual curated question?', 'manual curated question', 'Manual answer', 'Technical', 'Intermediate', 'Agents', 'en', 'approved', 'manual_curator', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO questions (id, initiative_id, track_id, question, normalized_question, expected_answer, category, difficulty, topic, language, status, source_type, created_at, updated_at)
            VALUES (43, 'hireready', 'hireready-agentic-ai-developer', 'Edited sample question?', 'edited sample question', 'Edited by human', 'Fundamentals', 'Beginner', 'Agents', 'en', 'approved', 'ai_generated_sample', '2026-01-01T00:00:00Z', '2026-01-02T00:00:00Z');
            """
        )
        conn.commit()

    # Back up, migrate once (returns True), migrate again (idempotent, returns False)
    bkp = backup_db(db)
    assert bkp.is_file()
    assert migrate_integrity_constraints(db) is True
    assert migrate_integrity_constraints(db) is False

    # Existing valid records and exact IDs preserved
    with sqlite3.connect(str(db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []
        ids = [r[0] for r in conn.execute("SELECT id FROM questions ORDER BY id").fetchall()]
        assert ids == [42, 43]

    # Safe refresh replaces only unmodified ai_generated_sample rows; manual + edited rows survive!
    summary = seed_database(db, refresh_samples=True)
    assert summary["errors"] == 0
    qs = query_approved_questions(track_id="hireready-agentic-ai-developer", db_path=db)
    q_texts = {q.question for q in qs}
    assert "Manual curated question?" in q_texts
    assert "Edited sample question?" in q_texts
    assert len(qs) == 6  # 2 preserved + 4 refreshed samples


def test_topic_extraction_cleanliness_and_domain_relevant_samples(tmp_path: Path) -> None:
    _inits, tracks = extract_catalog_from_chunks()
    eligible = [t for t in tracks if t.interview_eligible]
    assert len(eligible) == 144

    # 1. No audience descriptions, duration sentences, or markdown syntax in extracted topics
    forbidden = ("anyone who", "spanning ", "upon completion", "after completing", "hours", "**", "graduation project")
    for tr in eligible:
        for h in tr.topic_hints:
            low = h.lower()
            for bad in forbidden:
                assert bad not in low, f"Dirty topic {h!r} extracted for {tr.id}"

    # 2. Diploma specializations do NOT have invented synthetic topics
    diplomas = [t for t in eligible if t.entry_type == "diploma_specialization"]
    assert len(diplomas) == 7
    for dip in diplomas:
        for h in dip.topic_hints:
            assert "applied engineering" not in h.lower()
            assert "graduation project" not in h.lower()

    # 3. Seeded sample questions are domain-relevant (creative tracks don't ask about server load/telemetry)
    db = tmp_path / "quality.sqlite"
    s = seed_database(db)
    assert s["questions_inserted"] == 576
    motion_qs = query_approved_questions(track_id="creativa-2d-motion-graphics", db_path=db)
    assert len(motion_qs) == 4
    for q in motion_qs:
        assert "telemetry" not in q.expected_answer.lower()
        assert "anyone who" not in q.question.lower()
        assert "**" not in q.question and "**" not in q.topic


def test_initiative_scoped_track_clarification_across_all_initiatives(tmp_path: Path) -> None:
    """Regression test for cross-initiative candidate leakage (e.g., AI -> HireReady)."""
    db = tmp_path / "scoping.sqlite"
    seed_database(db)

    # 1. Exact reported bug scenario:
    #    Turn 1: broad category "AI" without initiative -> ambiguous_initiative (cross-initiative AI tracks held)
    #    Turn 2: user replies "هاير ريدي" -> MUST show ONLY HireReady's AI tracks (never Diploma/Creativa/ETA!)
    r1, prog1 = run_interview_turn(
        ChatRequest(session_id="scope-1", message="عايز أسئلة انترفيو في AI", lang="ar"),
        db_path=db,
    )
    assert r1.reply_kind == "clarify"
    assert prog1 is not None and prog1["awaiting"] == "initiative"
    assert len(prog1["candidate_track_ids"]) > 10  # cross-initiative AI candidates held

    # Turn 2a: user replies "هاير ريدي" (with LLM passing track_hint="AI")
    r2a, prog2a = run_interview_turn(
        ChatRequest(session_id="scope-1", message="هاير ريدي", lang="en"),
        held=prog1,
        initiative_hint="HireReady",
        track_hint="AI",
        db_path=db,
    )
    assert r2a.reply_kind == "clarify"
    assert prog2a is not None and prog2a["initiative_id"] == "hireready"
    hireready_ids = {t.id for t in list_tracks_from_db(db, eligible_only=True, initiative_id="hireready")}
    assert set(prog2a["candidate_track_ids"]).issubset(hireready_ids)
    assert len(prog2a["candidate_track_ids"]) == 4  # exact 4 AI tracks in HireReady
    opt_labels = {o.label for o in r2a.options}
    assert "Artificial Intelligence and Data Science" not in opt_labels
    assert "AI For Business" not in opt_labels
    assert "AI-Powered Software Development" not in opt_labels
    assert "Artificial Intelligence (AI)" not in opt_labels
    assert "and 16 more" not in r2a.answer
    assert "more)" not in r2a.answer  # all 4 fit cleanly without misleading "+N more"

    # Turn 2b: same Turn 2 WITHOUT track_hint (user just typed "هاير ريدي")
    r2b, prog2b = run_interview_turn(
        ChatRequest(session_id="scope-1b", message="هاير ريدي", lang="ar"),
        held=prog1,
        db_path=db,
    )
    assert r2b.reply_kind == "clarify"
    assert prog2b is not None and prog2b["initiative_id"] == "hireready"
    assert set(prog2b["candidate_track_ids"]).issubset(hireready_ids)
    assert len(prog2b["candidate_track_ids"]) == 4

    # Turn 3: user selects one of the scoped tracks -> resolves & preserves HireReady
    r3, prog3 = run_interview_turn(
        ChatRequest(session_id="scope-1", message="Agentic AI Developer", lang="en"),
        held=prog2a,
        db_path=db,
    )
    assert r3.reply_kind == "answer"
    assert r3.interview_questions is not None
    assert r3.interview_questions.initiative_id == "hireready"
    assert r3.interview_questions.track_id == "hireready-agentic-ai-developer"
    assert prog3 is not None and prog3["initiative_id"] == "hireready"

    # 2. Direct single-turn initiative clarification: "عايز أسئلة انترفيو في HireReady"
    res_hr = resolve_initiative_and_track(message="عايز أسئلة انترفيو في HireReady", db_path=db)
    assert res_hr.status == "need_track"
    assert res_hr.initiative is not None and res_hr.initiative.id == "hireready"
    assert len(res_hr.candidate_tracks) == len(hireready_ids) == 23
    assert all(t.initiative_id == "hireready" for t in res_hr.candidate_tracks)

    # 3. Verify strict initiative isolation across ALL initiatives with eligible tracks (Arabic & English)
    init_queries = [
        ("hireready", "هاير ريدي"),
        ("creativa", "كرياتيفا"),
        ("career-launch", "Career Launch"),
        ("upskilling", "ابسكيلنج"),
        ("summer-training", "التدريب الصيفي"),
        ("eta", "Huawei ETA"),
        ("diploma-engineering", "البرنامج الهندسي"),
        ("diploma-professional", "الدبلومة المهنية"),
        ("erp", "Odoo ERP"),
    ]
    for iid, query in init_queries:
        expected_tracks = list_tracks_from_db(db, eligible_only=True, initiative_id=iid)
        expected_ids = {t.id for t in expected_tracks}
        res = resolve_initiative_and_track(message=f"أسئلة انترفيو في {query}", db_path=db)
        assert res.initiative is not None and res.initiative.id == iid, f"Failed for {iid} ({query})"
        if res.status == "resolved":
            assert res.track is not None and res.track.initiative_id == iid
        else:
            assert res.status in ("need_track", "ambiguous_track")
            assert len(res.candidate_tracks) == len(expected_ids)
            assert all(t.initiative_id == iid for t in res.candidate_tracks)

    # 4. Shared track across multiple initiatives (NLP -> Upskilling & Summer Training)
    r_nlp1, prog_nlp1 = run_interview_turn(
        ChatRequest(session_id="scope-nlp", message="عايز أسئلة انترفيو NLP", lang="ar"),
        db_path=db,
    )
    assert r_nlp1.reply_kind == "clarify"
    assert prog_nlp1 is not None and prog_nlp1["awaiting"] == "initiative"
    # Picking "التدريب الصيفي" narrows held NLP candidates to the single Summer Training NLP track -> resolves directly!
    r_nlp2, _ = run_interview_turn(
        ChatRequest(session_id="scope-nlp", message="التدريب الصيفي", lang="ar"),
        held=prog_nlp1,
        db_path=db,
    )
    assert r_nlp2.reply_kind == "answer"
    assert r_nlp2.interview_questions is not None
    assert r_nlp2.interview_questions.initiative_id == "summer-training"
    assert "nlp" in r_nlp2.interview_questions.track_id

    # 5. Nonexistent track under a selected initiative -> no fabricated tracks, options strictly from that initiative
    r_bad, prog_bad = run_interview_turn(
        ChatRequest(session_id="scope-bad", message="أسئلة Quantum Warp في HireReady", lang="ar"),
        initiative_hint="HireReady",
        track_hint="Quantum Warp",
        db_path=db,
    )
    assert r_bad.reply_kind == "not_found"
    assert prog_bad is not None and prog_bad["initiative_id"] == "hireready"
    assert set(prog_bad["candidate_track_ids"]) == hireready_ids
    hr_names = {t.name for t in list_tracks_from_db(db, eligible_only=True, initiative_id="hireready")}
    assert len(r_bad.options) > 0
    assert all(o.label in hr_names for o in r_bad.options)


def test_session_memory_priority_never_falls_back_to_stale_track(tmp_path: Path) -> None:
    """Explicit new Track overrides held_track_id; unresolved new Track NEVER reuses stale Track."""
    db = tmp_path / "mem_prio.sqlite"
    seed_database(db)

    # Turn 1: AI in Creativa -> resolves AI For Business (held in session)
    r1, prog1 = run_interview_turn(
        ChatRequest(session_id="mp-1", message="عايز أسئلة AI في كرياتيفا", lang="ar"),
        db_path=db,
    )
    assert r1.reply_kind == "answer"
    assert r1.interview_questions is not None
    assert r1.interview_questions.track_id == "creativa-ai-for-business"
    assert prog1 is not None and prog1["track_id"] == "creativa-ai-for-business"

    # Turn 2: Explicit new Track in Arabic transliteration ("ماشين لرينج في كرياتيفا")
    # MUST override AI For Business and resolve Machine Learning for Data Analysis!
    r2, prog2 = run_interview_turn(
        ChatRequest(session_id="mp-1", message="عايز اسئله تراك ماشين لرينج في كرياتيفا", lang="ar"),
        held=prog1,
        db_path=db,
    )
    assert r2.reply_kind == "answer"
    assert r2.interview_questions is not None
    assert r2.interview_questions.initiative_id == "creativa"
    assert r2.interview_questions.track_id == "creativa-machine-learning-for-data-analysis"

    # Turn 3: Legitimate follow-up filter (NO new Track mentioned) -> reuses Machine Learning for Data Analysis!
    r3, prog3 = run_interview_turn(
        ChatRequest(session_id="mp-1", message="هاتلي أسئلة Advanced", lang="ar"),
        held=prog2,
        db_path=db,
    )
    assert r3.reply_kind == "answer"
    assert r3.interview_questions is not None
    assert r3.interview_questions.track_id == "creativa-machine-learning-for-data-analysis"
    assert r3.interview_questions.difficulty_filter == "Advanced"
    assert r3.interview_questions.total_questions == 1

    # Turn 4: Explicit UNRESOLVED new Track (WITHOUT track_hint!) -> MUST return not_found, NEVER old Track!
    r4, prog4 = run_interview_turn(
        ChatRequest(session_id="mp-1", message="عايز اسئله تراك بلوك تشين في كرياتيفا", lang="ar"),
        held=prog3,
        db_path=db,
    )
    assert r4.reply_kind == "not_found"
    assert r4.interview_questions is None
    assert prog4 is not None and prog4["initiative_id"] == "creativa"
    assert prog4["track_id"] is None

    # Turn 5: Changing Initiative invalidates incompatible held Track from Creativa!
    r5, prog5 = run_interview_turn(
        ChatRequest(session_id="mp-1", message="عايز أسئلة في Career Launch", lang="ar"),
        held=prog2,
        db_path=db,
    )
    assert r5.reply_kind == "clarify"
    assert prog5 is not None and prog5["initiative_id"] == "career-launch"
    assert prog5["track_id"] is None


def test_bilingual_track_understanding_and_dynamic_sqlite_derivation(tmp_path: Path) -> None:
    """General Arabic/English terminology & derived-alias resolution across domains + dynamic SQLite tracks."""
    db = tmp_path / "bilingual.sqlite"
    seed_database(db)

    # Multi-domain Arabic transliteration, semantic equivalent, abbreviation, and symbol-preserving tests
    cases = [
        ("ماشين لرينج في كرياتيفا", "creativa", "creativa-machine-learning-for-data-analysis"),
        ("تعلم الآلة في التدريب الصيفي", "summer-training", "summer-training-machine-learning"),
        ("كمبيوتر فيجن في هاير ريدي", "hireready", "hireready-computer-vision-and-llm-engineering"),
        ("سايبر سيكيوريتي في كارير لانش", "career-launch", "career-launch-cybersecurity-technologies-and-operations"),
        ("أمن سيبراني في الدبلومة المهنية", "diploma-professional", "diploma-professional-applied-cybersecurity"),
        ("سي سي ان ايه في كرياتيفا", "creativa", "creativa-ccna-routing-and-switching"),
        ("دوت نت في كرياتيفا", "creativa", "creativa-net-enterprise-professional-development"),
        ("رياكت في كرياتيفا", "creativa", "creativa-frontend-developer-using-react-js-210-hours"),
        ("يو اي يو اكس في كرياتيفا", "creativa", "creativa-ui-ux-design"),
        ("موشن جرافيك في كرياتيفا", "creativa", "creativa-2d-motion-graphics"),
        ("اودو في هاير ريدي", "hireready", "hireready-odoo-erp-specialist"),
        ("التسويق الرقمي في كرياتيفا", "creativa", "creativa-digital-marketing"),
    ]
    for query, exp_init, exp_track in cases:
        res = resolve_initiative_and_track(message=query, db_path=db)
        assert res.status == "resolved", f"Expected resolved for {query!r}, got {res.status}"
        assert res.initiative is not None and res.initiative.id == exp_init, f"Wrong init for {query!r}"
        assert res.track is not None and res.track.id == exp_track, f"Wrong track for {query!r}: {res.track}"

    # Dynamic SQLite tracks: insert 2 new tracks directly into SQLite (zero code changes!)
    with sqlite3.connect(str(db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        for tid, tname in (
            ("hireready-deep-learning-for-medical-imaging", "Deep Learning for Medical Imaging"),
            ("hireready-deep-learning-for-robotics", "Deep Learning for Robotics"),
        ):
            conn.execute(
                """
                INSERT INTO tracks (
                    id, initiative_id, name, entry_type, interview_eligible,
                    code, categories, url, aliases, source_chunk_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid, "hireready", tname, "training_track", 1, None,
                    '["Artificial intelligence"]', "", "[]", "manual-sql",
                    "2026-12-27T00:00:00Z", "2026-12-27T00:00:00Z",
                ),
            )
        conn.commit()

    # Official name resolves directly
    res_exact = resolve_initiative_and_track(
        message="Deep Learning for Medical Imaging in HireReady", db_path=db
    )
    assert res_exact.status == "resolved"
    assert res_exact.track is not None and res_exact.track.id == "hireready-deep-learning-for-medical-imaging"

    # Arabic transliteration ("ديب ليرنينج") dynamically matches BOTH new tracks -> ambiguous_track!
    res_amb = resolve_initiative_and_track(message="ديب ليرنينج في هاير ريدي", db_path=db)
    assert res_amb.status == "ambiguous_track"
    assert res_amb.initiative is not None and res_amb.initiative.id == "hireready"
    assert {t.id for t in res_amb.candidate_tracks} == {
        "hireready-deep-learning-for-medical-imaging",
        "hireready-deep-learning-for-robotics",
    }


def test_30_track_audit_terminology_fixes_ambiguity_and_negatives(tmp_path: Path) -> None:
    """Verify positive matches, legitimate ambiguities, and semantic negative tests from the 30-track audit."""
    db = tmp_path / "audit30.sqlite"
    seed_database(db)

    # 1. Positive matches (Arabic & short English queries)
    positive_cases = [
        ("تطوير التطبيقات في HireReady", "hireready", "hireready-application-development-and-integration"),
        ("تطبيقات الموبايل في كرياتيفا", "creativa", "creativa-mobile-app-development"),
        ("ميكروكنترولر في التدريب الصيفي", "summer-training", "summer-training-microcontroller-based-systems"),
        ("Microcontroller in Summer Training", "summer-training", "summer-training-microcontroller-based-systems"),
        ("AVR في Upskilling", "upskilling", "upskilling-microcontroller-architecture-and-interfacing-with-avr"),
        ("ARM Cortex في Upskilling", "upskilling", "upskilling-microcontroller-architecture-and-interfacing-with-arm-cortex"),
        ("فورتي جيت في Upskilling", "upskilling", "upskilling-fortigate-security"),
        ("FortiGate in Upskilling", "upskilling", "upskilling-fortigate-security"),
        ("حوكمة ومخاطر في Upskilling", "upskilling", "upskilling-governance-risk-compliance-grc"),
        ("داتا سنتر في التدريب الصيفي", "summer-training", "summer-training-building-datacenters"),
        ("التوأم الرقمي في HireReady", "hireready", "hireready-digital-twin-engineering"),
        ("ويندوز سيرفر في التدريب الصيفي", "summer-training", "summer-training-windows-server-administrations"),
        ("أوبن ران في Upskilling", "upskilling", "upskilling-5g-o-ran-open-ran-architecture-procedures-and-use-cases"),
        ("Defensive Security in HireReady", "hireready", "hireready-defensive-security-solutions"),
        ("HCIA Datacom in Upskilling", "upskilling", "upskilling-hcia-datacom-v1"),
    ]
    for query, exp_init, exp_track in positive_cases:
        res = resolve_initiative_and_track(message=query, db_path=db)
        assert res.status == "resolved", f"Expected resolved for {query!r}, got {res.status} ({[t.name for t in res.candidate_tracks]})"
        assert res.initiative is not None and res.initiative.id == exp_init
        assert res.track is not None and res.track.id == exp_track, f"Wrong track for {query!r}: {res.track}"

    # 2. Legitimate ambiguities (must clarify, never arbitrarily select first)
    # 2a. Microcontroller in Upskilling -> clarifies between ARM Cortex & AVR
    res_mc = resolve_initiative_and_track(message="ميكروكنترولر في Upskilling", db_path=db)
    assert res_mc.status == "ambiguous_track"
    assert res_mc.initiative is not None and res_mc.initiative.id == "upskilling"
    assert {t.id for t in res_mc.candidate_tracks} == {
        "upskilling-microcontroller-architecture-and-interfacing-with-arm-cortex",
        "upskilling-microcontroller-architecture-and-interfacing-with-avr",
    }

    # 2b. Generic Firewall in Upskilling -> clarifies between Multivendor Firewalls & Sophos Firewall
    res_fw = resolve_initiative_and_track(message="فايروول في Upskilling", db_path=db)
    assert res_fw.status == "ambiguous_track"
    assert res_fw.initiative is not None and res_fw.initiative.id == "upskilling"
    assert len(res_fw.candidate_tracks) >= 2
    assert all(t.initiative_id == "upskilling" for t in res_fw.candidate_tracks)

    # 2c. Generic Security in HireReady -> clarifies across security tracks (never picks one arbitrarily)
    res_sec = resolve_initiative_and_track(message="سيكيوريتي في HireReady", db_path=db)
    assert res_sec.status == "ambiguous_track"
    assert res_sec.initiative is not None and res_sec.initiative.id == "hireready"
    assert len(res_sec.candidate_tracks) >= 2
    assert all(t.initiative_id == "hireready" for t in res_sec.candidate_tracks)

    # 3. Negative semantic tests
    # 3a. Application Development must NOT resolve to M-NOVA Mobile Network Planning
    res_app = resolve_initiative_and_track(message="تطوير التطبيقات في هاير ريدي", db_path=db)
    assert res_app.track is not None and "m-nova" not in res_app.track.id
    assert res_app.track.id == "hireready-application-development-and-integration"

    # 3b. GRC must NOT resolve to generic Cybersecurity even when query contains a security word
    res_grc = resolve_initiative_and_track(message="حوكمة الامن السيبراني في ابسكيلنج", db_path=db)
    assert res_grc.track is None or "cybersecurity-operations" not in res_grc.track.id
    if res_grc.status == "resolved":
        assert "grc" in res_grc.track.id
    else:
        assert all("grc" in t.id for t in res_grc.candidate_tracks)

    # 3c. RTOS must NOT resolve merely because the user says Automotive (test with an RTOS-only track)
    with sqlite3.connect(str(db)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            INSERT INTO tracks (
                id, initiative_id, name, entry_type, interview_eligible,
                code, categories, url, aliases, source_chunk_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "hireready-rtos-internals", "hireready", "Real-Time Operating Systems (RTOS)",
                "training_track", 1, None, '["Electronics and Embedded Systems"]',
                "", "[]", "manual-sql", "2026-12-27T00:00:00Z", "2026-12-27T00:00:00Z",
            ),
        )
        conn.commit()
    res_auto = resolve_initiative_and_track(message="اوتوموتيف في هاير ريدي", db_path=db)
    assert res_auto.status == "unknown_track", f"Automotive must not match RTOS-only track: {res_auto}"
    assert res_auto.track is None




