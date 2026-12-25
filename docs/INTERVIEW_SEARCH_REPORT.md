# NTI AI Assistant — Interview Experience Search Tool Report

This is the single consolidated report documenting the design, implementation, verification, integration, and UI improvements for the NTI AI Assistant **Interview Experience Search Tool**.

---

## 1. Purpose & Architecture

The tool helps prospective NTI applicants prepare for interviews by discovering **real, publicly shared interview questions** without fabricating questions or confusing general practice questions with NTI-reported experiences.

### Core Modules
- **Isolated Search Engine (`backend/app/interview_search/`):**
  - `config.py` — environment-driven configuration (`TAVILY_API_KEY`, bounded query/result/extraction budgets, isolated SQLite DB path). API keys are masked in `repr()` and sanitized from errors.
  - `providers/base.py` & `providers/tavily.py` — provider-agnostic `SearchProvider` protocol and Tavily REST adapter (`POST /search`, `POST /extract`) with SSRF protection, timeouts, retry/rate-limit handling, and safe float score parsing.
  - `query_builder.py` — strict official catalog resolution (`programs.yaml` / `tracks.yaml`), language-independent multilingual query generation (Arabic, English, mixed), independent Path A (Actual NTI) and Path B (Common track-specific) queries, and deterministic budget allocation (`allocate_dual_path_queries()`).
  - `verifier.py` — dual-path evidence verification, NTI identity & brand-collision disambiguation, social-media comment/reply isolation, question-level intent filtering (excluding eligibility/logistics/program-info/meta-FAQ headings), bounded Markdown heading scope linkage (`_attach_common_heading_scopes()`), verbatim question extraction (explicit `?`/`؟`, quoted, bold Q-lines, narrative prose, and imperative prompts in bounded Common lists), and track relevance checks.
  - `dedup.py` — deduplication preserving all unique independent source attributions and keeping `actual_interview` over `common_interview_question`.
  - `ranker.py` — scores and partitions Actual results strictly into `exact_track_match`, `program_level_match`, `different_track`, and `nti_related_evidence`.
  - `store.py` — isolated SQLite WAL historical store with normalized `sources` / `experiences` / `experience_sources` tables, idempotent `question_type` migration, and no-downgrade upserts (`common_interview_question` records are excluded from NTI-specific persistence).
  - `service.py` — orchestrates the Actual-first adaptive extraction pipeline (batch size `2`, target `6` unique page-verified Actual questions, stall pivot after `4` Actual URLs and `2` consecutive stalled batches, independent `consecutive_extract_errors` circuit-breaker, hard global `max_extract_urls` cap with no refunds, and full-page Tavily extraction using `query=None`).
- **LangGraph Integration (`backend/app/assistant/`):**
  - `interview.py` — lazy adapter connecting `InterviewSearchService` to the assistant, resolving program/track/type from inputs and session memory, separating Actual sub-buckets from Common results, formatting clickable Markdown question links with external-link icons and compact verification attribution (`Page Verified` / `Snippet Only` / `Partially Verified`), and supporting Arabic/English/mixed framing.
  - `tools.py` & `graph.py` — registers the `interview` tool with direct-return behavior (preserving exact labels and citations) and aligns `ASSISTANT_SYSTEM_PROMPT` to distinguish `interview` requests from official admission-process `knowledge` queries.
- **Frontend Rendering (`frontend/nti-website-ui/`):**
  - `ask-nti-widget.js` & `ask-nti-chat-hd.css` — added `safeExternalUrl()` and `createExternalLinkIcon()` so external interview source URLs render as real clickable `<a target="_blank" rel="noopener noreferrer">` links and compact inline SVG external-link icon buttons (`Open source` / `فتح المصدر`) rather than plain text.

---

## 2. Key Safeguards & Design Guarantees

1. **Strict Program & Track Resolution:** Unknown names (e.g., `"Google"`) are never prefixed with `"NTI"` and return `unsupported_program`. Ambiguous umbrellas (e.g., `"DEY"`, `"NTI"`) return `clarification_required`. Unsupported tracks return `[]` for Common search (never mapped to AI/Data Science).
2. **Actual vs. Common Separation:**
   - **Path A (`actual_interview`):** requires explicit NTI/program anchor and explicit interview-event evidence within the same isolated evidence unit.
   - **Path B (`common_interview_question`):** independent track-specific queries with no NTI/HireReady anchor; requires direct interview-question context (bounded list or bounded Markdown heading scope) and track relevance; always labeled as general practice, never attributed to NTI.
   - **Priority:** Actual always appears first and wins deduplication. Common fills only the remaining gap toward the target of `6` verified questions.
3. **Anti-Collision & Noise Filtering:** Rejects unrelated HireReady SaaS brand collisions, unrelated NTI acronym corporate HR reviews, bare geographic URL anchors (`reddit.com/r/Egypt/`), UI boilerplate, applicant eligibility/logistics/program-info questions, and blog meta-FAQ headings (e.g., `"What are common interview questions in AI / ML roles?"`).
4. **Language-Independent Retrieval:** The `language` parameter is retained for backward compatibility and does **not** restrict search queries to one language. Arabic, English, and mixed queries are always interleaved within `max_queries`. Original source question wording is preserved verbatim.
5. **Budget & Failure Safety:** Hard caps on `max_queries` and `max_extract_urls`; failed/omitted URLs are never refunded; shared URLs are extracted once; `consecutive_extract_errors` stops redundant Common extraction calls after 2 consecutive provider failures while preserving honest `snippet_only` fallback and `partial` status. Search errors remain distinct from empty results.
6. **Full-Page Extraction:** Omitting Tavily's chunk-filtering `query` parameter during `/extract` increased real-world extracted content by **10.3x–11.9x** (Futurense: `1,994 → 20,492` chars; RefOnte: `1,959 → 23,383` chars) within the exact same single call and credit budget.

---

## 3. Validation Summary

- **Automated Test Suites (all passing):**
  - `backend/tests/interview_search/` — **194 passed** (resolution, brand/acronym disambiguation, comment isolation, intent classification, dual-path verification, adaptive extraction, failure hardening, multilingual queries, meta-FAQ rejection, bounded heading linkage, SQLite migrations, full-page extraction).
  - `backend/tests/assistant/test_interview_tool.py` & `test_interview_formatting.py` — **9 passed** (tool registration, direct return, separation of Actual/Common buckets, clickable Markdown formatting, empty category handling).
  - `frontend/nti-website-ui/tests/widget-interview-links.test.js` — valid syntax (`node --check`); runtime assertions skipped in this environment because `jsdom` is not installed.
  - `git diff --check` — clean (exit code `0`).
- **Live Tavily End-to-End Validation:**
  - `ai_ar` (`NTI HireReady — AI`): `status=success`, `actual=0`, **`common=6`** (`page_verified=True`, verbatim from `verticalinstitute.com`), `adapter_refused=False`.
  - `ds_en` (`NTI HireReady — Data Science`): `status=success`, `actual=0`, **`common=6`** (`page_verified=True`, verbatim from `linkedin.com/pulse/data-analytics-coding-...`), `adapter_refused=False`.
  - Direct article checks: **Futurense AI/ML** (`8` accepted Common Qs, `0` meta-FAQs) and **RefOnte Data Science** (`2` accepted Common Qs, `1` meta-FAQ rejected).
  - **Zero** false Actual classifications across all live probes.
- **Live LLM Routing (Phase 2.3):** `GroqLLM` (`qwen/qwen3.8-27b`) passed **5/5** routing cases (`interview` vs `knowledge` vs clarification).

---

## 4. Known Remaining Limitations

- Actual NTI HireReady interview experiences are scarce in public search results due to SaaS brand collisions and blocked Facebook/LinkedIn pages; returning `0` Actual results with verified Common fallback is expected honest behavior.
- `_detect_response_style()` in `interview.py` can classify an Arabic message mentioning an English brand/track token (e.g., `HireReady AI`) as `mixed`.
- Cross-path deduplication uses exact normalized wording rather than cross-language semantic matching.
- Non-AI/Data Science tracks currently have 1 Arabic Path B query template each.
- `SearchQualityMetrics` combines Path A and Path B raw hit counts rather than splitting metrics per path.
