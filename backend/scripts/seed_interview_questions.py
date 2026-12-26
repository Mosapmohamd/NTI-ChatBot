"""Idempotent initial seed & safe sample refresh script for the NTI SQLite Interview Question Bank.

Primary source of truth:
- Extracts ALL Initiatives and classified Tracks/Specializations directly from
  ``data/chunked/chunks.jsonl`` via ``app.interview_bank.catalog_extractor``.
- Ensures composite foreign key integrity and eligibility triggers via ``init_db()``.
- Syncs all Initiatives (14) and all classified catalog entries (163) into SQLite.
- Seeds **exactly 4** domain-aware, topic-relevant AI-generated sample practice questions
  ONLY for eligible interview tracks (``interview_eligible = True``: 137 ``training_track``
  + 7 ``diploma_specialization`` = 144 tracks → 576 questions).
- Generates **0 questions** for excluded entries (``academy_program``, ``exam_specialization``)
  and trackless initiatives.

Difficulty distribution per eligible track:
- 2 Beginner
- 1 Intermediate
- 1 Advanced

Safety & Idempotency:
- Default run: strictly idempotent via ``UNIQUE(track_id, normalized_question)`` +
  ``INSERT OR IGNORE``. Never deletes or overwrites any existing records.
- ``--refresh-samples``: creates a timestamped SQLite backup first, then replaces ONLY
  unmodified temporary sample rows (``source_type = 'ai_generated_sample' AND updated_at = created_at``),
  preserving all manually inserted and manually edited questions untouched.

Usage:
    python backend/scripts/seed_interview_questions.py
    python backend/scripts/seed_interview_questions.py --refresh-samples
    python backend/scripts/seed_interview_questions.py --db path/to/custom.sqlite
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.interview_bank.catalog_extractor import (
    DEFAULT_CHUNKS_PATH,
    ExtractedTrack,
    extract_catalog_from_chunks,
)
from app.interview_bank.db import (
    DEFAULT_DB_PATH,
    backup_db,
    insert_question,
    sync_catalog_to_db,
)


def _has_any_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    for kw in keywords:
        if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", text):
            return True
    return False


def _classify_domain(track: ExtractedTrack) -> str:
    """Classify a track into a broad technical/creative domain using word-boundary matching."""
    blob = f"{track.name} {' '.join(track.categories)}".lower()

    if _has_any_keyword(blob, (
        "motion graphics", "graphic design", "ui/ux", "ui", "ux", "multimedia",
        "animation", "photoshop", "illustrator", "after effects", "branding",
        "video editing", "3d", "2d", "figma", "interior design", "visual design",
    )):
        return "creative_design"
    if _has_any_keyword(blob, (
        "odoo", "erp", "sap", "digital marketing", "marketing", "e-commerce",
        "ecommerce", "seo", "copywriting", "social media",
        "project management", "pmp", "accounting", "business analyst",
    )):
        return "erp_business"
    if _has_any_keyword(blob, (
        "cybersecurity", "cyber security", "soc", "secops", "penetration testing",
        "pentest", "fortinet", "firewall", "threat", "grc", "forensic",
        "information security", "network security", "ethical hacking", "security",
    )):
        return "cybersecurity"
    if _has_any_keyword(blob, (
        "embedded", "fpga", "vlsi", "ic design", "microcontroller", "autosar",
        "automotive", "pcb", "rtl", "verilog", "vhdl", "firmware", "robotics",
        "iot", "internet of things", "analog", "digital ic", "electronics",
    )):
        return "embedded_hw"
    if _has_any_keyword(blob, (
        "agentic ai", "artificial intelligence", "machine learning", "deep learning",
        "computer vision", "natural language", "nlp", "llm", "generative ai",
        "aiops", "mlops", "data science", "ai-powered", "ai",
    )):
        return "ai_ml"
    if _has_any_keyword(blob, (
        "data analysis", "data analytics", "power bi", "business intelligence",
        "big data", "data engineer", "data engineering", "database", "sql", "oracle",
    )):
        return "data_analytics"
    if _has_any_keyword(blob, (
        "devops", "cloud", "aws", "azure", "red hat", "linux", "kubernetes",
        "docker", "virtualization", "vmware", "openstack", "system admin",
    )):
        return "cloud_devops"
    if _has_any_keyword(blob, (
        "network", "networks", "networking", "ccna", "ccnp", "hcia", "hcip",
        "routing", "switching", "voip", "4g", "5g", "lte", "wireless", "telecom",
        "telecommunications", "optical", "fiber", "datacom", "cctv", "satellite",
        "rf", "antenna", "wlan", "sdn", "mpls",
    )):
        return "networking_telecom"
    return "software_dev"


def _select_topics(track: ExtractedTrack) -> tuple[str | None, str | None, str | None]:
    """Return up to 3 distinct real curriculum topics extracted from chunks (or None if unavailable)."""
    clean = [
        h.strip()
        for h in track.topic_hints
        if h.strip() and h.strip().lower() != track.name.strip().lower()
    ]
    t1 = clean[0] if len(clean) >= 1 else None
    t2 = clean[1] if len(clean) >= 2 else None
    t3 = clean[2] if len(clean) >= 3 else None
    return t1, t2, t3


def build_sample_questions_for_track(track: ExtractedTrack, index: int) -> list[dict[str, str]]:
    """Build exactly 4 domain-aware, topic-relevant sample practice questions per eligible track.

    Difficulty distribution (every track):
    - 2 Beginner
    - 1 Intermediate
    - 1 Advanced
    """
    name = track.name.strip()
    domain = _classify_domain(track)
    t1, t2, t3 = _select_topics(track)

    # Human-readable topic focus labels grounded in actual chunk topics when available
    focus1 = t1 or name
    focus2 = t2 or t1 or name
    focus3 = t3 or t2 or t1 or name

    # Domain-tailored technical questions & short meaningful answers
    if domain == "ai_ml":
        q1_q = (
            f"In {name}, what are the core concepts behind {focus1}, and how do you prepare data "
            f"and evaluate model quality?"
            if t1
            else f"What are the foundational concepts of {name}, and how do you evaluate whether a model generalizes well?"
        )
        q1_a = (
            f"Explain the role of {focus1} in {name}, how training/validation/test splits prevent data leakage, "
            f"and key evaluation metrics such as accuracy, precision, recall, F1-score, or task-specific loss."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"How would you set up a small baseline experiment in {name} covering {focus1} and verify it works?"
            if q2_cat == "Practical"
            else f"Describe a project or coursework experience that motivated you to join the {name} track."
        )
        q2_a = (
            f"Start with a clean dataset, build a simple baseline for {focus1}, track validation metrics, "
            f"and inspect sample predictions and error cases before tuning hyperparameters."
            if q2_cat == "Practical"
            else f"Highlight a concrete project involving data, Python, or ML concepts related to {name}, "
            f"what challenge you solved, and what you want to build next."
        )
        q3_q = (
            f"How do {focus1} and {focus2} work together in {name}, and what trade-offs exist between "
            f"model accuracy, latency, and complexity?"
            if t2
            else f"In {name}, how do you diagnose and fix overfitting versus underfitting in a model?"
        )
        q3_a = (
            f"Compare how {focus1} feeds into {focus2}, and discuss trade-offs such as regularization, "
            f"model size, inference speed, and generalization on unseen data."
            if t2
            else f"Compare training vs. validation error: address underfitting with richer features or capacity, "
            f"and overfitting with regularization, dropout, more data, or early stopping."
        )
        q4_q = (
            f"A deployed {name} model related to {focus3} performs well in offline tests but degrades "
            f"on real user inputs. How would you investigate and fix the issue?"
        )
        q4_a = (
            f"Check for data/concept drift, preprocessing mismatches, and edge-case inputs affecting {focus3}; "
            f"analyze error slices, add representative evaluation cases, and retrain or adjust thresholds."
        )

    elif domain == "cybersecurity":
        q1_q = (
            f"In {name}, what is the role of {focus1}, and how does it support the CIA triad "
            f"(Confidentiality, Integrity, Availability)?"
            if t1
            else f"What are the core principles of {name}, and how does the CIA triad guide security controls?"
        )
        q1_a = (
            f"Explain how {focus1} protects data confidentiality, integrity, and availability using "
            f"least privilege, authentication, encryption, and layered defense-in-depth."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"What basic hands-on steps would you take to audit and harden a system for {focus1} in {name}?"
            if q2_cat == "Practical"
            else f"What sparked your interest in {name}, and how do you stay updated on new vulnerabilities and threats?"
        )
        q2_a = (
            f"Inventory assets and open services, verify patch levels and access controls related to {focus1}, "
            f"disable unnecessary ports, and review authentication and system logs."
            if q2_cat == "Practical"
            else f"Mention labs, CTFs, or security coursework you completed, how you follow advisories (e.g., OWASP/CVE), "
            f"and your ethical approach to security testing."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} complement each other in detecting or mitigating attacks?"
            if t2
            else f"In {name}, how do you differentiate between vulnerability scanning, penetration testing, and threat monitoring?"
        )
        q3_a = (
            f"Explain how {focus1} reduces attack surface while {focus2} improves visibility and response, "
            f"balancing security strictness against false positives and operational usability."
            if t2
            else f"Scanning identifies known weaknesses automatically, pentesting validates exploitability manually, "
            f"and monitoring detects active anomalies and indicators of compromise in real time."
        )
        q4_q = (
            f"You detect suspicious lateral movement or anomalous activity involving {focus3} in a {name} environment. "
            f"How do you triage, contain, and remediate the incident?"
            if t3
            else f"You detect suspicious lateral movement or anomalous activity in a {name} environment. "
            f"How do you triage, contain, and remediate the incident?"
        )
        q4_a = (
            f"Validate the alert using correlated logs, isolate affected hosts or credentials without destroying evidence, "
            f"identify root cause and persistence mechanisms around {focus3}, patch the gap, and document lessons learned."
        )

    elif domain == "networking_telecom":
        q1_q = (
            f"In {name}, what are the fundamentals of {focus1}, and which network or protocol layers does it involve?"
            if t1
            else f"What are the core concepts of {name}, and how do the OSI and TCP/IP models help organize communication protocols?"
        )
        q1_a = (
            f"Define {focus1} in the context of {name}, identify the relevant OSI/TCP-IP or telecom layers, "
            f"and explain how addressing, signaling, or packet forwarding enables reliable connectivity."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"How would you configure and verify a basic lab topology for {focus1} in {name}?"
            if q2_cat == "Practical"
            else f"What hands-on lab or academic experience prepared you for the {name} track?"
        )
        q2_a = (
            f"Assign addressing/parameters cleanly, configure {focus1} step by step, and verify reachability "
            f"and link state using diagnostic commands (e.g., ping, traceroute, interface status, or packet captures)."
            if q2_cat == "Practical"
            else f"Share a networking or telecom lab/project you worked on, the troubleshooting steps you used, "
            f"and why you want to specialize in {name}."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} interact, and what design trade-offs affect "
            f"throughput, latency, or reliability?"
            if t2
            else f"In {name}, what are the key trade-offs between bandwidth, latency, interference, and redundancy?"
        )
        q3_a = (
            f"Explain the operational link between {focus1} and {focus2}, including segmentation, routing/signaling "
            f"overhead, failover behavior, and QoS considerations."
            if t2
            else f"Higher redundancy and QoS policies improve resilience and voice/data quality but add configuration "
            f"and signaling overhead; capacity planning balances throughput with acceptable latency."
        )
        q4_q = (
            f"Users report intermittent packet loss, dropped sessions, or degraded signal quality related to {focus3} "
            f"in a {name} deployment. How do you isolate the fault systematically?"
        )
        q4_a = (
            f"Work layer-by-layer (physical/RF link health, interface counters, routing/VLAN or signaling configs "
            f"around {focus3}), capture traces to pinpoint where drops occur, apply a targeted fix, and verify stability."
        )

    elif domain == "data_analytics":
        q1_q = (
            f"In {name}, what is the purpose of {focus1}, and why is data cleaning critical before analysis?"
            if t1
            else f"What are the core steps of a {name} workflow from raw data to actionable insights?"
        )
        q1_a = (
            f"Explain {focus1} and how handling missing values, duplicates, data types, and outliers ensures "
            f"accurate aggregations, KPIs, and business decisions."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"How would you explore a new dataset and produce a first summary report for {focus1} in {name}?"
            if q2_cat == "Practical"
            else f"Tell me about a time you used data to answer a question or solve a problem relevant to {name}."
        )
        q2_a = (
            f"Inspect schema, row counts, nulls, and distributions; write clean SQL/Python transformations for {focus1}; "
            f"validate totals against source records; and present clear charts for key KPIs."
            if q2_cat == "Practical"
            else f"Describe the business question, the dataset and tools you used (e.g., SQL, Excel, Python, BI), "
            f"and the specific insight or decision that resulted."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} work together, and how do you choose the right "
            f"data model, join strategy, or visualization?"
            if t2
            else f"In {name}, how do you design clean relational/star schemas and avoid misleading aggregations?"
        )
        q3_a = (
            f"Show how {focus1} prepares reliable metrics for {focus2}, avoiding fan-out join bugs, "
            f"selecting appropriate chart types, and optimizing query performance."
            if t2
            else f"Use well-defined primary/foreign keys, verify join cardinality to prevent double counting, "
            f"and match visualizations to the comparison or trend being communicated."
        )
        q4_q = (
            f"Two stakeholders see conflicting KPI numbers on a dashboard tied to {focus3} in {name}. "
            f"How do you trace the discrepancy and ensure a single source of truth?"
        )
        q4_a = (
            f"Audit filter scopes, join granularity, timezone/date cutoffs, and null-handling logic across the pipeline "
            f"feeding {focus3}; reconcile against raw source tables and standardize metric definitions."
        )

    elif domain == "cloud_devops":
        q1_q = (
            f"In {name}, what problem does {focus1} solve, and how does it support reliable software delivery or operations?"
            if t1
            else f"What are the core principles of {name}, and why are automation and reproducibility essential?"
        )
        q1_a = (
            f"Explain {focus1} in {name}, focusing on repeatable environments, versioned configuration, "
            f"least-privilege access, and reducing manual operational errors."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"Walk through the basic steps to set up and test a small {focus1} environment in {name}."
            if q2_cat == "Practical"
            else f"What motivates your interest in {name}, and what Linux, cloud, or automation tools have you practiced?"
        )
        q2_a = (
            f"Provision the environment cleanly, configure permissions and networking for {focus1}, "
            f"automate health checks, and verify service startup and logs."
            if q2_cat == "Practical"
            else f"Share concrete hands-on experience with Linux, scripting, Git, containers, or cloud consoles, "
            f"and how you approach debugging environment issues."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} integrate, and what trade-offs exist between "
            f"cost, scalability, security, and operational simplicity?"
            if t2
            else f"In {name}, how do containers, CI/CD pipelines, and Infrastructure as Code improve deployment reliability?"
        )
        q3_a = (
            f"Explain how {focus1} and {focus2} fit in an automated lifecycle, balancing managed vs. self-hosted "
            f"services, IAM security boundaries, and auto-scaling cost controls."
            if t2
            else f"Containers standardize runtime environments, IaC makes infrastructure reproducible and reviewable, "
            f"and CI/CD automates build, test, and controlled rollout stages."
        )
        q4_q = (
            f"A recent deployment involving {focus3} in {name} causes rising error rates or service downtime. "
            f"How do you recover quickly and prevent recurrence?"
        )
        q4_a = (
            f"Trigger a fast rollback or traffic shift to the last healthy release, inspect deployment diffs and logs "
            f"for {focus3}, fix the root cause in staging, and add automated smoke tests and canary checks."
        )

    elif domain == "embedded_hw":
        q1_q = (
            f"In {name}, what are the core concepts of {focus1}, and what hardware constraints "
            f"(memory, timing, power) must engineers keep in mind?"
            if t1
            else f"What are the core principles of {name}, and how do hardware constraints shape embedded design?"
        )
        q1_a = (
            f"Explain {focus1} and how limited RAM/flash, deterministic timing, interrupts, and power budgets "
            f"govern architecture and implementation choices in {name}."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"How would you build and test a simple prototype or simulation for {focus1} in {name}?"
            if q2_cat == "Practical"
            else f"Tell me about an electronics, microcontroller, or hardware project that prepared you for {name}."
        )
        q2_a = (
            f"Review datasheets/specifications, initialize required interfaces or modules for {focus1}, "
            f"verify behavior using unit simulation or hardware debugging tools, and check edge-case inputs."
            if q2_cat == "Practical"
            else f"Describe the hardware/firmware goal, the peripherals or tools you used, a debugging challenge "
            f"you resolved, and what you learned."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} interact, and what trade-offs exist between "
            f"speed, area/memory footprint, and power consumption?"
            if t2
            else f"In {name}, when would you choose interrupts or DMA over polling, and what synchronization risks arise?"
        )
        q3_a = (
            f"Explain the interface between {focus1} and {focus2}, discussing deterministic latency, "
            f"resource utilization, and synchronization or timing closure trade-offs."
            if t2
            else f"Interrupts and DMA reduce CPU busy-waiting and improve responsiveness, but require careful "
            f"handling of shared state, volatile variables, and race conditions."
        )
        q4_q = (
            f"An embedded or hardware module involving {focus3} in {name} works in basic tests but fails "
            f"intermittently under real-time timing or load. How do you debug it?"
        )
        q4_a = (
            f"Inspect timing margins, stack usage, interrupt priorities, and bus/signal integrity around {focus3} "
            f"using a debugger, logic analyzer, or waveform simulation; isolate race conditions and verify under stress."
        )

    elif domain == "creative_design":
        q1_q = (
            f"In {name}, what are the core principles of {focus1}, and how do visual hierarchy, "
            f"consistency, and audience needs guide your design decisions?"
            if t1
            else f"What are the core principles of {name}, and how do you balance aesthetics with usability and clarity?"
        )
        q1_a = (
            f"Explain {focus1} in {name}, highlighting clarity, visual hierarchy, typography/color consistency, "
            f"and aligning every design element with the target user or message."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"Walk through your step-by-step creative workflow for producing a small deliverable in {name} "
            f"focusing on {focus1}."
            if q2_cat == "Practical"
            else f"Tell me about a design or creative project you are proud of and how you handled client or peer feedback."
        )
        q2_a = (
            f"Clarify the brief and audience, gather references and sketch rough concepts/wireframes for {focus1}, "
            f"build a clean draft in the core toolset, review spacing/accessibility/timing, and export organized assets."
            if q2_cat == "Practical"
            else f"Share the project brief, your creative decisions, how you incorporated constructive critique "
            f"objectively, and how the final deliverable improved."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} work together to create a cohesive deliverable, "
            f"and what common design mistakes should you avoid?"
            if t2
            else f"In {name}, how do you prepare reusable components, clean file organization, and handoff-ready assets?"
        )
        q3_a = (
            f"Explain how {focus1} establishes structure for {focus2}, while avoiding cluttered layouts, "
            f"inconsistent spacing/styles, poor contrast, or unorganized layers and exports."
            if t2
            else f"Use consistent naming, grids, styles/components, and proper resolution/color/export specs "
            f"so teammates or developers can iterate without friction."
        )
        q4_q = (
            f"A client or usability test reports that your {name} deliverable (around {focus3}) feels "
            f"confusing or fails to communicate the main goal. How do you diagnose and redesign it?"
        )
        q4_a = (
            f"Review specific user/client feedback against the brief, identify friction points in hierarchy, "
            f"flow, or pacing around {focus3}, iterate with rapid low-fidelity options, and validate the revision."
        )

    elif domain == "erp_business":
        q1_q = (
            f"In {name}, what is the business purpose of {focus1}, and how does it support "
            f"measurable organizational outcomes?"
            if t1
            else f"What are the core concepts of {name}, and how do structured workflows improve business efficiency?"
        )
        q1_a = (
            f"Explain {focus1} in {name}, connecting day-to-day operational workflows or campaigns to clear "
            f"KPIs such as accuracy, cycle time, conversion rate, or cost control."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"How would you gather requirements and configure or launch a simple {focus1} workflow in {name}?"
            if q2_cat == "Practical"
            else f"Describe a business, marketing, or organizational problem you helped solve and what drew you to {name}."
        )
        q2_a = (
            f"Map current stakeholder needs, define clear inputs/outputs and roles for {focus1}, set up a "
            f"small pilot configuration, validate outputs against business rules, and document standard steps."
            if q2_cat == "Practical"
            else f"Explain the business context, the structured steps you took to align stakeholders or improve "
            f"results, and the measurable outcome achieved."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} connect across teams or modules, and what trade-offs "
            f"exist between standard configuration and customization?"
            if t2
            else f"In {name}, how do you decide between using out-of-the-box workflows versus custom processes?"
        )
        q3_a = (
            f"Explain data and handoff continuity between {focus1} and {focus2}, preferring standard features "
            f"where possible to reduce maintenance cost while customizing only for high-value business gaps."
            if t2
            else f"Standard workflows are faster to deploy and easier to upgrade; customizations should be "
            f"justified by clear ROI and documented business requirements."
        )
        q4_q = (
            f"A key business workflow or campaign tied to {focus3} in {name} is missing its target KPIs "
            f"or causing user adoption issues. How do you diagnose the bottleneck and improve results?"
        )
        q4_a = (
            f"Audit funnel/workflow metrics and interview end users around {focus3} to pinpoint drop-offs "
            f"or manual workarounds; test a focused process or messaging adjustment and track KPI recovery."
        )

    else:  # software_dev
        q1_q = (
            f"In {name}, what are the core concepts of {focus1}, and how does it fit into building "
            f"clean, maintainable applications?"
            if t1
            else f"What are the foundational concepts of {name}, and what makes application code maintainable?"
        )
        q1_a = (
            f"Explain {focus1} in {name}, emphasizing separation of concerns, clear data structures/interfaces, "
            f"readable code, and proper error handling."
        )
        q2_cat = "Practical" if index % 2 == 0 else "HR & Behavioral"
        q2_q = (
            f"Walk through how you would build and test a small feature in {name} using {focus1}."
            if q2_cat == "Practical"
            else f"Tell me about a software project you built that relates to {name} and one technical hurdle you overcame."
        )
        q2_a = (
            f"Break down requirements, design the data flow and API/component contract for {focus1}, "
            f"implement incrementally, write unit/integration tests for edge cases, and review code quality."
            if q2_cat == "Practical"
            else f"Describe the project architecture, your specific contribution, how you debugged a tricky bug, "
            f"and what you would improve in a future version."
        )
        q3_q = (
            f"In {name}, how do {focus1} and {focus2} interact, and what architectural trade-offs "
            f"do you consider for scalability, security, and maintainability?"
            if t2
            else f"In {name}, how do you structure APIs, state/data persistence, and validation to prevent common bugs?"
        )
        q3_a = (
            f"Explain how {focus1} and {focus2} communicate cleanly (e.g., contracts, validation, state or persistence), "
            f"balancing simplicity and development speed against performance and security."
            if t2
            else f"Use strict input validation, clear layering between UI/business logic/data access, "
            f"parameterized queries, and consistent error responses."
        )
        q4_q = (
            f"A feature in {name} involving {focus3} works locally but becomes slow or fails under "
            f"concurrent user requests. How would you diagnose and resolve the root cause?"
        )
        q4_a = (
            f"Reproduce the issue with realistic concurrency, profile queries/code paths around {focus3} to spot "
            f"N+1 queries, blocking calls, or race conditions, apply a targeted fix, and add regression tests."
        )

    return [
        {
            "question": q1_q,
            "expected_answer": q1_a,
            "category": "Fundamentals",
            "difficulty": "Beginner",
            "topic": (t1 or f"{name} Fundamentals")[:120],
        },
        {
            "question": q2_q,
            "expected_answer": q2_a,
            "category": q2_cat,
            "difficulty": "Beginner",
            "topic": (f"{name} Practical Workflow" if q2_cat == "Practical" else f"{name} Background & Motivation")[:120],
        },
        {
            "question": q3_q,
            "expected_answer": q3_a,
            "category": "Technical",
            "difficulty": "Intermediate",
            "topic": (t2 or t1 or f"{name} Architecture & Design")[:120],
        },
        {
            "question": q4_q,
            "expected_answer": q4_a,
            "category": "Problem Solving",
            "difficulty": "Advanced",
            "topic": (f"{t3 or name} Problem Solving")[:120],
        },
    ]


def seed_database(
    db_path: Path | str | None = None,
    chunks_path: Path | str | None = None,
    *,
    refresh_samples: bool = False,
    backup_path: Path | str | None = None,
) -> dict[str, Any]:
    """Sync the chunk-derived catalog and idempotently seed 4 approved sample questions per eligible track.

    When ``refresh_samples=True``:
    - Backs up the existing SQLite database first (if it exists).
    - Removes ONLY unmodified temporary sample rows
      (``source_type = 'ai_generated_sample' AND updated_at = created_at``),
      preserving all manually inserted and manually edited questions untouched.
    - Inserts the refreshed topic-relevant sample questions.
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    cpath = Path(chunks_path) if chunks_path is not None else DEFAULT_CHUNKS_PATH

    backup_created: str | None = None
    if refresh_samples and path.is_file():
        bkp = backup_db(path, backup_path=backup_path)
        backup_created = str(bkp)

    init_count, track_count = sync_catalog_to_db(path, chunks_path=cpath)
    _initiatives, all_tracks = extract_catalog_from_chunks(cpath)

    samples_removed = 0
    if refresh_samples:
        with sqlite3.connect(str(path), timeout=15.0) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            cur = conn.execute(
                """
                DELETE FROM questions
                WHERE source_type = 'ai_generated_sample'
                  AND updated_at = created_at
                """
            )
            samples_removed = cur.rowcount
            conn.commit()

    counts_by_type = dict(Counter(t.entry_type for t in all_tracks))
    eligible_tracks = [t for t in all_tracks if t.interview_eligible]
    excluded_tracks = [t for t in all_tracks if not t.interview_eligible]

    inserted = 0
    skipped = 0
    errors = 0

    for idx, tr in enumerate(eligible_tracks):
        samples = build_sample_questions_for_track(tr, idx)
        for item in samples:
            try:
                was_inserted = insert_question(
                    initiative_id=tr.initiative_id,
                    track_id=tr.id,
                    question=item["question"],
                    expected_answer=item["expected_answer"],
                    category=item["category"],
                    difficulty=item["difficulty"],
                    topic=item["topic"],
                    language="en",
                    status="approved",
                    source_type="ai_generated_sample",
                    db_path=path,
                )
                if was_inserted:
                    inserted += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors += 1
                print(f"[ERROR] track={tr.id}: {exc}", file=sys.stderr)

    return {
        "backup_path": backup_created,
        "initiatives_synced": init_count,
        "total_catalog_entries": track_count,
        "tracks_by_type": counts_by_type,
        "eligible_tracks_seeded": len(eligible_tracks),
        "excluded_entries": len(excluded_tracks),
        "samples_removed": samples_removed,
        "questions_inserted": inserted,
        "duplicates_skipped": skipped,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently seed or safely refresh NTI SQLite Interview Question Bank from RAG chunks."
    )
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to SQLite database file.")
    parser.add_argument("--chunks", type=str, default=str(DEFAULT_CHUNKS_PATH), help="Path to chunks.jsonl.")
    parser.add_argument(
        "--refresh-samples",
        action="store_true",
        help="Back up DB and safely replace ONLY unmodified ai_generated_sample rows (preserves manual edits).",
    )
    args = parser.parse_args()

    summary = seed_database(args.db, chunks_path=args.chunks, refresh_samples=args.refresh_samples)
    print(f"Database:               {args.db}")
    if summary["backup_path"]:
        print(f"Backup created:         {summary['backup_path']}")
    print(f"Initiatives synced:     {summary['initiatives_synced']}")
    print(f"Total catalog entries:  {summary['total_catalog_entries']}")
    print(f"Tracks by entry_type:   {summary['tracks_by_type']}")
    print(f"Eligible tracks seeded: {summary['eligible_tracks_seeded']}")
    print(f"Excluded entries (0 Q): {summary['excluded_entries']}")
    if args.refresh_samples:
        print(f"Old samples replaced:   {summary['samples_removed']}")
    print(f"Questions inserted:     {summary['questions_inserted']}")
    print(f"Duplicates skipped:     {summary['duplicates_skipped']}")
    print(f"Errors:                 {summary['errors']}")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
