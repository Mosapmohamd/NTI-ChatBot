"""Freeze source-level NTI evidence labels before evaluating candidate chunks."""

import hashlib
from pathlib import Path

from backend.app.ingestion.chunking import DEFAULT_INPUT, read_records, write_jsonl


FAQ_QUERIES = {
    "dey-hireready": ("HireReady", """
مين ينفع يقدم في منحة {name}؟
منحة {name} لازم أروح المعهد عشان أحضر؟
هل في تدريب عملي في {name} ولا كله شرح؟
أنا موظف، ينفع أقدم في {name}؟
منحة {name} مدتها قد إيه؟
كنت أخدت منحة تلات أو ست شهور، ينفع أقدم في {name}؟
لازم يبقى عندي جهاز كمبيوتر عشان أنضم لـ {name}؟
How will I hear about my {name} interview?
هعرف نتيجة إنترفيو {name} إمتى؟
كتبت بيانات غلط في استمارة {name}، أعدلها إزاي؟
أغير ترتيب رغباتي في {name} إزاي؟
إمتى أبقى اتقبلت رسمي في {name}؟
لو عايز أنسحب من {name} أعمل إيه؟
ينفع غير المصري يقدم في {name}؟
تفاصيل مدة وحضور منحة {name} إيه، أونلاين ولا حضوري؟
إمتى مطلوب مني أسلم شهادة التخرج في {name}؟
هل في مكافأة شهرية في {name}؟
هل لازم يكون عندي GPA معين عشان {name}؟
"""),
    "dey-career-launch": ("Career Launch", """
إيه شروط التقديم على {name}؟
هو التدريب في {name} لازم في مقر NTI؟
هل {name} فيه تطبيق عملي ولا محاضرات بس؟
هل مسموح للموظفين يقدموا في {name}؟
{name} بتاخد وقت قد إيه؟
أنا استفدت قبل كده من HireReady، أقدر أقدم في {name}؟
هل لازم أجيب لابتوب عشان {name}؟
How will NTI contact me for my {name} interview?
امتى أعرف نتيجة مقابلة {name}؟
ممكن أصلح بيانات كتبتها غلط في تقديم {name}؟
لو عايز أبدل أولوياتي في {name}، أعمل إيه؟
إزاي أعرف إن قبولي في منحة {name} نهائي؟
لو عايز أسيب منحة {name} أقدم انسحاب إزاي؟
هل منحة {name} متاحة لغير المصريين؟
عايز تفاصيل حضور ومدة {name} وهل التدريب remote؟
هل في موعد لتسليم الشهادة في {name}؟
Does {name} provide a training allowance?
في حد أدنى للتقدير في {name}؟
"""),
    "dey-upskilling-evening": ("Evening Upskilling", """
مين من حقه يقدم في {name}؟
في {name} لازم أحضر في المعهد؟
إزاي أكلم المدرّب في محاضرات {name} الأونلاين؟
{name} فيها شغل عملي ولا نظري بس؟
أنا شغال الصبح، ينفع أسجل في {name}؟
الوحدة التدريبية في {name} مدتها كام ساعة؟
ينفع أسجل في أكتر من وحدة في {name}؟
Do I have to take {name} units in order?
هل لازم الوحدات في {name} تبقى من نفس المسار؟
لو سجلت وحدة تانية في نفس المسار في {name} هعيد امتحان القبول؟
هل {name} بتديني certificate لكل وحدة ولا للمسار كله؟
ينفع آخد وحدة واحدة بس في {name}؟
محتاج كمبيوتر خاص بيا عشان {name}؟
إمتى بيعلنوا عن فتح التسجيل في {name}؟
إمتى هيتواصلوا معايا للمقابلة بتاعة {name}؟
How are {name} interview results communicated?
نسيت باسورد حساب {name} أعمل إيه؟
إزاي أعدل بيانات غلط في تسجيل {name}؟
إمتى بيعتبروني مقبول في منحة {name}؟
شهادة {name} بتنزل إمتى؟
إزاي أعتذر عن منحة {name}؟
المواعيد مش مناسبة، أأجل تدريب {name} إزاي؟
فين ألاقي محتوى الوحدات بتاعة {name}؟
هل {name} تقبل جنسيات غير مصرية؟
الموقع بيقول إني سجلت قبل كده في {name}، أتصرف إزاي؟
"""),
    "dey-creativa": ("Creativa", """
إيه شروط التقديم في {name}؟
الدراسة في {name} في المقر ولا أونلاين؟
هل كورسات {name} بتشمل تدريب عملي؟
ممكن أنسحب من وحدة في {name}؟
هاخد شهادة على الوحدة من {name}؟
بعد {name} ينفع آخد منحة تانية من المعهد؟
آخر ميعاد للتقديم في {name} إمتى؟
How will I be notified about a {name} interview?
بيبلغوني بنتيجة إنترفيو {name} إزاي؟
هعرف إمتى إن كورس {name} هيبدأ؟
إمتى أبقى مقبول في {name} رسمي؟
لو اتقبلت في {name} وعايز أعتذر أعمل إيه؟
ينفع أأجل {name} لو مواعيد التدريب مش مناسبة؟
هل غير المصريين يقدروا ينضموا لـ {name}؟
"""),
    "nti-huawei-eta": ("Huawei ETA", """
مين مؤهل يقدم في منحة {name}؟
هل الدراسة في {name} محتاجة حضور في المعهد؟
هل تدريب {name} عملي ولا نظري بس؟
مدة وحدة التدريب في {name} إيه؟
هل لو بشتغل أقدر أنضم لمنحة {name}؟
ممكن أسجل أكتر من وحدة في {name}؟
هل الوحدات بتاعة {name} ليها ترتيب لازم أمشي عليه؟
If I take another {name} unit in the same track, must I retake the admission test?
هاخد شهادة لكل وحدة ولا شهادة واحدة للمسار في {name}؟
أجيب محتوى التدريب بتاع الوحدة في {name} منين؟
هل ينفع غير مصري يقدم لـ {name}؟
هعرف معاد مقابلة {name} إزاي؟
When will {name} inform me about my interview result?
إزاي أصلح معلومات غلط كتبتها وأنا بسجل في {name}؟
إيه اللي يأكد إني اتقبلت في {name}؟
إمتى بيطلعوا شهادات {name}؟
ممكن أعتذر عن {name} إزاي؟
أطلب تأجيل تدريب {name} إزاي لو الميعاد مش مناسب؟
"""),
}


def span(record, quote, after=0):
    start = record["text"].index(quote, after)
    return {"record_id": record["id"], "span": [start, start + len(quote)], "quote": quote}


def field(record, *path):
    value = record
    for part in path:
        value = value[part]
    return {"record_id": record["id"], "path": list(path), "value": value}


def line(record, fragment):
    return span(record, next(line for line in record["text"].splitlines() if fragment.casefold() in line.casefold()))


def freeze(records, snapshot):
    index = {r["id"]: r for r in records}
    faq = {(r["initiative_id"], r["metadata"]["faq_index"]): r for r in records if r["record_type"] == "faq_pair"}
    tracks = {r["website_target_id"]: r for r in records if r["record_type"] == "track"}
    queries = []

    def add(query, language, category, group, units, *, answerability="answerable", difficulty="direct"):
        if units:
            for unit in units:
                record = index[unit["record_id"]]
                unit.update(source_page_url=record["source_page_url"], section_hash=record["section_hash"])
        record_ids = sorted({u["record_id"] for u in units})
        # Keep equivalent intents together, including FAQ variants across initiatives.
        split = "held_out" if hashlib.sha256(group.encode()).digest()[0] % 5 < 2 else "development"
        queries.append({
            "query_id": f"q{len(queries)+1:03}", "query": query, "language": language,
            "category": category, "difficulty": difficulty, "intent_group": group,
            "split": split, "answerability": answerability,
            "temporal_sensitivity": answerability in {"snapshot-only", "requires live verification"},
            "expected_answer_conditions": [u.get("quote", u.get("value")) for u in units],
            "source_record_ids": record_ids,
            "initiatives": sorted({index[r]["initiative_id"] for r in record_ids}),
            "expected_recommendation_urls": sorted({index[r]["recommendation_url"] for r in record_ids}),
            "expected_apply_urls": sorted({index[r]["apply_url"] for r in record_ids if index[r].get("apply_url")}),
            "evidence_sets": [units] if units else [], "source_sha256": snapshot,
            "offset_convention": "zero-based Unicode code points, half-open",
            "annotation_status": "source_verified" if units else "diagnostic",
        })

    # Normalize related intents across FAQ scopes so equivalent variants stay in one split.
    groups = {
        "dey-hireready": "eligibility attendance practical employed duration repeat computer interview result correction preferences accepted withdraw nationality details certificate-deadline allowance gpa",
        "dey-career-launch": "eligibility attendance practical employed duration repeat computer interview result correction preferences accepted withdraw nationality details certificate-deadline allowance gpa",
        "dey-upskilling-evening": "eligibility attendance instructor practical employed duration multiple order axis retest certificate single computer opening interview result recovery correction accepted certificate-issued withdraw defer curriculum nationality duplicate-account",
        "dey-creativa": "eligibility attendance practical withdraw certificate repeat deadline interview result start accepted withdraw defer nationality",
        "nti-huawei-eta": "eligibility attendance practical duration employed multiple order retest certificate curriculum nationality interview result correction accepted certificate-issued withdraw defer",
    }
    for initiative, (name, prompts) in FAQ_QUERIES.items():
        for position, (prompt, group) in enumerate(zip(prompts.strip().splitlines(), groups[initiative].split(), strict=True), 1):
            record = faq[initiative, position]
            question = prompt.format(name=name)
            language = "en" if question.isascii() else "mixed" if any(word in question for word in ("GPA", "remote", "certificate", "NTI")) else "ar-EG"
            add(question, language, "faq", "faq-" + group, [
                span(record, record["metadata"]["answer"], record["text"].index("\nA: ")),
            ], answerability="snapshot-only" if group in {"opening", "deadline", "start", "certificate-deadline"} else "answerable")

    def find(initiative, kind, predicate=lambda r: True):
        return next(r for r in records if r["initiative_id"] == initiative and r["record_type"] == kind and predicate(r))

    agent = tracks["5517"]
    shared = find("dey-hireready", "shared_module")
    progig = find("nti-progig", "initiative_section", lambda r: r["metadata"].get("source_format") == "pdf")
    wazeefa = find("wazeefa-tech", "initiative_section", lambda r: r["metadata"].get("source_format") == "pdf")
    overview = find("nti-about", "initiative")
    contact = find("nti-contact", "initiative")
    cat = find("dey-hireready", "category", lambda r: r.get("category") == "Software Engineering")
    mobile = find("nti-ccie-mobile-lab", "initiative")
    diploma = find("nti-postgraduate-diploma", "initiative")
    for query, language, group, unit in [
        ("تراك Agentic AI كام ساعة تقني؟", "mixed", "agent-hours", field(agent,"metadata","technical_hours")),
        ("How many hours are in the Agentic AI Developer track overall?", "en", "agent-hours", field(agent,"metadata","total_hours")),
        ("فين تفاصيل تراك Agentic AI Developer؟", "mixed", "agent-url", field(agent,"recommendation_url")),
        ("هل تراك Agentic AI بيشرح RAG؟", "mixed", "agent-rag", line(agent,"Retrieval-Augmented")),
        ("هل هتعلم أعمل multi-agent systems في تراك Agentic AI؟", "mixed", "agent-multi", line(agent,"Multi-Agent")),
        ("ألاقي فين صفحة Software Engineering في HireReady؟", "mixed", "agent-url", field(cat,"recommendation_url")),
        ("هل تراك CCNA في Creativa فيه Professional Skills؟", "mixed", "ccna-creativa", field(tracks["8001"],"metadata","soft_skills_hours")),
        ("مدة CCNA v7 في برنامج التدريب المسائي كام يوم؟", "mixed", "ccna-evening", field(tracks["11"],"metadata","duration_days")),
        ("How many hours does the Odoo ERP Functional course take?", "en", "odoo", field(tracks["11001"],"metadata","total_hours")),
        ("تراك FortiGate Security كام ساعة في المجمل؟", "mixed", "fortigate", field(tracks["2401"],"metadata","total_hours")),
        ("كام ساعة business skills في تراك Laravel الجزء الأول؟", "mixed", "laravel", field(tracks["2731"],"metadata","business_skills_hours")),
        ("تدريب Network Infrastructure الصيفي مدته كام ساعة؟", "mixed", "summer-hours", line(tracks["9014"],"Module Duration")),
        ("ما الحد الأقصى للتمويل المذكور في وثيقة مبادرة الحاسب المحمول؟", "ar", "progig-terms", line(progig,"الحد الأقصى للتمويل")),
        ("إيه ضمان الوديعة البنكية في تمويل ProGIG؟", "mixed", "progig-guarantee", line(progig,"وديعة بالبنك |")),
        ("مدة التمويل في مستند ProGIG قد إيه؟", "mixed", "progig-terms", line(progig,"مدة التمويل سنتان")),
        ("كم سنة بعد التخرج تسمح بها وثيقة وظيفة تك؟", "ar", "wazeefa-eligibility", line(wazeefa,"خمس سنوات")),
        ("فين لينك موقع الدبلومة بتاعة المعهد؟", "ar-EG", "diploma-link", field(diploma,"recommendation_url")),
        ("What is the NTI Mobile Lab initiative?", "en", "mobile", line(mobile,"CCIE Mobile Lab in Egypt")),
        ("إيه هو المعهد القومي للاتصالات؟", "ar-EG", "about", line(overview,"was established in 1983")),
        ("فين ألاقي صفحة التواصل مع المعهد؟", "ar-EG", "contact", field(contact,"recommendation_url")),
        ("What's the official page for the HireReady software engineering track listings?", "en", "agent-url", field(cat,"category_url")),
        ("هل التقديم في Agentic AI مفتوح حسب آخر لقطة؟", "mixed", "registration", field(agent,"registration_status")),
    ]:
        add(query, language, "links" if "url" in group or group.endswith("link") else "technical_or_services", group, [unit],
            answerability="snapshot-only" if group == "registration" else "answerable")

    add("إيه الفرق بين ساعات Agentic AI التقنية وساعات التأهيل المهني؟", "mixed", "multi_record", "agent-hours",
        [line(agent,"294 Hours"), line(shared,"126 Hours")], difficulty="multi-hop")
    add("Compare the workplace eligibility rules for HireReady and Evening Upskilling.", "en", "multi_record", "faq-employed", [
        span(faq[initiative, position], faq[initiative, position]["metadata"]["answer"])
        for initiative, position in (("dey-hireready",4),("dey-upskilling-evening",5))
    ], difficulty="multi-hop")
    add("عايز أعرف مدة CCNA في Creativa مقارنة بالنسخة المسائية.", "mixed", "multi_record", "ccna-comparison",
        [field(tracks["8001"],"metadata","total_hours"),field(tracks["11"],"metadata","duration_days")], difficulty="multi-hop")
    for prompt, language, label, group in [
        ("منحة HireReady هتفتح إمتى؟", "mixed", "requires live verification", "faq-opening"),
        ("هل التقديم في Agentic AI مفتوح دلوقتي؟", "mixed", "requires live verification", "registration"),
        ("إيه أسئلة امتحان القبول اللي جت السنة اللي فاتت؟", "ar-EG", "absent", "exam-past"),
        ("مرتب الخريج بعد المنحة هيكون كام؟", "ar-EG", "absent", "salary"),
        ("كورس CCNA مدته قد إيه؟", "mixed", "ambiguous", "ccna-comparison"),
        ("هل في خصم على الدبلومات الشهر ده؟", "ar-EG", "requires live verification", "diploma-discount"),
    ]:
        add(prompt, language, "diagnostic", group, [], answerability=label, difficulty="diagnostic")
    return queries


if __name__ == "__main__":
    snapshot = hashlib.sha256(DEFAULT_INPUT.read_bytes()).hexdigest()
    queries = freeze(read_records(DEFAULT_INPUT), snapshot)
    path = Path(__file__).with_name("chunking_eval_queries.jsonl")
    write_jsonl(path, queries)
    print(f"Froze {len(queries)} queries in {path}")
