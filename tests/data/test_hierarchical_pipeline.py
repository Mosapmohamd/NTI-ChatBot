import json
from urllib.parse import urlparse

import requests

from pipelines.data.converter import _write_jsonl, finalize_records
from pipelines.data.validation import validate_records
from pipelines.data.hierarchical_scraper import CrawlRunner


SITE = "https://www.nti.sci.eg"


class FakeSession:
    def __init__(self, pages, encoding="utf-8"):
        self.pages = pages
        self.headers = {}
        self.requests = []
        self.encoding = encoding

    def get(self, url, timeout):
        self.requests.append((url, timeout))
        if url not in self.pages:
            response = requests.Response()
            response.status_code = 404
            response.url = url
            response._content = b"not found"
            raise requests.HTTPError("404", response=response)
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.encoding = self.encoding
        response._content = self.pages[url].encode("utf-8")
        return response


def _fixture_pages():
    return {
        f"{SITE}/dey/HireReady.html": """
            <html lang="en"><body><div class="eme">
            <h1>Digital Egypt Youth (DEY) - HireReady</h1>
            <p>Initiative description.</p>
            <a href="cat4m.php">Tracks Details</a>
            </div></body></html>
        """,
        f"{SITE}/dey/cat4m.php": """
            <html><body><div class="emeTracks"><h1>Categories</h1>
            <div class="trackLinks">
            <a href="courses4m.php?catID=306">Software Engineering</a>
            <a href="courses4m.php?catID=307">Artificial Intelligence</a>
            </div></div></body></html>
        """,
        f"{SITE}/dey/courses4m.php?catID=306": """
            <html><body><div class="popover-menu">
            <a href="modReg4m.php">Apply</a></div>
            <div class="emeTracks"><h1>HireReady</h1>
            <h4>Category: Software Engineering</h4>
            <div class="courseLinks">
            <a href="javascript:;" data-target="5517">
              <div>Agentic AI Developer</div>
              <span class="closed">(Registration closed for this track)</span>
            </a></div></div>
            <script src="js/popupCourse4m.js"></script></body></html>
        """,
        f"{SITE}/dey/courses4m.php?catID=307": """
            <html><body><div class="popover-menu">
            <a href="modReg4m.php">Apply</a></div>
            <div class="emeTracks"><h1>HireReady</h1>
            <h4>Category: Artificial Intelligence</h4>
            <div class="courseLinks">
            <a href="javascript:;" data-target="5517">
              <div>Agentic AI Developer</div><span class="open">(Open)</span>
            </a></div></div>
            <script src="js/popupCourse4m.js"></script></body></html>
        """,
        f"{SITE}/dey/js/popupCourse4m.js": """
            $('#part1').load("pages/modules/"+link.getAttribute('data-target')+".html?id=1");
        """,
        f"{SITE}/dey/pages/modules/5517.html": """
            <h1>Agentic AI Developer <span>Code: I017</span></h1>
            <h2>Part 1: Technical Program - Duration: 294 Hours.</h2>
            <h3>Objectives:</h3><ul><li>Build practical AI agents.</li></ul>
            <a href="https://www.nti.sci.eg/dey/">NTI</a>
            <img src="images/tracks/I017.jpg" alt="Track image">
        """,
    }


def test_full_crawl_discovers_categories_and_preserves_track_provenance(tmp_path):
    session = FakeSession(_fixture_pages())
    config = {
        "name": "Digital Egypt Youth (DEY) - HireReady",
        "type": "static+cats",
        "main_url": f"{SITE}/dey/HireReady.html",
        "cat_index_url": f"{SITE}/dey/cat4m.php",
        "module_base": f"{SITE}/dey/pages/modules/",
        "shared_modules": [],
    }
    runner = CrawlRunner(
        tmp_path / "crawl",
        delay=0,
        session=session,
        initiatives={"hireready": config},
    )
    manifest = runner.run()

    track = next(record for record in runner.records if record["record_type"] == "track")
    assert manifest["unique_track_count"] == 1
    assert track["track_name"] == "Agentic AI Developer"
    assert track["track_code"] == "I017"
    assert track["website_target_id"] == "5517"
    assert track["source_page_url"] == f"{SITE}/dey/pages/modules/5517.html"
    assert track["recommendation_url"] == f"{SITE}/dey/courses4m.php?catID=306"
    assert track["apply_url"] == f"{SITE}/dey/modReg4m.php"
    assert len(track["category_memberships"]) == 2
    assert track["registration_status"] == "unknown"
    assert track["metadata"]["registration_status_conflict"] is True
    assert track["metadata"]["registration_observations"][1]["status"] == "open"
    assert any(link["type"] == "image" for link in track["links"])
    assert any(link["href_original"] == "javascript:;" for link in track["links"])
    assert all(
        urlparse(link["url"]).scheme
        for link in track["links"]
        if link["url"] is not None
    )

    saved_records = [
        json.loads(line)
        for line in (tmp_path / "crawl" / "crawl_records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    finalized = finalize_records(saved_records)
    assert len(finalized) == len(saved_records)
    report = validate_records(finalized, manifest)
    assert report["example_track_checks_passed"] == 1
    assert report["example_track_checks_total"] == 1


def test_static_initiative_follows_a_real_details_link(tmp_path):
    session = FakeSession(
        {
            f"{SITE}/specialized_courses.html": """
              <html lang="en"><body><div class="diploma_content">
              <h1>Specialized Courses</h1>
              <p>Initiative overview.</p>
              <a href="erp/">More Info</a>
              </div></body></html>
            """,
            f"{SITE}/erp/": """
              <html lang="en"><body><main><h1>Odoo for Digital Transformation</h1>
              <p>Course details.</p></main></body></html>
            """,
        }
    )
    config = {
        "name": "NTI Specialized Courses",
        "type": "static",
        "main_url": f"{SITE}/specialized_courses.html",
    }
    runner = CrawlRunner(
        tmp_path / "static-crawl",
        delay=0,
        session=session,
        initiatives={"specialized_courses": config},
    )
    runner.run()
    detail = next(
        record
        for record in runner.records
        if record["record_type"] == "initiative_section"
    )
    assert detail["title"] == "Odoo for Digital Transformation"
    assert detail["source_page_url"] == f"{SITE}/erp/"
    assert detail["recommendation_url"] == f"{SITE}/erp/"


def test_academy_sections_are_separate_and_keep_click_actions(tmp_path):
    session = FakeSession(
        {
            f"{SITE}/vendor_academies.html": """
              <html lang="en"><body><div class="eme">
              <h1>International Academies</h1>
              <div class="academy_js">
                <img src="images/academy/first.png" onclick="currentDiv(1)">
              </div>
              <div id="div1_aca" class="myacademy">
                <p>First Academy offers technical courses. It provides training.</p>
                <img src="images/academy/first.png" alt="First Academy">
              </div>
              <div id="div2_aca" class="myacademy">
                <p>Second Academy teaches cloud computing. It supports learners.</p>
              </div>
              <div class="mobile_academies">
                <p>First Academy offers technical courses. It provides training.</p>
              </div>
              </div></body></html>
            """
        }
    )
    config = {
        "name": "NTI International Academies",
        "type": "static",
        "main_url": f"{SITE}/vendor_academies.html",
    }
    runner = CrawlRunner(
        tmp_path / "academy-crawl",
        delay=0,
        session=session,
        initiatives={"international_academies": config},
    )
    runner.run()

    initiative = next(
        record for record in runner.records if record["record_type"] == "initiative"
    )
    sections = [
        record
        for record in runner.records
        if record["record_type"] == "initiative_section"
    ]
    assert len(sections) == 2
    assert "First Academy" not in initiative["text"]
    assert all(record["parent_id"] == initiative["id"] for record in sections)
    assert "It provides training" in sections[0]["text"]
    assert sections[0]["metadata"]["page_section_id"] == "div1_aca"
    actions = [
        link
        for link in initiative["links"]
        if link.get("onclick_original") == "currentDiv(1)"
    ]
    assert len(actions) == 1
    assert actions[0]["url"] is None
    assert actions[0]["type"] == "javascript_action"


def test_nti_overview_pages_are_not_mistaken_for_category_crawls(tmp_path):
    session = FakeSession(
        {
            f"{SITE}/about_nti.html": (
                "<html><body><main><h1>About NTI</h1><p>Overview.</p></main></body></html>"
            ),
            f"{SITE}/nti_objectives.html": (
                "<html><body><main><h1>Objectives</h1><p>Objectives.</p></main></body></html>"
            ),
        }
    )
    config = {
        "name": "NTI",
        "type": "nti_overview",
        "pages": [f"{SITE}/about_nti.html", f"{SITE}/nti_objectives.html"],
    }
    runner = CrawlRunner(
        tmp_path / "overview-crawl",
        delay=0,
        session=session,
        initiatives={"nti_overview": config},
    )

    manifest = runner.run()

    assert manifest["issue_count"] == 0
    assert len(
        [record for record in runner.records if record["record_type"] == "initiative"]
    ) == 2


def test_direct_listing_is_not_emitted_twice(tmp_path):
    session = FakeSession(
        {
            f"{SITE}/direct/main.html": (
                "<html><body><div class='eme'><h1>Direct Program</h1></div></body></html>"
            ),
            f"{SITE}/direct/courses.php?catID=601": """
              <html><body><div class="emeTracks">
              <h1>Courses</h1><h4>Category: Technical Training</h4>
              <a href="courses.php?catID=601">Technical Training</a>
              <div class="courseLinks">
                <a href="javascript:;" data-target="42"><div>Test Course</div></a>
              </div></div><script src="js/popupCourse.js"></script></body></html>
            """,
            f"{SITE}/direct/js/popupCourse.js": (
                """$('#part1').load("pages/modules/"+link.getAttribute('data-target')+".html");"""
            ),
            f"{SITE}/direct/pages/modules/42.html": (
                "<h1>Test Course</h1><p>Course description.</p>"
            ),
        }
    )
    config = {
        "name": "Direct Program",
        "type": "static+cats",
        "main_url": f"{SITE}/direct/main.html",
        "direct_courses_url": f"{SITE}/direct/courses.php?catID=601",
        "module_base": f"{SITE}/direct/pages/modules/",
    }
    runner = CrawlRunner(
        tmp_path / "direct-crawl",
        delay=0,
        session=session,
        initiatives={"direct": config},
    )

    manifest = runner.run()

    category_records = [
        record
        for record in runner.records
        if record["record_type"] == "category"
        and record["source_page_url"] == config["direct_courses_url"]
    ]
    assert manifest["issue_count"] == 0
    assert len(category_records) == 1
    assert category_records[0]["section_type"] == "category"
    assert any(record["record_type"] == "track" for record in runner.records)


def test_index_title_skips_loading_placeholder(tmp_path):
    url = f"{SITE}/summertraining/summermodules.php"
    runner = CrawlRunner(
        tmp_path / "index-crawl",
        delay=0,
        session=FakeSession(
            {
                url: """
                  <html><body><div class="emeTracks">
                  <h1>Loading...</h1><h2>Summer internship module details</h2>
                  </div></body></html>
                """
            }
        ),
        initiatives={},
    )
    page = runner.fetch(url, "category_index")

    record = runner._add_index_record(
        "summer", "Summer Training", url, url, page, "parent-record", {}
    )

    assert record["title"] == "Summer internship module details"


def test_image_only_modal_is_not_emitted_as_an_information_record(tmp_path):
    session = FakeSession(
        {
            f"{SITE}/initiative.html": """
              <html><body><div class="eme"><h1>Initiative</h1></div>
              <div class="modal-content">
                <div class="modal-header"><h5>Industry Partners</h5>
                  <button class="close">Close</button></div>
                <div class="modal-body"><img src="partners.png"></div>
              </div>
              <div class="modal-content">
                <div class="modal-header"><h5>Frequently Asked Questions</h5>
                  <button class="close">Close</button></div>
                <div class="modal-body"><p>Who can apply?</p><p>Graduates.</p></div>
              </div></body></html>
            """
        }
    )
    config = {
        "name": "Initiative",
        "type": "static",
        "main_url": f"{SITE}/initiative.html",
    }
    runner = CrawlRunner(
        tmp_path / "modal-crawl",
        delay=0,
        session=session,
        initiatives={"initiative": config},
    )

    runner.run()

    sections = [
        record
        for record in runner.records
        if record["record_type"] in ("faq", "initiative_section")
    ]
    assert len(sections) == 2
    faq = next(record for record in sections if record["record_type"] == "faq")
    partners = next(record for record in sections if record["title"] == "Industry Partners")
    assert "Close" not in faq["text"]
    assert partners["metadata"].get("content_kind") == "image_only"
    assert any(link["type"] == "image" for link in partners["links"])


def test_html_meta_charset_overrides_incorrect_http_default(tmp_path):
    session = FakeSession(
        {
            f"{SITE}/arabic.html": """
              <html lang="ar"><head><meta charset="UTF-8"></head>
              <body><main><h1>مبادرة</h1><p>إجراءات الالتحاق</p></main></body></html>
            """
        },
        encoding="ISO-8859-1",
    )
    config = {
        "name": "Arabic Initiative",
        "type": "static",
        "main_url": f"{SITE}/arabic.html",
    }
    runner = CrawlRunner(
        tmp_path / "arabic-crawl",
        delay=0,
        session=session,
        initiatives={"arabic": config},
    )

    manifest = runner.run()
    record = runner.records[0]

    assert manifest["page_requests"][0]["encoding"].lower() == "utf-8"
    assert "إجراءات الالتحاق" in record["text"]


def test_erp_course_uses_11001_popup_fragment_without_assigning_hireready(tmp_path):
    listing_url = f"{SITE}/erp/courses.php?catID=701"
    session = FakeSession(
        {
            f"{SITE}/erp/landing.html": (
                "<html><body><main><h1>ERP Courses</h1></main></body></html>"
            ),
            listing_url: """
              <html><body><div class="emeTracks">
              <h4>Category: ERP Functional Courses</h4>
              <div class="courseLinks">
                <a href="javascript:;" data-target="11001">
                  <div>Odoo ERP Functional</div>
                  <span class="closed">(Registration closed for this course)</span>
                </a>
              </div></div>
              <script src="js/popupCourse.js"></script></body></html>
            """,
            f"{SITE}/erp/js/popupCourse.js": (
                """$('#popover-cont').load("pages/modules/"+link.getAttribute('data-target')+".html?id="+Math.ceil(Math.random()*1000));"""
            ),
            f"{SITE}/erp/pages/modules/11001.html": """
              <h1>Odoo ERP Functional</h1>
              <h2>Course Scope</h2><p>ERP scope.</p>
              <h2>Objectives</h2><ul><li>Configure ERP modules.</li></ul>
              <h2>Target Audience</h2><p>Graduates.</p>
              <h2>Prerequisites</h2><ul><li>Basic ERP knowledge.</li></ul>
              <h2>Technical Program - Duration: 60 Hours</h2>
              <h2>Essential Soft Skills Program - Duration: 30 Hours</h2>
            """,
        }
    )
    config = {
        "name": "NTI ERP Courses",
        "type": "static+cats",
        "main_url": f"{SITE}/erp/landing.html",
        "direct_courses_url": listing_url,
        "module_base": f"{SITE}/erp/pages/modules/",
    }
    runner = CrawlRunner(
        tmp_path / "erp-crawl",
        delay=0,
        session=session,
        initiatives={"erp_courses": config},
    )

    manifest = runner.run()
    track = next(
        record
        for record in runner.records
        if record["record_type"] == "track"
    )

    assert manifest["issue_count"] == 0
    assert track["track_name"] == "Odoo ERP Functional"
    assert track["initiative_id"] == "nti-erp-courses"
    assert track["website_target_id"] == "11001"
    assert track["source_page_url"] == f"{SITE}/erp/pages/modules/11001.html"
    assert track["recommendation_url"] == listing_url
    assert track["registration_status"] == "closed"
    assert track["metadata"]["technical_hours"] == 60.0
    assert track["metadata"]["soft_skills_hours"] == 30.0
    assert track["metadata"]["duration_hours"] == 90.0


def test_popup_template_comes_from_the_page_script_and_resolves_target(tmp_path):
    session = FakeSession(
        {
            f"{SITE}/dey/js/popupCourse4m.js": (
                """$('#part1').load("pages/modules/"+link.getAttribute('data-target')+".html?id=1");"""
            )
        }
    )
    runner = CrawlRunner(tmp_path / "crawl", delay=0, session=session, initiatives={})
    soup = runner._page_soup(
        {
            "html": '<script src="js/popupCourse4m.js"></script>',
        }
    )
    template = runner._popup_template(
        soup, f"{SITE}/dey/courses4m.php?catID=306", {}
    )
    assert runner._popup_url(
        f"{SITE}/dey/courses4m.php?catID=306", template, "5517"
    ) == f"{SITE}/dey/pages/modules/5517.html"


def test_javascript_action_is_not_treated_as_a_destination(tmp_path):
    runner = CrawlRunner(
        tmp_path / "crawl",
        delay=0,
        session=FakeSession({}),
        initiatives={},
    )
    soup = runner._page_soup(
        {
            "html": """
              <div><a href="javascript:;" data-target="2581">Machine Learning</a>
              <a href="module.html">Details</a>
              <a href="mailto:help@nti.sci.eg">Contact</a></div>
            """
        }
    )
    links = runner._structured_links(soup, f"{SITE}/dey/courses.php?catID=202")
    assert links[0]["url"] is None
    assert links[0]["type"] == "javascript_action"
    assert links[0]["website_target_id"] == "2581"
    assert links[1]["url"] == f"{SITE}/dey/module.html"
    assert links[2]["url"] == "mailto:help@nti.sci.eg"
    assert links[2]["type"] == "contact"


def test_converter_detects_missing_source_and_parent_relationships():
    record = {
        "id": "track-test",
        "record_type": "track",
        "section_type": "course",
        "text": "Test track",
        "initiative_id": "test",
        "initiative": "Test",
        "metadata": {},
        "links": [],
        "parent_id": "missing-parent",
        "track_name": "Test",
        "website_target_id": "1",
        "category_url": "https://www.nti.sci.eg/category.html",
        "category_id": "1",
        "initiative_url": "https://www.nti.sci.eg/",
        "source_page_url": None,
    }
    finalized = finalize_records([record])
    report = validate_records(finalized)
    issue_types = {issue["type"] for issue in report["issues"]}
    assert "missing_source_page_url" in issue_types
    assert "missing_parent_record" in issue_types


def test_jsonl_writer_escapes_unicode_line_separators(tmp_path):
    path = tmp_path / "records.jsonl"
    record = {"text": "first\u0085second\u2028third"}

    _write_jsonl(path, [record])

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == record


def test_duration_regressions():
    cases = [
        ("## Part 1: Technical Program - Duration: 294 Hours.", 294, 294),
        ("# CCNA (120 Hours)\n## Technical Part (90 Hours)\n"
         "## Professional Skills (30 Hours)", 90, 120),
        ("## Technical Part (60 Hours)\n## Essential Soft Skills (30 Hours)", 60, 90),
        ("### Module Name: FortiGate Security (48 Hours)\n"
         "### Technical Part Duration: 36 Hours.\n### Duration: 12 Hours", 36, 48),
    ]
    for text, technical, total in cases:
        facts = CrawlRunner._duration_facts(text)
        assert facts["technical_hours"] == technical
        assert facts["total_hours"] == total
        assert all(mention["value"] > 0 for mention in facts["duration_mentions"])

    module = CrawlRunner._duration_facts("## Career development - Duration: 126 Hours.")
    assert module["career_development_hours"] == 126


def test_duration_units_and_nested_components():
    facts = CrawlRunner._duration_facts(
        "## Technical (15.5 hours)\n### Submodule (4 hours)\n"
        "## Soft skills (1 hour)\n## المدة: ٣ أشهر"
    )
    assert facts["total_hours"] == 16.5
    assert facts["duration_mentions"][-1]["unit"] == "months"
    assert facts["duration_mentions"][-1]["value"] == 3
    assert CrawlRunner._duration_facts("# Total (5 hours)\n## Technical (6 hours)")[
        "duration_conflict"
    ]

def test_module_duration_paragraphs_and_units():
    for text, value in (
        ("Module Duration: 90 Hours as follows:", 90),
        ("**Module Duration:** 105.5 hours as follows:", 105.5),
        ("Module Duration: 1 hour.", 1),
    ):
        result = CrawlRunner._duration_facts(text)
        assert result["total_hours"] == value
        assert result["duration_mentions"][0]["evidence"] == text
    days = CrawlRunner._duration_facts("### Module Duration: 20 Days.")
    assert days["duration_days"] == 20
    assert "total_hours" not in days
    assert CrawlRunner._duration_facts("المدة: ٣٠ ساعة")["total_hours"] == 30


def test_repeated_technical_detail_requires_matching_heading_and_total():
    text = (
        "### Module Name: Application Development (72 Hours)\n"
        "### Technical Module Duration: 60 Hours.\n"
        "### Application Development\n"
        "### Duration: 60 Hours\n"
        "### Module Name: Business Skills\n"
        "### Duration: 12 Hours."
    )
    result = CrawlRunner._duration_facts(text)
    assert result["total_hours"] == 72
    assert result["technical_hours"] == 60
    assert result["business_skills_hours"] == 12
    assert result["duration_mentions"][2]["aggregation"] == "repeated_component"
    conflict = text.replace("### Application Development\n", "### Different Course\n")
    assert CrawlRunner._duration_facts(conflict)["duration_conflict"]


def test_email_link_keeps_original_href_and_query():
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(
        '<a href="mailto:first.last+training@nti.sci.eg.?subject=A.B">Contact</a>',
        "html.parser",
    )
    link, = CrawlRunner._structured_links(soup, SITE)
    assert link["href_original"] == "mailto:first.last+training@nti.sci.eg.?subject=A.B"
    assert link["url"] == "mailto:first.last+training@nti.sci.eg?subject=A.B"


def test_enrichment_pdf_discovery_arabic_and_parent(tmp_path):
    from pipelines.data.enrich import add_document, official_pdfs

    url = SITE + "/program/details.pdf"
    parent = {
        "id": "parent", "initiative_id": "abc", "doc_id": "abc",
        "initiative": "Program", "initiative_url": SITE + "/program/",
        "record_type": "initiative",
        "links": [{"url": url}, {"url": "https://example.com/outside.pdf"}],
    }
    assert list(official_pdfs([parent])) == [(parent, url)]
    (tmp_path / "details.pdf").write_bytes(b"%PDF-1.7")
    (tmp_path / "details.reviewed.md").write_text("# شروط التسجيل\n\nتفاصيل المستند", encoding="utf8")
    document, = add_document(parent, {
        "url": url, "path": "details.pdf", "fetched_at": "2026-12-01T00:00:00Z",
    }, tmp_path)
    assert document["language"] == "ar"
    assert document["parent_id"] == "parent"
    assert document["metadata"]["page_number"] == 1
    assert document["source_page_url"] == url


def test_enrichment_broken_link_and_account_action():
    from pipelines.data.enrich import account_action, verify_link

    original = SITE + "/dey/multiskilled.html"
    link = {"url": original}
    verify_link(link, {"/dey/multiskilled.html": {"status": 404, "fetched_at": "observed"}})
    assert link["url"] == original
    assert link["verification"] == {"status": "broken", "http_status": 404, "observed_at": "observed"}
    assert account_action(SITE + "/erp/regGradMenu.php") == "create_graduate_profile"
    assert account_action(SITE + "/dey/signin.php") == "sign_in"
    assert account_action(SITE + "/eta/help.html") == "registration_help"


def test_news_collection_uses_archive_links_and_separate_output(tmp_path):
    from pipelines.data.enrich import news_collection

    (tmp_path / "archive.html").write_text(
        '<a href="/news_details.php?id=22">Article</a>', encoding="utf8",
    )
    article = "<main><h1>Article title</h1><time datetime='2026-12-01'></time>"
    article += "<p>" + "A public announcement. " * 8 + "</p></main>"
    (tmp_path / "article.html").write_text(article, encoding="utf8")
    result = news_collection(tmp_path, {
        "/news.php": {"path": "archive.html", "url": SITE + "/news.php"},
        "/news_details.php?id=22": {
            "status": 200, "path": "article.html", "fetched_at": "observed",
        },
    })
    assert result["written"] == 1
    assert (tmp_path / "news_records.jsonl").is_file()
    assert not (tmp_path / "nti_records.jsonl").exists()
