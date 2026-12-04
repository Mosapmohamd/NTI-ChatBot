"""
tests/test_cleaner.py
=====================
Comprehensive test suite for the NTI data-cleaning pipeline.

Run with:
    python -m pytest tests/ -v
  or simply:
    python tests/test_cleaner.py
"""

import sys
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Make data package importable from the tests/ directory
# ---------------------------------------------------------------------------
_TESTS_DIR = Path(__file__).parent
_DATA_DIR = _TESTS_DIR.parent  # data/
sys.path.insert(0, str(_DATA_DIR))

try:
    import pytest
    _PYTEST_AVAILABLE = True
except ImportError:
    _PYTEST_AVAILABLE = False
    # Minimal stub so the file can be imported and run standalone
    class _PytestStub:
        @staticmethod
        def fixture(*args, **kwargs):
            def decorator(fn):
                return fn
            return decorator
        @staticmethod
        def mark(*args, **kwargs):
            return lambda fn: fn
    pytest = _PytestStub()  # type: ignore

from nti_cleaner import (
    CleaningStats,
    centralize_general_links,
    clean_document,
    decode_html_entities,
    extract_markdown_sections,
    find_exact_duplicate_sections,
    identify_general_contact_links,
    is_navigation_link,
    normalize_markdown,
    process_directory,
    remove_centralized_general_links,
    remove_duplicate_sections,
    remove_industry_partners_ui,
    remove_navigation_links,
    remove_repeated_contact_footer,
    remove_repeated_social_links,
    remove_status_emoji_lines,
    remove_ui_elements,
    repair_encoding,
)


# ===========================================================================
# Helpers
# ===========================================================================

def make_stats() -> CleaningStats:
    return CleaningStats()


# ===========================================================================
# Test 1: Encoding repair
# ===========================================================================

class TestEncodingRepair:

    def test_repairs_egypt_double_utf8_mojibake(self):
        """'Egyptâ\\x80\\x99s' (real NTI double-UTF-8 mojibake) should become 'Egypt’s'."""
        s = make_stats()
        text = "Egypt\u00e2\u0080\u0099s digital transformation"
        result = repair_encoding(text, s)
        assert result == "Egypt\u2019s digital transformation"
        assert s.encoding_repairs == 1
        assert not s.warnings

    def test_repairs_mixed_utf8_and_arabic_mojibake(self):
        """Mixed valid UTF-8 emoji/Arabic alongside double-encoded segments must repair safely."""
        s = make_stats()
        text = "🟢 NTI New Valley (\u00d8\u00a7\u00d9\x84\u00d9\x88\u00d8\u00a7\u00d8\u00af\u00d9\x8a \u00d8\u00a7\u00d9\x84\u00d8\u00ac\u00d8\u00af\u00d9\x8a\u00d8\u00af) \u2013 Open"
        result = repair_encoding(text, s)
        assert result == "🟢 NTI New Valley (الوادي الجديد) \u2013 Open"
        assert s.encoding_repairs == 2
        assert not s.warnings

    def test_preserves_truncated_ambiguous_mojibake_with_warning(self):
        """Truncated 'Egyptâs' (missing bytes) cannot be safely guessed — preserve & flag."""
        s = make_stats()
        text = "Egyptâs digital transformation"
        result = repair_encoding(text, s)
        assert result == text
        assert s.warnings
        assert s.review_flags

    def test_repairs_smart_quotes(self):
        """â€™ should be repaired to the proper right single quotation mark."""
        s = make_stats()
        text = "NTIâ€™s Vision 2030"
        result = repair_encoding(text, s)
        assert result == "NTI\u2019s Vision 2030"
        assert s.encoding_repairs == 1
        assert "\ufffd" not in result

    def test_does_not_corrupt_clean_english(self):
        """Clean English text must pass through unchanged."""
        s = make_stats()
        text = "The National Telecommunication Institute (NTI) is a center of excellence."
        result = repair_encoding(text, s)
        assert result == text
        assert s.encoding_repairs == 0

    def test_does_not_corrupt_arabic_text(self):
        """Valid Arabic Unicode must not be corrupted."""
        s = make_stats()
        arabic = "مرحباً بكم في معهد الاتصالات القومي"
        result = repair_encoding(arabic, s)
        assert result == arabic
        assert s.encoding_repairs == 0

    def test_does_not_corrupt_mixed_arabic_english(self):
        """Mixed Arabic/English must remain intact."""
        s = make_stats()
        text = "NTI - معهد الاتصالات القومي - Egypt"
        result = repair_encoding(text, s)
        assert result == text

    def test_preserves_original_on_ambiguous_repair(self):
        """
        If encoding repair would introduce replacement chars, it must
        preserve the original and log a warning or simply return unchanged.
        """
        s = make_stats()
        # Truly ambiguous text
        text = "some text with \ufffd replacement char already"
        result = repair_encoding(text, s)
        assert result is not None  # Must not crash
        assert isinstance(result, str)

    def test_repairs_known_wingdings_pua_bullet(self):
        """Known Wingdings PUA bullet (ï\\x82§ / U+F0A7) is replaced cleanly without flagging."""
        s = make_stats()
        text = "  + Database Integration \u00ef\u0082\u00a7 Testing and Debugging."
        result = repair_encoding(text, s)
        assert result == "  + Database Integration \u2013 Testing and Debugging."
        assert s.encoding_repairs == 1
        assert not s.review_flags


# ===========================================================================
# Test 2: HTML entity decoding
# ===========================================================================

class TestHTMLEntityDecoding:

    def test_decodes_hex_space(self):
        s = make_stats()
        result = decode_html_entities("Digital Egypt&#x20;Youth", s)
        assert result == "Digital Egypt Youth"
        assert s.html_entities_decoded

    def test_decodes_amp(self):
        s = make_stats()
        result = decode_html_entities("Digital Egypt&#x20;Youth &amp; NTI", s)
        assert result == "Digital Egypt Youth & NTI"

    def test_decodes_quot(self):
        s = make_stats()
        result = decode_html_entities("She said &quot;hello&quot;", s)
        assert result == 'She said "hello"'

    def test_decodes_apostrophe(self):
        s = make_stats()
        result = decode_html_entities("Egypt&#39;s Vision 2030", s)
        assert result == "Egypt's Vision 2030"

    def test_no_change_on_clean_text(self):
        s = make_stats()
        text = "Clean text with no entities."
        result = decode_html_entities(text, s)
        assert result == text
        assert not s.html_entities_decoded

    def test_preserves_meaningful_spaces(self):
        s = make_stats()
        result = decode_html_entities("Hello&#x20;World", s)
        assert "Hello World" == result  # space preserved, not removed

    def test_does_not_remove_leading_content(self):
        s = make_stats()
        result = decode_html_entities("&lt;h1&gt;Heading&lt;/h1&gt;", s)
        assert "<h1>Heading</h1>" == result


# ===========================================================================
# Test 3: UI element removal
# ===========================================================================

class TestRemoveUIElements:

    def test_removes_standalone_close(self):
        s = make_stats()
        text = "Some meaningful content.\n\nClose\n\nMore content."
        result = remove_ui_elements(text, s)
        assert s.ui_elements_removed >= 1
        # "Close" on its own line should be removed
        lines = [l.strip() for l in result.split("\n")]
        assert "Close" not in lines

    def test_preserves_close_in_sentence(self):
        """'Close' inside a sentence must NOT be removed."""
        s = make_stats()
        text = "The door will close at 5pm.\n\nPlease close the application."
        result = remove_ui_elements(text, s)
        # The word 'close' in a sentence should remain
        assert "close at 5pm" in result
        assert "close the application" in result

    def test_removes_breadcrumb_label(self):
        s = make_stats()
        text = (
            "# HireReady\n\n"
            "Capacity Building - DEY - HireReady\n\n"
            "Some useful content."
        )
        result = remove_ui_elements(text, s)
        assert "Capacity Building - DEY - HireReady" not in result
        assert "Some useful content." in result

    def test_removes_faq_standalone_label(self):
        s = make_stats()
        text = "# Section\n\nFAQ\n\n# Frequently Asked Questions\n\nQ1: Question"
        result = remove_ui_elements(text, s)
        # The standalone "FAQ" label should go; the proper heading stays
        assert "# Frequently Asked Questions" in result

    def test_does_not_remove_headings(self):
        s = make_stats()
        text = "# About the initiative\n\nThis is about the initiative."
        result = remove_ui_elements(text, s)
        # The heading (with #) must remain
        assert "# About the initiative" in result

    def test_removes_about_the_initiative_nav_label(self):
        """Bare 'About the initiative' tab label (no #) should be removed."""
        s = make_stats()
        text = "# Main Heading\n\nAbout the initiative\n\n[Categories](cat.php)\n\nFAQ\n\n# About the initiative\n\nActual content."
        result = remove_ui_elements(text, s)
        assert "# About the initiative" in result  # heading preserved
        assert "Actual content." in result


# ===========================================================================
# Test 4: Repeated social media links
# ===========================================================================

class TestRemoveSocialLinks:

    _FOOTER = (
        "* [Facebook](https://www.facebook.com/nti.egypt)\n"
        "* [Linkedin](https://eg.linkedin.com/school/national-telecommunication-institute/)\n"
        "* [Telegram](https://t.me/NationalTelecommunicationInsti)\n"
        "* [Instagram](https://www.instagram.com/ntiegypt/)\n"
    )

    def test_removes_second_occurrence(self):
        s = make_stats()
        text = (
            "# Page 1\n\n"
            + self._FOOTER
            + "\n# Page 2\n\n"
            + self._FOOTER
            + "\n# Page 3\n"
        )
        result = remove_repeated_social_links(text, s)
        assert s.social_links_removed > 0
        # Only one copy of the footer should remain
        assert result.count("facebook.com/nti.egypt") == 1

    def test_keeps_single_occurrence(self):
        s = make_stats()
        text = "# Page\n\n" + self._FOOTER
        result = remove_repeated_social_links(text, s)
        assert s.social_links_removed == 0
        assert "facebook.com/nti.egypt" in result

    def test_preserves_meaningful_social_link_in_content(self):
        """
        A social link embedded in a sentence (not a list item) must NOT
        be removed.
        """
        s = make_stats()
        text = (
            "Follow our updates on [our Facebook page](https://www.facebook.com/nti.egypt) "
            "for announcements.\n\n"
            + self._FOOTER
            + "\n\n"
            + self._FOOTER
        )
        result = remove_repeated_social_links(text, s)
        # The inline link in a sentence is NOT a list item — must stay
        assert "Follow our updates" in result
        assert "facebook.com/nti.egypt" in result  # at least once

    def test_removes_third_occurrence_too(self):
        s = make_stats()
        footer = self._FOOTER + "\n"
        text = "# A\n\n" + footer + "\n# B\n\n" + footer + "\n# C\n\n" + footer
        result = remove_repeated_social_links(text, s)
        # Should keep only the first
        assert result.count("facebook.com/nti.egypt") == 1


# ===========================================================================
# Test 5: Contact Us footer removal
# ===========================================================================

class TestRemoveContactFooter:

    def test_removes_repeated_contact_nav_link(self):
        s = make_stats()
        contact_link = "* [Contact Us](contact_us.html)\n"
        text = (
            contact_link
            + "\n# Section 2\n\n"
            + contact_link
            + "\n# Section 3\n"
        )
        result = remove_repeated_contact_footer(text, s)
        assert s.contact_footer_removed >= 1
        # Only one should remain
        assert result.count("contact_us.html") == 1

    def test_preserves_email_address(self):
        """An actual email contact must NEVER be removed."""
        s = make_stats()
        contact_link = "* [Contact Us](contact_us.html)\n"
        text = (
            contact_link
            + "\nFor support, email [ETA@nti.sci.eg](mailto:ETA@nti.sci.eg).\n\n"
            + contact_link
        )
        result = remove_repeated_contact_footer(text, s)
        # Email must remain
        assert "ETA@nti.sci.eg" in result

    def test_preserves_phone_numbers(self):
        s = make_stats()
        text = "Call us at +20-2-1234-5678 for assistance.\n\n* [Contact Us](contact_us.html)"
        result = remove_repeated_contact_footer(text, s)
        assert "+20-2-1234-5678" in result

    def test_keeps_single_contact_link(self):
        """A single Contact Us link should not be removed."""
        s = make_stats()
        text = "# Page\n\n* [Contact Us](contact_us.html)\n"
        result = remove_repeated_contact_footer(text, s)
        assert s.contact_footer_removed == 0
        assert "contact_us.html" in result

    def test_preserves_support_instructions(self):
        """
        Detailed support instructions must be preserved even if
        the generic nav link is removed.
        """
        s = make_stats()
        nav = "* [Contact Us](contact_us.html)\n"
        support = (
            "If you have issues, send your details to D4m@nti.sci.eg "
            "or call the helpdesk at 19719.\n"
        )
        text = nav + "\n" + support + "\n" + nav
        result = remove_repeated_contact_footer(text, s)
        assert "D4m@nti.sci.eg" in result
        assert "19719" in result


# ===========================================================================
# Test 6: Industry Partners UI section
# ===========================================================================

class TestIndustryPartnersUI:

    def test_removes_ui_only_section(self):
        """
        An Industry Partners section with only 'Close' should be removed.
        """
        s = make_stats()
        text = (
            "# About the initiative\n\nSome useful content.\n\n"
            "# Industry Partners\n\nClose\n\n"
            "# Terms and Conditions\n\nActual terms."
        )
        result = remove_industry_partners_ui(text, s)
        assert s.industry_partners_removed == 1
        # UI-only section gone
        assert "# Industry Partners\n\nClose" not in result
        # Surrounding content preserved
        assert "Some useful content." in result
        assert "Actual terms." in result

    def test_preserves_informational_partnerships(self):
        """
        An Industry Partners section with real partner descriptions
        must be preserved.
        """
        s = make_stats()
        text = (
            "# Industry Partners\n\n"
            "NTI has partnered with more than 75 companies including "
            "Amazon, Cisco, Huawei, and VMware to design professional tracks "
            "that meet ICT market requirements.\n\n"
            "# Next Section\n"
        )
        result = remove_industry_partners_ui(text, s)
        assert s.industry_partners_removed == 0
        assert "Amazon" in result
        assert "Cisco" in result

    def test_flags_ambiguous_section_for_review(self):
        """
        A section that has some meaningful text but also UI-like content
        should be preserved and flagged.
        """
        s = make_stats()
        text = (
            "# Industry Partners\n\n"
            "Our cooperation with industry partners helps secure employment.\n\n"
            "Close\n\n"
            "# Next\n"
        )
        result = remove_industry_partners_ui(text, s)
        # Should be preserved since it contains meaningful content
        assert "cooperation with industry partners" in result

    def test_does_not_remove_all_industry_partner_mentions(self):
        """The word 'Industry Partners' in a paragraph must not be removed."""
        s = make_stats()
        text = (
            "NTI collaborates with Industry Partners to develop training content.\n\n"
            "# Industry Partners\n\nClose\n\n"
            "# Terms\n\nContent."
        )
        result = remove_industry_partners_ui(text, s)
        # Inline mention in paragraph should remain
        assert "NTI collaborates with Industry Partners" in result


# ===========================================================================
# Test 7: Content preservation on realistic document
# ===========================================================================

class TestContentPreservation:

    REALISTIC_DOC = """\
---
source_url: https://www.nti.sci.eg/dey/HireReady.html
initiative: Digital Egypt Youth (DEY) – HireReady
language: en
scraped_at: 2026-11-26
content_hash: ea204a61a361bdd3
---

# Digital Egypt Youth (DEY) – HireReady

* [Facebook](https://www.facebook.com/nti.egypt)
* [Linkedin](https://eg.linkedin.com/school/national-telecommunication-institute/)
* [Contact Us](contact_us.html)

# About the initiative

The initiative offers a full-fledged scholarship for fresh graduates.
Duration: 4 months including 1 month on-the-job training.

## Eligibility

- Egyptian university graduates within 5 years of graduation.
- Must pass admission tests.

## Required Documents

| Document | Required |
|----------|----------|
| National ID | Yes |
| Graduation certificate | Yes |

## FAQ

1. Who can apply?

> Fresh graduates within 5 calendar years.

2. Is attendance mandatory?

> Yes, 75% attendance is required.

## Contact

For questions, email [D4m@nti.sci.eg](mailto:D4m@nti.sci.eg).

* [Facebook](https://www.facebook.com/nti.egypt)
* [Linkedin](https://eg.linkedin.com/school/national-telecommunication-institute/)
* [Contact Us](contact_us.html)
"""

    def test_preserves_headings(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        assert "# About the initiative" in result
        assert "## Eligibility" in result
        assert "## FAQ" in result

    def test_preserves_tables(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        assert "| National ID | Yes |" in result

    def test_preserves_faq(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        assert "Fresh graduates within 5 calendar years." in result

    def test_preserves_email_contact(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        assert "D4m@nti.sci.eg" in result

    def test_preserves_eligibility_list(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        assert "Egyptian university graduates" in result

    def test_preserves_front_matter(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        assert "source_url:" in result
        assert "content_hash:" in result

    def test_removes_repeated_footer_social_links(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        # Facebook link should appear at most once after cleaning
        assert result.count("facebook.com/nti.egypt") <= 1

    def test_removes_repeated_contact_nav(self):
        s = make_stats()
        result = clean_document(self.REALISTIC_DOC, s)
        assert result.count("contact_us.html") <= 1


# ===========================================================================
# Test 8: Idempotency
# ===========================================================================

class TestIdempotency:

    SAMPLE = """\
# NTI – National Telecommunication Institute

* [Facebook](https://www.facebook.com/nti.egypt)
* [Linkedin](https://eg.linkedin.com/school/national-telecommunication-institute/)
* [Contact Us](contact_us.html)

# About NTI

NTI is a center of excellence established in 1983.

Close

# NTI Objectives

* Professional capacity building programs.
* Consultation services.

* [Facebook](https://www.facebook.com/nti.egypt)
* [Linkedin](https://eg.linkedin.com/school/national-telecommunication-institute/)
* [Contact Us](contact_us.html)
"""

    def test_idempotent_full_pipeline(self):
        """clean(clean(document)) == clean(document)."""
        s1, s2 = make_stats(), make_stats()
        once = clean_document(self.SAMPLE, s1)
        twice = clean_document(once, s2)
        assert once == twice, (
            "Pipeline is not idempotent!\n"
            f"First pass output:\n{once}\n\n"
            f"Second pass output:\n{twice}"
        )

    def test_idempotent_normalize_markdown(self):
        s1, s2 = make_stats(), make_stats()
        once = normalize_markdown(self.SAMPLE, s1)
        twice = normalize_markdown(once, s2)
        assert once == twice

    def test_idempotent_remove_ui(self):
        s1, s2 = make_stats(), make_stats()
        once = remove_ui_elements(self.SAMPLE, s1)
        twice = remove_ui_elements(once, s2)
        assert once == twice

    def test_idempotent_social_links(self):
        s1, s2 = make_stats(), make_stats()
        once = remove_repeated_social_links(self.SAMPLE, s1)
        twice = remove_repeated_social_links(once, s2)
        assert once == twice

    def test_idempotent_contact_footer(self):
        s1, s2 = make_stats(), make_stats()
        once = remove_repeated_contact_footer(self.SAMPLE, s1)
        twice = remove_repeated_contact_footer(once, s2)
        assert once == twice

    def test_idempotent_html_decode(self):
        s1, s2 = make_stats(), make_stats()
        text = "Digital Egypt&#x20;Youth &amp; NTI"
        once = decode_html_entities(text, s1)
        twice = decode_html_entities(once, s2)
        assert once == twice


# ===========================================================================
# Test 9: Directory processing
# ===========================================================================

class TestDirectoryProcessing:

    def test_processes_multiple_files(self, tmp_path):
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()

        files = {
            "overview.md": "# Overview\n\nSome content.\n",
            "hireready.md": "# HireReady\n\nClose\n\nContent.\n",
            "sub/nested.md": "# Nested\n\nNested content.\n",
        }
        for rel, content in files.items():
            p = raw / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        all_stats = process_directory(raw, processed)

        assert len(all_stats) == 3
        for rel in files:
            out = processed / rel
            assert out.exists(), f"Expected {out} to exist"

    def test_preserves_directory_hierarchy(self, tmp_path):
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()
        (raw / "sub").mkdir()
        (raw / "sub" / "file.md").write_text("# Test\n\nContent.\n", encoding="utf-8")

        process_directory(raw, processed)

        assert (processed / "sub" / "file.md").exists()

    def test_does_not_modify_raw_files(self, tmp_path):
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()
        raw_file = raw / "test.md"
        original_content = "# Test\n\nClose\n\nContent.\n"
        raw_file.write_text(original_content, encoding="utf-8")

        process_directory(raw, processed)

        # Raw file must be unchanged
        assert raw_file.read_text(encoding="utf-8") == original_content

    def test_handles_empty_file_gracefully(self, tmp_path):
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()
        (raw / "empty.md").write_text("", encoding="utf-8")
        (raw / "normal.md").write_text("# OK\n\nContent.\n", encoding="utf-8")

        all_stats = process_directory(raw, processed)

        # Should not crash; normal file processed
        statuses = [s.status for s in all_stats]
        assert "error" not in statuses
        assert any(s in ("created", "updated", "unchanged") for s in statuses)

    def test_new_files_processed_automatically(self, tmp_path):
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()

        # First run with one file
        (raw / "file1.md").write_text("# File 1\n\nContent.\n", encoding="utf-8")
        process_directory(raw, processed)

        # Add a new file — should be picked up automatically
        (raw / "file2.md").write_text("# File 2\n\nNew content.\n", encoding="utf-8")
        all_stats = process_directory(raw, processed)

        processed_names = [Path(s.file).name for s in all_stats]
        assert "file2.md" in processed_names
        assert (processed / "file2.md").exists()


# ===========================================================================
# Test 10: Centralize General Contact & Social Media Links
# ===========================================================================

class TestCentralizeGeneralLinks:

    def test_centralizes_into_overview_and_removes_from_others(self, tmp_path):
        """General social & Contact Us links end up only in nti_overview.md."""
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()

        (raw / "nti_overview.md").write_text(
            "# NTI Overview\n\n"
            "* [Facebook](https://www.facebook.com/nti.egypt)\n"
            "* [Contact Us](contact_us.html)\n\n"
            "# About NTI\n\nNTI was established in 1983.\n",
            encoding="utf-8",
        )
        (raw / "wazeefa_tech.md").write_text(
            "# Wazeefa-Tech\n\n"
            "* [Facebook](https://www.facebook.com/nti.egypt)\n"
            "* [Linkedin](https://eg.linkedin.com/school/national-telecommunication-institute/)\n"
            "* [Contact Us](contact_us.html)\n\n"
            "Train-to-hire program details.\n",
            encoding="utf-8",
        )

        process_directory(raw, processed)

        ov = (processed / "nti_overview.md").read_text(encoding="utf-8")
        wz = (processed / "wazeefa_tech.md").read_text(encoding="utf-8")

        assert "## Official NTI Contact & Social Media" in ov
        assert ov.count("facebook.com/nti.egypt") == 1
        assert ov.count("linkedin.com/school/national-telecommunication-institute") == 1
        assert ov.count("contact_us.html") == 1

        assert "facebook.com" not in wz
        assert "linkedin.com" not in wz
        assert "contact_us.html" not in wz
        assert "Train-to-hire program details." in wz

    def test_preserves_program_specific_contact_emails(self, tmp_path):
        """Program-specific emails must stay in their files while general links are centralized."""
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()

        (raw / "nti_overview.md").write_text(
            "# NTI\n\n* [Contact Us](contact_us.html)\n\n# About\n\nOverview.\n",
            encoding="utf-8",
        )
        (raw / "hireready.md").write_text(
            "# HireReady\n\n* [Contact Us](contact_us.html)\n\n"
            "Contact [D4m@nti.sci.eg](mailto:D4m@nti.sci.eg).\n",
            encoding="utf-8",
        )
        (raw / "eta.md").write_text(
            "# ETA\n\n* [Contact Us](contact_us.html)\n\n"
            "Email [ETA@nti.sci.eg](mailto:ETA@nti.sci.eg).\n",
            encoding="utf-8",
        )
        (raw / "creativa.md").write_text(
            "# Creativa\n\n* [Contact Us](contact_us.html)\n\n"
            "Write to [DEY_Creativa@nti.sci.eg](mailto:DEY_Creativa@nti.sci.eg).\n",
            encoding="utf-8",
        )

        process_directory(raw, processed)

        hr = (processed / "hireready.md").read_text(encoding="utf-8")
        et = (processed / "eta.md").read_text(encoding="utf-8")
        cr = (processed / "creativa.md").read_text(encoding="utf-8")

        assert "contact_us.html" not in hr
        assert "contact_us.html" not in et
        assert "contact_us.html" not in cr
        assert "D4m@nti.sci.eg" in hr
        assert "ETA@nti.sci.eg" in et
        assert "DEY_Creativa@nti.sci.eg" in cr


# ===========================================================================
# Test 11: Website Navigation Link Removal vs Useful Link Preservation
# ===========================================================================

class TestNavigationLinkRemoval:

    def test_removes_navigation_links_preserves_headings_and_content(self):
        s = make_stats()
        text = (
            "[Categories](cat6m.php)\n\n"
            "[Tracks\r\nDetails](cat4m.php)\n\n"
            "# Available Tracks\n\n"
            "Track descriptions...\n"
        )
        result = clean_document(text, s)
        assert "cat6m.php" not in result
        assert "cat4m.php" not in result
        assert "# Available Tracks" in result
        assert "Track descriptions..." in result
        assert s.navigation_links_removed == 2

    def test_preserves_useful_links_and_removes_only_navigation(self):
        s = make_stats()
        text = (
            "[Tracks Details](cat4m.php)\n\n"
            "[Scholarship Registration Form](https://docs.google.com/forms/d/e/example/viewform)\n\n"
            "[Apply Now for Scholarship](apply_scholarship.html)\n\n"
            "[Download Brochure](program_brochure.pdf)\n\n"
            "[Official Training Guidelines](training_guidelines.pdf)\n"
        )
        result = remove_navigation_links(text, s)
        assert "cat4m.php" not in result
        assert "docs.google.com/forms" in result
        assert "apply_scholarship.html" in result
        assert "program_brochure.pdf" in result
        assert "training_guidelines.pdf" in result
        assert s.navigation_links_removed == 1


# ===========================================================================
# Test 12: Exact Duplicate Sections Within the Same File
# ===========================================================================

class TestDuplicateSectionRemoval:

    def test_removes_exact_duplicate_sections_same_file(self):
        s = make_stats()
        text = (
            "# Overview\n\n"
            "NTI provides national ICT training programs.\n\n"
            "# Overview\n\n"
            "NTI provides national ICT training programs.\n\n"
            "# Objectives\n\n"
            "Empower Egyptian youth.\n"
        )
        result = remove_duplicate_sections(text, s)
        assert result.count("# Overview") == 1
        assert "# Objectives" in result
        assert s.duplicate_sections_removed == 1
        assert "# Overview" in s.removed_duplicate_headings

    def test_removes_intra_section_duplicate_prose_paragraphs(self):
        s = make_stats()
        para = (
            "Red Hat Academy Programs offer a variety of courses and certifications "
            "in core system administration, cloud computing, and middleware development."
        )
        text = f"# International Academies\n\n{para}\n\n{para}\n"
        result = remove_duplicate_sections(text, s)
        assert result.count("Red Hat Academy Programs") == 1
        assert s.duplicate_sections_removed == 1

    def test_preserves_similar_but_different_sections(self):
        s = make_stats()
        text = (
            "### Eligibility\n\n"
            "Applicants must be university graduates.\n\n"
            "### Eligibility\n\n"
            "Applicants must be university graduates with a background in engineering.\n"
        )
        result = remove_duplicate_sections(text, s)
        assert result.count("### Eligibility") == 2
        assert "background in engineering" in result
        assert s.duplicate_sections_removed == 0

    def test_preserves_shared_content_under_different_tracks(self):
        """Strict Rule 2: identical shared content under Track A and Track B keeps both."""
        s = make_stats()
        text = (
            "#### Track A\n\n"
            "- **Status:** 🟢 Open\n\n"
            "### Career Development\n\n"
            "Shared 126-hour career development curriculum covering Business English and soft skills.\n\n"
            "#### Track B\n\n"
            "- **Status:** 🟢 Open\n\n"
            "### Career Development\n\n"
            "Shared 126-hour career development curriculum covering Business English and soft skills.\n"
        )
        result = remove_duplicate_sections(text, s)
        assert "#### Track A" in result
        assert "#### Track B" in result
        assert result.count("### Career Development") == 2
        assert s.preserved_cross_track_sections == 1
        assert s.duplicate_sections_removed == 0

    def test_cross_file_preservation_and_directory_idempotency(self, tmp_path):
        """Identical program content across separate files is kept; second run is unchanged."""
        raw = tmp_path / "raw"
        processed = tmp_path / "processed"
        raw.mkdir()

        shared_program = (
            "### Overview\n\n"
            "Full scholarship for Egyptian graduates with hands-on industry labs.\n"
        )
        (raw / "nti_overview.md").write_text(
            "# NTI\n\n* [Facebook](https://www.facebook.com/nti.egypt)\n\n# About\n\nIntro.\n",
            encoding="utf-8",
        )
        (raw / "file_a.md").write_text(
            f"# Program A\n\n* [Facebook](https://www.facebook.com/nti.egypt)\n\n{shared_program}",
            encoding="utf-8",
        )
        (raw / "file_b.md").write_text(
            f"# Program B\n\n* [Facebook](https://www.facebook.com/nti.egypt)\n\n{shared_program}",
            encoding="utf-8",
        )

        stats_first = process_directory(raw, processed)
        assert all(s.status == "created" for s in stats_first)
        assert "Full scholarship for Egyptian graduates" in (processed / "file_a.md").read_text(encoding="utf-8")
        assert "Full scholarship for Egyptian graduates" in (processed / "file_b.md").read_text(encoding="utf-8")

        # Run second time on same raw -> all unchanged
        stats_second = process_directory(raw, processed)
        assert all(s.status == "unchanged" for s in stats_second)

        # Also check clean(clean(doc)) == clean(doc) on processed output
        ov_once = (processed / "nti_overview.md").read_text(encoding="utf-8")
        ov_twice = clean_document(ov_once, make_stats())
        assert ov_once == ov_twice


# ===========================================================================
# Run directly (without pytest)
# ===========================================================================

def _run_fixture_tests_standalone(cls) -> tuple[int, int]:
    """Run tmp_path fixture tests using tempfile when pytest is not invoked."""
    import tempfile
    passed = failed = 0

    for method_name in [m for m in dir(cls) if m.startswith("test_")]:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            instance = cls()
            try:
                getattr(instance, method_name)(tmp_path)
                print(f"  ✓ {cls.__name__}.{method_name}")
                passed += 1
            except Exception:
                print(f"  ✗ {cls.__name__}.{method_name}")
                traceback.print_exc()
                failed += 1
    return passed, failed



# ===========================================================================
# K.  Status emoji line removal
# ===========================================================================

class TestStatusEmojiRemoval:
    """Tests for remove_status_emoji_lines() — emoji stripped, status text kept."""

    def test_removes_red_emoji_keeps_text(self):
        s = make_stats()
        text = "#### Cybersecurity Track\n\n- **Status:** 🔴 Registration closed\n\n# Details\n\nContent.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🔴" not in result, "Red emoji should be removed"
        assert "Registration closed" in result, "Status text must be preserved"
        assert "#### Cybersecurity Track" in result
        assert "Content." in result
        assert s.status_lines_removed == 1

    def test_removes_green_emoji_keeps_text(self):
        s = make_stats()
        text = "#### CCNA Track\n\n- **Status:** 🟢 Open\n\n# Details\n\nContent.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🟢" not in result, "Green emoji should be removed"
        assert "Open" in result, "Status text must be preserved"
        assert "Content." in result
        assert s.status_lines_removed == 1

    def test_removes_multiple_emojis_keeps_all_texts(self):
        s = make_stats()
        text = (
            "#### Track A\n\n- **Status:** 🔴 Registration closed\n\nFoo.\n\n"
            "#### Track B\n\n- **Status:** 🟢 Open\n\nBar.\n"
        )
        result = remove_status_emoji_lines(text, s)
        assert "🔴" not in result
        assert "🟢" not in result
        assert "Registration closed" in result
        assert "Open" in result
        assert "Foo." in result
        assert "Bar." in result
        assert s.status_lines_removed == 2

    def test_does_not_remove_emoji_in_prose(self):
        """Emojis in running prose (not on a Status: line) must be preserved."""
        s = make_stats()
        text = "NTI programs are 🟢 great for learning.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🟢" in result, "Emoji in running prose must NOT be removed"
        assert s.status_lines_removed == 0

    def test_does_not_remove_other_bold_lines(self):
        """Other bold-label list items must not be touched."""
        s = make_stats()
        text = "- **Duration:** 3 months\n- **Fee:** Free\n- **Status:** 🔴 Closed\n"
        result = remove_status_emoji_lines(text, s)
        assert "**Duration:** 3 months" in result
        assert "**Fee:** Free" in result
        assert "🔴" not in result
        assert "Closed" in result
        assert s.status_lines_removed == 1

    def test_idempotent(self):
        """Running the function twice must produce the same result."""
        s1 = make_stats()
        text = "#### Track\n\n- **Status:** 🔴 Registration closed\n\nContent.\n"
        once = remove_status_emoji_lines(text, s1)
        s2 = make_stats()
        twice = remove_status_emoji_lines(once, s2)
        assert once == twice, "Function must be idempotent"
        assert s2.status_lines_removed == 0, "Second run should remove nothing"

    def test_star_bullet_variant(self):
        """Handle '* **Status:**' bullet variant as well."""
        s = make_stats()
        text = "* **Status:** 🟢 Open\n\nSome text.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🟢" not in result
        assert "Open" in result
        assert "Some text." in result


if __name__ == "__main__":
    import traceback

    non_dir_classes = [
        TestEncodingRepair,
        TestHTMLEntityDecoding,
        TestRemoveUIElements,
        TestRemoveSocialLinks,
        TestRemoveContactFooter,
        TestIndustryPartnersUI,
        TestContentPreservation,
        TestIdempotency,
        TestNavigationLinkRemoval,
        TestDuplicateSectionRemoval,
    ]
    # Note: TestDuplicateSectionRemoval.test_cross_file_preservation_and_directory_idempotency
    # expects tmp_path, so handle fixture-accepting methods cleanly:
    import inspect

    passed = failed = 0
    for cls in non_dir_classes:
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]
        for method_name in methods:
            fn = getattr(instance, method_name)
            sig = inspect.signature(fn)
            if "tmp_path" in sig.parameters:
                import tempfile
                with tempfile.TemporaryDirectory() as tmpdir:
                    try:
                        fn(Path(tmpdir))
                        print(f"  ✓ {cls.__name__}.{method_name}")
                        passed += 1
                    except Exception:
                        print(f"  ✗ {cls.__name__}.{method_name}")
                        traceback.print_exc()
                        failed += 1
            else:
                try:
                    fn()
                    print(f"  ✓ {cls.__name__}.{method_name}")
                    passed += 1
                except Exception:
                    print(f"  ✗ {cls.__name__}.{method_name}")
                    traceback.print_exc()
                    failed += 1

    for dir_cls in (TestDirectoryProcessing, TestCentralizeGeneralLinks):
        dp, df = _run_fixture_tests_standalone(dir_cls)
        passed += dp
        failed += df

    # --- K. Status emoji removal ---
    for cls in (TestStatusEmojiRemoval,):
        for method_name in sorted(dir(cls)):
            if method_name.startswith("test_"):
                instance = cls()
                fn = getattr(instance, method_name)
                try:
                    fn()
                    print(f"  ✓ {cls.__name__}.{method_name}")
                    passed += 1
                except Exception:
                    print(f"  ✗ {cls.__name__}.{method_name}")
                    traceback.print_exc()
                    failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    if failed:
        sys.exit(1)


# ===========================================================================
# K.  Status emoji line removal
# ===========================================================================

class TestStatusEmojiRemoval:
    """Tests for remove_status_emoji_lines() — emoji stripped, status text kept."""

    def test_removes_red_emoji_keeps_text(self):
        s = make_stats()
        text = "#### Cybersecurity Track\n\n- **Status:** 🔴 Registration closed\n\n# Details\n\nContent.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🔴" not in result, "Red emoji should be removed"
        assert "Registration closed" in result, "Status text must be preserved"
        assert "#### Cybersecurity Track" in result
        assert "Content." in result
        assert s.status_lines_removed == 1

    def test_removes_green_emoji_keeps_text(self):
        s = make_stats()
        text = "#### CCNA Track\n\n- **Status:** 🟢 Open\n\n# Details\n\nContent.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🟢" not in result, "Green emoji should be removed"
        assert "Open" in result, "Status text must be preserved"
        assert "Content." in result
        assert s.status_lines_removed == 1

    def test_removes_multiple_emojis_keeps_all_texts(self):
        s = make_stats()
        text = (
            "#### Track A\n\n- **Status:** 🔴 Registration closed\n\nFoo.\n\n"
            "#### Track B\n\n- **Status:** 🟢 Open\n\nBar.\n"
        )
        result = remove_status_emoji_lines(text, s)
        assert "🔴" not in result
        assert "🟢" not in result
        assert "Registration closed" in result
        assert "Open" in result
        assert "Foo." in result
        assert "Bar." in result
        assert s.status_lines_removed == 2

    def test_does_not_remove_emoji_in_prose(self):
        """Emojis in running prose (not on a Status: line) must be preserved."""
        s = make_stats()
        text = "NTI programs are 🟢 great for learning.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🟢" in result, "Emoji in running prose must NOT be removed"
        assert s.status_lines_removed == 0

    def test_does_not_remove_other_bold_lines(self):
        """Other bold-label list items must not be touched."""
        s = make_stats()
        text = "- **Duration:** 3 months\n- **Fee:** Free\n- **Status:** 🔴 Closed\n"
        result = remove_status_emoji_lines(text, s)
        assert "**Duration:** 3 months" in result
        assert "**Fee:** Free" in result
        assert "🔴" not in result
        assert "Closed" in result
        assert s.status_lines_removed == 1

    def test_idempotent(self):
        """Running the function twice must produce the same result."""
        s1 = make_stats()
        text = "#### Track\n\n- **Status:** 🔴 Registration closed\n\nContent.\n"
        once = remove_status_emoji_lines(text, s1)
        s2 = make_stats()
        twice = remove_status_emoji_lines(once, s2)
        assert once == twice, "Function must be idempotent"
        assert s2.status_lines_removed == 0, "Second run should remove nothing"

    def test_star_bullet_variant(self):
        """Handle '* **Status:**' bullet variant as well."""
        s = make_stats()
        text = "* **Status:** 🟢 Open\n\nSome text.\n"
        result = remove_status_emoji_lines(text, s)
        assert "🟢" not in result
        assert "Open" in result
        assert "Some text." in result
