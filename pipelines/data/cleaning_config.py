"""
cleaning_config.py
==================
Central configuration for the NTI data-cleaning pipeline.

Edit this file to:
  - Toggle individual cleaning steps on/off.
  - Add new UI patterns, social-media domains, footer patterns, etc.
  - Adjust conservative encoding-repair settings.

Do NOT put business logic here — keep it pure data/settings.
"""

# ---------------------------------------------------------------------------
# 1. Feature toggles
#    Set any step to False to skip it completely.
# ---------------------------------------------------------------------------
CLEANING_CONFIG = {
    "repair_encoding": True,
    "decode_html_entities": True,
    "remove_ui_elements": True,
    "remove_repeated_social_links": True,
    "remove_repeated_contact_footer": True,
    "remove_industry_partners_ui": True,
    "centralize_general_links": True,
    "remove_navigation_links": True,
    "remove_exact_duplicate_sections": True,
    "remove_status_emoji_lines": True,
    "normalize_markdown": True,
}

# ---------------------------------------------------------------------------
# 2. Encoding repair settings
# ---------------------------------------------------------------------------
ENCODING_CONFIG = {
    # Candidate encodings tried (in order) when mojibake is suspected.
    "candidate_encodings": ["utf-8", "utf-8-sig", "windows-1252", "latin-1", "cp1256"],

    # Maximum fraction of replacement characters (U+FFFD) allowed in a
    # repaired string before we reject the repair.
    "max_replacement_char_fraction": 0.02,

    # Minimum improvement required: repaired text must contain strictly
    # fewer suspicious sequences than the original to be accepted.
    "require_improvement": True,

    # Known mojibake character sequences (UTF-8 bytes mis-decoded as
    # Latin-1 / Windows-1252 and saved back as UTF-8).
    "mojibake_signatures": [
        "â\x80\x99",  # ’ (U+2019)
        "â\x80\x98",  # ‘ (U+2018)
        "â\x80\x9c",  # “ (U+201C)
        "â\x80\x9d",  # ” (U+201D)
        "â\x80\x93",  # – (U+2013)
        "â\x80\x94",  # — (U+2014)
        "â\x80¦",     # … (U+2026)
        "â\x80¢",     # • (U+2022)
        "â€™",        # ’ (cp1252 variant)
        "â€œ",        # “ (cp1252 variant)
        "â€\x9d",     # ”
        "â€",         # Generic smart-quote prefix
        "â",          # Lone â (Latin â mis-decoded)
        "Ã¯",         # ï
        "Ã©",         # é
        "Ã ",         # à
        "Ã",          # Ã followed by various chars
        "Â\xa0",      # NBSP mojibake
        "Ø\x8c",      # Arabic comma ،
        "Ø§",         # Arabic alef mojibake
        "Ø¥",         # Arabic alef hamza below mojibake
        "Ù\x88",      # Arabic waw mojibake
        "\x80\x99",   # control-char tail
        "\x80\x9c",
        "\x80\x9d",
    ],

    # Explicit replacements for confirmed non-Unicode font artifacts (e.g.
    # Wingdings/Symbol Private Use Area characters pasted from MS Word).
    # 0xEF 0x82 0xA7 ("ï\x82§") is UTF-8 for U+F0A7 (Wingdings square bullet ▪),
    # used inline as a topic separator in scraped course syllabi.
    "known_pua_replacements": {
        "\u00ef\u0082\u00a7": "–",
        "\uf0a7": "–",
    },
}

# ---------------------------------------------------------------------------
# 3. UI-element patterns to remove
#    These are standalone lines (after stripping) that represent website
#    navigation / modal-close buttons / breadcrumbs with NO surrounding
#    informational context.
#
#    Rules applied during remove_ui_elements():
#      - A line matches a pattern only when it is a standalone line
#        (the previous and next non-blank lines do NOT make it part of a
#        sentence or list item).
#      - Pattern matching is case-insensitive.
# ---------------------------------------------------------------------------
UI_ELEMENT_PATTERNS = [
    # Modal close buttons
    r"^Close$",
    r"^×$",

    # Page-level breadcrumb navigation labels (not links)
    r"^Capacity Building - DEY - HireReady$",
    r"^Capacity Building - DEY - Upskilling Programs$",
    r"^Capacity Building - DEY - CIT Career Launch$",
    r"^Capacity Building - DEY - Creativa$",
    r"^NTI-Huawei Egyptian Talents Academy \(ETA\)$",

    # Tab / section-navigation labels (standalone, not heading-prefixed)
    r"^About\s*$",
    r"^About\s+the\s+initiative\s*$",
    r"^Terms\s+and\s+Conditions\s*$",
    r"^Terms\s+and\s+Regulations\s*$",
    r"^FAQ\s*$",
    r"^Courses\s*$",
    r"^Courses by Governorate\s*$",
    r"^Industry\s*$",
    r"^Partners\s*$",
]

# ---------------------------------------------------------------------------
# 4. Social-media footer link patterns
#    A "footer social link" is a Markdown list item whose link text is
#    EXACTLY one of these labels and whose URL matches one of the domains.
#    We only remove blocks that appear as a repeated footer cluster
#    (same set of links appearing 2+ times in the document).
# ---------------------------------------------------------------------------
SOCIAL_LINK_CONFIG = {
    # Link-text labels that identify social/footer links (case-insensitive)
    "labels": [
        "facebook",
        "linkedin",
        "instagram",
        "youtube",
        "twitter",
        "x",          # rebranded Twitter
        "telegram",
        "tiktok",
        "snapchat",
        "whatsapp",
    ],

    # Domains whose URLs confirm the link is social-media
    "domains": [
        "facebook.com",
        "fb.com",
        "linkedin.com",
        "instagram.com",
        "youtube.com",
        "youtu.be",
        "twitter.com",
        "x.com",
        "t.me",
        "telegram.me",
        "tiktok.com",
        "snapchat.com",
        "wa.me",
        "whatsapp.com",
    ],

    # Minimum number of occurrences of the SAME link to treat it as repeated.
    "min_repetitions": 2,
}

# ---------------------------------------------------------------------------
# 5. Contact-Us footer patterns
#    A "generic Contact Us footer link" is a Markdown list item whose
#    link text is exactly "Contact Us" (case-insensitive) pointing to a
#    relative path like contact_us.html — not an email address or phone.
#    We remove it only when it appears as a repeated navigation element.
# ---------------------------------------------------------------------------
CONTACT_FOOTER_CONFIG = {
    # Exact link-text labels (case-insensitive) that are generic nav links
    "nav_labels": ["contact us", "contactus", "contact_us"],

    # URL patterns that identify these as navigation (not actual contact info)
    "nav_url_patterns": [
        r"contact_us\.html",
        r"contact-us\.html",
        r"contactus\.html",
        r"contact\.html",
        r"/contact/?$",
    ],

    # Minimum repetitions before removal
    "min_repetitions": 2,
}

# ---------------------------------------------------------------------------
# 6. Industry Partners UI section markers
#    A "UI-only Industry Partners section" matches ALL of:
#      a. The section heading is exactly "Industry Partners" (H1–H4).
#      b. The section body contains NO substantive text paragraphs
#         (only "Close", blank lines, or pure-link list items).
#    Sections that contain descriptive paragraphs are PRESERVED.
# ---------------------------------------------------------------------------
INDUSTRY_PARTNERS_CONFIG = {
    # Heading text (case-insensitive) that identifies the section
    "heading_pattern": r"^#{1,4}\s+Industry Partners\s*$",

    # If the section body has fewer than this many non-trivial characters,
    # treat it as UI-only and remove it.
    "max_ui_body_chars": 80,

    # Phrases that, if found in the body, signal meaningful content
    # and prevent removal even if the body is short.
    "preserve_if_contains": [
        "partner",
        "collaboration",
        "cooperat",
        "agreement",
        "academy",
        "company",
        "companies",
        "sponsor",
        "support",
    ],
}

# ---------------------------------------------------------------------------
# 7. Markdown normalisation settings
# ---------------------------------------------------------------------------
NORMALIZE_CONFIG = {
    # Collapse runs of more than this many blank lines into exactly 2.
    "max_consecutive_blank_lines": 2,

    # Remove trailing whitespace from every line.
    "strip_trailing_whitespace": True,

    # Normalise Windows (CRLF) and old Mac (CR) line endings to LF.
    "normalize_line_endings": True,

    # Ensure file ends with a single newline.
    "ensure_final_newline": True,
}

# ---------------------------------------------------------------------------
# 9. General contact & social media link centralization
# ---------------------------------------------------------------------------
CENTRALIZE_LINKS_CONFIG = {
    # Target overview document that hosts the single canonical copy.
    "overview_filename": "nti_overview.md",

    # Section headings used when creating/updating the centralized block.
    "section_heading": "## Official NTI Contact & Social Media",
    "contact_subheading": "### Contact Information",
    "social_subheading": "### Social Media",

    # A link appearing in at least this many documents (or already in the
    # overview footer/header cluster) is treated as a general website link.
    "min_cross_file_occurrences": 2,

    # Known official NTI social media URL substrings (ensures official accounts
    # are recognized safely without guessing).
    "known_official_social_urls": [
        "facebook.com/nti.egypt",
        "linkedin.com/school/national-telecommunication-institute",
        "t.me/nationaltelecommunicationinsti",
        "instagram.com/ntiegypt",
    ],
}

# ---------------------------------------------------------------------------
# 10. Website navigation link removal
#     Distinguishes navigation-only links (menus, breadcrumbs, category pages)
#     from useful informational links (PDFs, registration forms, brochures).
# ---------------------------------------------------------------------------
NAVIGATION_CONFIG = {
    # Link labels that represent website navigation buttons/tabs (case-insensitive)
    "nav_labels": [
        "categories",
        "tracks details",
        "tracks by category",
        "tracks by governorate",
        "courses",
        "courses by governorate",
        "home",
        "about us",
        "about",
        "about the initiative",
        "contact us",
        "back",
        "next",
        "previous",
        "prev",
        "main menu",
        "menu",
        "more info",
        "read more",
        "learn more",
        "view all",
        "see all",
    ],

    # Internal navigation URL patterns (used alongside label and context)
    "nav_url_patterns": [
        r"^#?$",
        r"^javascript:",
        r"(?:^|/)index\.html?$",
        r"(?:^|/)about(?:_us|-us)?\.html?$",
        r"(?:^|/)contact(?:_us|-us)?\.html?$",
        r"(?:^|/)cat\w*\.php(?:\?.*)?$",
        r"(?:^|/)courses\w*\.php(?:\?.*)?$",
        r"(?:^|/)cathuloc\.php(?:\?.*)?$",
        r"(?:^|/)modules\w*\.php(?:\?.*)?$",
        r"^erp/?$",
    ],

    # File extensions that represent downloadable/useful documents — ALWAYS PRESERVE
    "preserve_url_extensions": [
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".zip",
        ".rar",
    ],

    # Keywords in label or URL indicating useful resources/forms — ALWAYS PRESERVE
    "preserve_keywords": [
        "apply",
        "application",
        "register",
        "registration",
        "form",
        "enroll",
        "brochure",
        "guideline",
        "guide",
        "download",
        "material",
        "syllabus",
        "announcement",
        "opportunity",
        "scholarship",
        "docs.google.com/forms",
        "forms.office.com",
        "forms.gle",
        "التقديم",
        "استمارة",
        "إجراءات",
        "الالتحاق",
        "تسجيل",
    ],
}

# ---------------------------------------------------------------------------
# 11. Exact duplicate section removal (within a single file only)
# ---------------------------------------------------------------------------
DUPLICATE_SECTIONS_CONFIG = {
    # Remove exact duplicate heading+body subtrees within the same Track/scope.
    "deduplicate_headings": True,

    # Remove exact duplicate multi-sentence prose paragraphs within the same
    # section body (e.g. duplicated vendor paragraphs in international_academies.md).
    "deduplicate_intra_section_paragraphs": True,

    # Minimum normalized character length for intra-section paragraph dedup.
    "min_paragraph_chars": 80,

    # Preserve identical sections when they appear under different Track/Location
    # headings (Strict Duplicate Removal Rule 2).
    "preserve_across_different_tracks": True,

    # Normalize line wraps within prose paragraphs when comparing for exactness.
    "normalize_prose_linewraps": True,
}

# ---------------------------------------------------------------------------
# 12. Status emoji line removal
#     Removes transient "Status: 🔴/🟢" badge lines from track/course blocks.
#     Registration open/closed status changes constantly and is not stable
#     knowledge for the RAG knowledge base.
# ---------------------------------------------------------------------------
STATUS_EMOJI_CONFIG = {
    # Emoji characters used as status badges in Track/Course headings
    "status_emojis": ["🔴", "🟢"],

    # Full line patterns to remove (regex, case-insensitive, MULTILINE).
    # Only lines explicitly formatted as "- **Status:** <emoji> ..." are removed.
    "status_line_patterns": [
        r"^-\s+\*\*Status:\*\*\s*[🔴🟢].*$",
        r"^\*\s+\*\*Status:\*\*\s*[🔴🟢].*$",
        r"^>\s*\*\*Status:\*\*\s*[🔴🟢].*$",
    ],

    # If True, the entire status line is removed.
    # If False, only the emoji character is stripped (status text preserved).
    "remove_full_line": True,
}

# ---------------------------------------------------------------------------
# 8. File handling
# ---------------------------------------------------------------------------
FILE_CONFIG = {
    # Encoding used when writing processed files.
    "output_encoding": "utf-8",

    # Glob pattern for input files inside raw/.
    "input_glob": "**/*.md",

    # Extensions to process.
    "extensions": [".md"],
}
