"""Source URL validation, SSRF protection, conservative normalization, and integrity guards."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlparse, urlunparse

# Tracking query parameters stripped ONLY from the internal normalized URL used for deduplication.
# The original source_url is always preserved verbatim.
_TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "ref",
        "ref_src",
        "ref_url",
        "mc_cid",
        "mc_eid",
        "trk",
        "trkinfo",
        "originalsubdomain",
    }
)

# Search-engine / aggregator results pages that must NOT be presented as an original post URL.
_SEARCH_RESULT_HOSTS_PATHS: tuple[tuple[str, str], ...] = (
    ("google.", "/search"),
    ("bing.com", "/search"),
    ("duckduckgo.com", "/"),
    ("search.yahoo.com", "/search"),
    ("linkedin.com", "/search/"),
    ("reddit.com", "/search"),
    ("facebook.com", "/search/"),
    ("youtube.com", "/results"),
    ("tavily.com", "/search"),
    ("api.tavily.com", "/"),
)

_PLATFORM_MAP: tuple[tuple[str, str], ...] = (
    ("linkedin.com", "LinkedIn"),
    ("lnkd.in", "LinkedIn"),
    ("glassdoor.com", "Glassdoor"),
    ("glassdoor.co.uk", "Glassdoor"),
    ("reddit.com", "Reddit"),
    ("redd.it", "Reddit"),
    ("facebook.com", "Facebook"),
    ("fb.com", "Facebook"),
    ("medium.com", "Medium"),
    ("quora.com", "Quora"),
    ("youtube.com", "YouTube"),
    ("youtu.be", "YouTube"),
    ("github.com", "GitHub"),
    ("stackoverflow.com", "Stack Overflow"),
    ("stackexchange.com", "Stack Exchange"),
    ("wuzzuf.net", "Wuzzuf"),
    ("indeed.com", "Indeed"),
    ("x.com", "X"),
    ("twitter.com", "X"),
    ("t.me", "Telegram"),
    ("nti.sci.eg", "NTI Official"),
)

_INTERNAL_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".intranet",
    ".corp",
    ".home.arpa",
    ".lan",
)

_INTERNAL_EXACT_HOSTS = frozenset(
    {
        "localhost",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
    }
)

_URL_WHITESPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")


def _is_non_public_ip(host: str) -> bool:
    """Return True if ``host`` is an IP literal in a non-public/internal range."""
    cleaned = host.strip("[]")
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return False

    # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:127.0.0.1).
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def validate_public_url(url: str | None) -> bool:
    """Return True iff ``url`` is a well-formed public HTTP or HTTPS URL.

    Rejects:
    - Non-HTTP/HTTPS schemes (file, ftp, javascript, data, etc.)
    - Embedded userinfo credentials (``user:pass@host``)
    - Private/loopback/link-local/multicast/reserved/unspecified IPv4 & IPv6 literals
    - IPv4-mapped IPv6 private/loopback literals
    - ``localhost`` aliases, single-label hostnames, and internal host suffixes
    """
    if not url or not isinstance(url, str):
        return False
    candidate = url.strip()
    if not candidate or _URL_WHITESPACE_RE.search(candidate):
        return False
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return False

    if parsed.scheme.lower() not in ("http", "https"):
        return False
    if parsed.username is not None or parsed.password is not None:
        return False

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in _INTERNAL_EXACT_HOSTS:
        return False
    if any(host.endswith(suffix) for suffix in _INTERNAL_HOST_SUFFIXES):
        return False

    # Block IP literals that are non-public (including decimal/hex? ipaddress handles dotted & IPv6).
    if _is_non_public_ip(host):
        return False

    # Block numeric-only integer IP tricks (e.g., http://2130706433/ or http://0x7f000001/).
    if re.fullmatch(r"\d+", host) or re.fullmatch(r"0x[0-9a-f]+", host):
        return False

    # Must look like a public domain name (or valid public IPv6 which passed _is_non_public_ip).
    if ":" not in host and "." not in host:
        return False

    # Validate explicit port range if present.
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False

    return True


def is_search_result_url(url: str | None) -> bool:
    """Return True if ``url`` appears to be a search-results listing rather than an original post."""
    if not validate_public_url(url):
        return False
    assert url is not None
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    query = (parsed.query or "").lower()

    for host_fragment, path_prefix in _SEARCH_RESULT_HOSTS_PATHS:
        if host_fragment in host:
            if path_prefix == "/" and ("q=" in query or "query=" in query):
                return True
            if path_prefix != "/" and path.startswith(path_prefix):
                return True
    if path.rstrip("/") in ("/search", "/results") and ("q=" in query or "query=" in query or "search_query=" in query):
        return True
    return False


def extract_domain(url: str) -> str:
    """Extract normalized lowercase domain without leading ``www.``."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def detect_platform(url: str) -> str:
    """Identify the human-readable platform name from a source URL."""
    domain = extract_domain(url)
    for host_suffix, label in _PLATFORM_MAP:
        if domain == host_suffix or domain.endswith("." + host_suffix):
            return label
    return domain or "Web"


def normalize_url(url: str) -> str:
    """Build a conservatively canonicalized URL strictly for internal matching/deduplication.

    Does NOT alter the original ``source_url`` saved for attribution and user links.
    - Lowercases scheme and host, removes leading ``www.``.
    - Removes default ports (``:80`` for HTTP, ``:443`` for HTTPS).
    - Canonicalizes safe percent-encoding in paths (e.g. ``%7E`` -> ``~``) while keeping reserved chars encoded.
    - Strips trailing slash except for root ``/``.
    - Strips known tracking query params only; preserves all meaningful query params sorted by key/value.
    - Drops fragment.
    """
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]

    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    else:
        netloc = f"[{host}]" if ":" in host else host

    # Conservative path decoding/re-encoding: preserves path structure while unifying encoding variants.
    raw_path = parsed.path or "/"
    decoded_path = unquote(raw_path)
    path = quote(decoded_path, safe="/:@!$&'()*+,;=-._~")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def urls_match(url_a: str | None, url_b: str | None) -> bool:
    """Return True if two valid public URLs normalize to the same resource."""
    if not validate_public_url(url_a) or not validate_public_url(url_b):
        return False
    assert url_a is not None and url_b is not None
    return normalize_url(url_a) == normalize_url(url_b)


def url_belongs_to_expected_domain(candidate_url: str, allowed_urls: set[str]) -> bool:
    """Ensure a URL returned or cited by an extractor matches an actual discovered search URL."""
    if not validate_public_url(candidate_url):
        return False
    norm_candidate = normalize_url(candidate_url)
    return any(normalize_url(u) == norm_candidate for u in allowed_urls if validate_public_url(u))
