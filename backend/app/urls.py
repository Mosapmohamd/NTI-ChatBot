"""One host rule for every place that decides whether a URL is an official NTI page."""

from urllib.parse import urlparse


def host_of(url: str) -> str:
    """The host of an http(s) URL (urlparse lower-cases it), or "" for anything else (other scheme, no host,
    unparsable). Userinfo and port are ignored: `https://nti.sci.eg@evil.example/` is evil.example."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
    except ValueError:
        return ""
    return host if parsed.scheme in ("http", "https") else ""


def host_allowed(url: str, domain: str) -> bool:
    """True when the URL's host is exactly `domain` or `www.` + `domain` (http or https)."""
    domain = domain.lower()
    return host_of(url) in (domain, f"www.{domain}")
