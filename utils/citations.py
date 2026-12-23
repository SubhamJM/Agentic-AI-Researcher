import hashlib
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from graph.schemas import Claim, Evidence, Source


def normalize_url(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""

    parameters = [
        (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in ("fbclid", "gclid")
    ]
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path or "/", urlencode(parameters), ""))


def generate_evidence_id(url: str, text: str) -> str:
    normalized_text = " ".join(text.split())
    return hashlib.sha256(f"{url}\n{normalized_text}".encode()).hexdigest()


def validate_claim(claim: Claim, evidence: dict[str, Evidence], sources: dict[str, Source]) -> bool:
    return bool(claim.text.strip() and claim.evidence_ids) and all(
        evidence_id in evidence and evidence[evidence_id].source_url in sources
        for evidence_id in claim.evidence_ids
    )
