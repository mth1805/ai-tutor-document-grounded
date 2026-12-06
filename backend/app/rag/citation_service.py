"""Citation extraction, verification, and transformation service."""
import re
import uuid
from typing import List, Dict, Any, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse, urlunparse
from pydantic import BaseModel, Field

from app.rag.prompt_builder import SourceEvidence

_AUTHORITATIVE_DOMAIN_SUFFIXES: Tuple[str, ...] = (
    ".edu",
    ".gov",
    ".ac.uk",
    ".edu.vn",
    ".gov.vn",
)
_AUTHORITATIVE_EXACT_DOMAINS: frozenset[str] = frozenset({
    "arxiv.org",
    "pytorch.org",
    "tensorflow.org",
    "scikit-learn.org",
    "numpy.org",
    "scipy.org",
    "docs.python.org",
    "developer.mozilla.org",
    "wikipedia.org",
    "en.wikipedia.org",
    "vi.wikipedia.org",
    "stanford.edu",
    "cs231n.github.io",
    "d2l.ai",
    "huggingface.co",
    "nature.com",
    "ieee.org",
    "acm.org",
    "mit.edu",
})
_UNSAFE_URL_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f\s]")


def sanitize_web_url(url: Any) -> Optional[str]:
    """Validate and return a safe absolute http(s) URL, or None if unsafe/malformed."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned or len(cleaned) > 2000 or _UNSAFE_URL_CONTROL_RE.search(cleaned):
        return None
    try:
        parsed = urlparse(cleaned)
    except Exception:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return None
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname or "." not in hostname and hostname != "localhost":
        return None
    # Reject credentials embedded in URLs (user:pass@host)
    if parsed.username is not None or parsed.password is not None:
        return None
    return cleaned


def _normalized_web_url_key(url: str) -> str:
    """Canonical deduplication key for http(s) URLs (drops fragment & trailing slash)."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or ""
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


def _is_authoritative_domain(domain: str) -> bool:
    d = (domain or "").strip().lower().removeprefix("www.")
    if not d:
        return False
    if d in _AUTHORITATIVE_EXACT_DOMAINS:
        return True
    return any(d.endswith(suffix) for suffix in _AUTHORITATIVE_DOMAIN_SUFFIXES)


def sanitize_web_sources(
    results: Sequence[Any],
    *,
    max_sources: Optional[int] = None,
    rank_authoritative: bool = False,
) -> List[Dict[str, Any]]:
    """Filter unsafe URLs, deduplicate, optionally prefer authoritative sources, and assign stable IDs."""
    candidates: List[Tuple[float, int, Dict[str, Any]]] = []
    seen_keys: Set[str] = set()

    for original_idx, item in enumerate(results):
        if isinstance(item, dict):
            raw_url = item.get("url")
            raw_title = item.get("title")
            raw_snippet = item.get("snippet") if item.get("snippet") is not None else item.get("content")
            raw_score = item.get("score")
        else:
            raw_url = getattr(item, "url", None)
            raw_title = getattr(item, "title", None)
            raw_snippet = getattr(item, "snippet", None)
            if raw_snippet is None:
                raw_snippet = getattr(item, "content", None)
            raw_score = getattr(item, "score", None)

        safe_url = sanitize_web_url(raw_url)
        if not safe_url:
            continue
        dedupe_key = _normalized_web_url_key(safe_url)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        citation = WebCitation.from_raw({
            "title": str(raw_title or "")[:300],
            "url": safe_url,
            "snippet": str(raw_snippet or "")[:1000],
        })
        base_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.0
        auth_boost = 0.05 if (rank_authoritative and _is_authoritative_domain(citation.domain)) else 0.0
        candidates.append((base_score + auth_boost, original_idx, citation.to_dict()))

    if rank_authoritative and len(candidates) > 1:
        candidates.sort(key=lambda entry: (-entry[0], entry[1]))

    if max_sources is not None:
        candidates = candidates[: max(0, max_sources)]

    ordered: List[Dict[str, Any]] = []
    for idx, (_, _, payload) in enumerate(candidates, start=1):
        payload["source_id"] = f"web_{idx}"
        ordered.append(payload)
    return ordered


class Citation(BaseModel):
    """Structured citation payload anchoring generated claims to real document chunks."""

    document_id: uuid.UUID
    document_name: str
    chunk_id: uuid.UUID
    page_start: int
    page_end: int
    snippet: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": str(self.document_id),
            "document_name": self.document_name,
            "chunk_id": str(self.chunk_id),
            "page_start": self.page_start,
            "page_end": self.page_end,
            "snippet": self.snippet,
        }


class WebCitation(BaseModel):
    """Web source citation emitted when the system falls back to external web search grounding."""

    source_type: str = "web"
    source_id: Optional[str] = None
    title: str
    url: str
    domain: str  # Derived from URL for compact UI display
    snippet: Optional[str] = None

    @classmethod
    def from_raw(cls, raw: Dict[str, Any]) -> "WebCitation":
        """Constructs a WebCitation from a raw {title, url, snippet} dict."""
        url = (raw.get("url") or "").strip()
        try:
            parsed = urlparse(url)
            domain = (parsed.hostname or parsed.netloc or "").removeprefix("www.") or url[:40]
        except Exception:
            domain = url[:40]
        return cls(
            source_id=raw.get("source_id"),
            title=(raw.get("title") or "").strip() or domain,
            url=url,
            domain=domain,
            snippet=(raw.get("snippet") or "").strip()[:300],
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "source_type": self.source_type,
            "title": self.title,
            "url": self.url,
            "domain": self.domain,
            "snippet": self.snippet,
        }
        if self.source_id:
            payload["source_id"] = self.source_id
        return payload


class CitationService:
    """Extracts, validates, and transforms citation markers against verified evidence candidates."""

    SOURCE_PATTERN = re.compile(
        r"\[((?:Source|Doc)\s*[:\-]?\s*\d+(?:\s*,\s*(?:(?:Source|Doc)\s*[:\-]?\s*)?\d+)*)\]",
        re.IGNORECASE,
    )
    SOURCE_INDEX_PATTERN = re.compile(r"(?:Source|Doc)?\s*[:\-]?\s*(\d+)", re.IGNORECASE)
    DOC_PAGE_PATTERN = re.compile(
        r"\[Doc:\s*([^,\]]+),\s*p\.?\s*(\d+)(?:-(\d+))?\]", re.IGNORECASE
    )

    @classmethod
    def extract_and_validate_citations(
        cls,
        text: str,
        sources: List[SourceEvidence],
    ) -> Tuple[List[Citation], str]:
        """Parses citation markers in generated text, validates against evidence sources,

        and optionally normalizes markers to `[Doc: filename, p. X]`.

        Args:
            text: Raw generated output from the LLM.
            sources: Verified SourceEvidence items supplied in the prompt.

        Returns:
            Tuple of (validated_citations_list, normalized_text).
        """
        source_by_index: Dict[int, SourceEvidence] = {s.source_index: s for s in sources}
        source_by_name: Dict[str, SourceEvidence] = {s.document_name.lower(): s for s in sources}

        cited_indices: Set[int] = set()
        matched_citations: List[Citation] = []

        # 1. Parse [Source X] references
        for match in cls.SOURCE_PATTERN.finditer(text):
            try:
                for index_match in cls.SOURCE_INDEX_PATTERN.finditer(match.group(1)):
                    idx = int(index_match.group(1))
                    if idx in source_by_index:
                        cited_indices.add(idx)
            except ValueError:
                continue

        # 2. Parse direct [Doc: filename, p. X] references if the LLM emitted them directly
        for match in cls.DOC_PAGE_PATTERN.finditer(text):
            filename = match.group(1).strip().lower()
            if filename in source_by_name:
                cited_indices.add(source_by_name[filename].source_index)

        # 3. If the model didn't emit explicit tags but the context had top evidence,
        # fallback: if only 1 source was provided, bind to it; otherwise only validate explicit citations.
        if not cited_indices and len(sources) == 1:
            cited_indices.add(sources[0].source_index)

        # 4. Build deduplicated structured citations preserving source order
        for idx in sorted(list(cited_indices)):
            src = source_by_index[idx]
            snippet = src.content[:200].replace("\n", " ").strip()
            citation = Citation(
                document_id=src.document_id,
                document_name=src.document_name,
                chunk_id=src.chunk_id,
                page_start=src.page_start,
                page_end=src.page_end,
                snippet=snippet,
            )
            matched_citations.append(citation)

        # 5. Transform [Source X] in text to readable [Doc: filename, p. X]
        def _replace_source_tag(m: re.Match) -> str:
            doc_markers: List[str] = []
            for index_match in cls.SOURCE_INDEX_PATTERN.finditer(m.group(1)):
                src = source_by_index.get(int(index_match.group(1)))
                if src is None:
                    continue
                page_str = (
                    f"p. {src.page_start}"
                    if src.page_start == src.page_end
                    else f"pp. {src.page_start}-{src.page_end}"
                )
                doc_markers.append(f"[Doc: {src.document_name}, {page_str}]")
            return " ".join(doc_markers)

        normalized_text = cls.SOURCE_PATTERN.sub(_replace_source_tag, text)

        # Clean up any duplicate spacing created by stripped tags
        normalized_text = re.sub(r" +", " ", normalized_text)

        return matched_citations, normalized_text
