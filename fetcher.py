"""Fetch arXiv metadata and source text, preferring LaTeX over PDF extraction."""

import gzip
import io
import re
import tarfile
import xml.etree.ElementTree as element_tree
from typing import Any

import requests


ARXIV_API_URL = "https://export.arxiv.org/api/query?id_list={paper_id}"
ARXIV_SOURCE_URL = "https://arxiv.org/e-print/{paper_id}"
ARXIV_PDF_URL = "https://arxiv.org/pdf/{paper_id}.pdf"
REQUEST_TIMEOUT_SECONDS = 45
MAX_SOURCE_CHARS = 220_000
REQUEST_HEADERS = {"User-Agent": "Replicator/0.1 (educational reproduction tool)"}

MODERN_ID_RE = re.compile(r"(?P<id>\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE)
LEGACY_ID_RE = re.compile(r"(?P<id>[a-z\-]+(?:\.[a-z\-]+)?/\d{7}(?:v\d+)?)", re.IGNORECASE)


def extract_arxiv_id(value: str) -> str:
    """Return an arXiv identifier from a bare ID or an arxiv.org URL."""
    candidate = value.strip()
    for pattern in (MODERN_ID_RE, LEGACY_ID_RE):
        match = pattern.search(candidate)
        if match:
            return match.group("id")
    raise ValueError(f"Could not find an arXiv identifier in {value!r}.")


def fetch_metadata(paper_id: str) -> dict[str, str]:
    """Fetch title and abstract from the arXiv Atom API.

    The Atom feed's first ``title`` is always the feed title.  The paper title is
    the second one, so it is deliberately selected by position rather than by a
    broad XML search.
    """
    response = requests.get(
        ARXIV_API_URL.format(paper_id=paper_id),
        timeout=REQUEST_TIMEOUT_SECONDS,
        headers=REQUEST_HEADERS,
    )
    response.raise_for_status()

    root = element_tree.fromstring(response.content)
    namespace = "{http://www.w3.org/2005/Atom}"
    titles = list(root.iter(f"{namespace}title"))
    if len(titles) < 2:
        raise RuntimeError(f"arXiv metadata did not include a paper title for {paper_id}.")

    entry = root.find(f"{namespace}entry")
    if entry is None:
        raise RuntimeError(f"arXiv metadata did not include an entry for {paper_id}.")
    summary = entry.findtext(f"{namespace}summary", default="")
    return {
        "id": paper_id,
        "title": normalize_whitespace(titles[1].text or ""),
        "abstract": normalize_whitespace(summary),
    }


def fetch_latex_source(paper_id: str) -> str:
    """Download an e-print and decode a tarball, gzipped .tex file, or plain TeX."""
    response = requests.get(
        ARXIV_SOURCE_URL.format(paper_id=paper_id),
        timeout=REQUEST_TIMEOUT_SECONDS,
        headers=REQUEST_HEADERS,
    )
    response.raise_for_status()
    payload = response.content

    source = read_tex_archive(payload)
    if not source:
        source = read_gzipped_tex(payload)
    if not source:
        decoded = decode_text(payload)
        if "\\documentclass" in decoded or "\\begin{document}" in decoded:
            source = decoded
    if not source:
        raise RuntimeError("The arXiv e-print was not a readable LaTeX source archive.")
    return source[:MAX_SOURCE_CHARS]


def fetch_pdf_text(paper_id: str) -> str:
    """Download the PDF and extract its text only when LaTeX source is unavailable."""
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for PDF fallback extraction.") from exc

    response = requests.get(
        ARXIV_PDF_URL.format(paper_id=paper_id),
        timeout=REQUEST_TIMEOUT_SECONDS,
        headers=REQUEST_HEADERS,
    )
    response.raise_for_status()
    document = fitz.open(stream=response.content, filetype="pdf")
    try:
        text = "\n".join(page.get_text("text") for page in document)
    finally:
        document.close()
    if not text.strip():
        raise RuntimeError(f"No extractable text was found in the PDF for {paper_id}.")
    return text[:MAX_SOURCE_CHARS]


def fetch_paper(value: str) -> dict[str, Any]:
    """Fetch a paper with metadata and the best available analysis source."""
    paper_id = extract_arxiv_id(value)
    metadata = fetch_metadata(paper_id)
    try:
        text = fetch_latex_source(paper_id)
        source_kind = "latex"
    except (requests.RequestException, RuntimeError, tarfile.TarError, OSError):
        text = fetch_pdf_text(paper_id)
        source_kind = "pdf"
    return {**metadata, "text": text, "source_kind": source_kind}


def read_tex_archive(payload: bytes) -> str:
    """Read all text .tex members from a tar archive without extracting files."""
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as archive:
            members = [
                member
                for member in archive.getmembers()
                if member.isfile() and member.name.lower().endswith(".tex")
            ]
            members.sort(key=tex_member_priority)
            chunks = []
            for member in members:
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                chunks.append(f"% --- {member.name} ---\n{decode_text(extracted.read())}")
            return "\n\n".join(chunks)
    except (tarfile.TarError, OSError):
        return ""


def tex_member_priority(member: tarfile.TarInfo) -> tuple[int, int, str]:
    """Prefer likely root TeX documents before included chapter files."""
    name = member.name.lower()
    main_document = 0 if name.rsplit("/", 1)[-1] in {"main.tex", "paper.tex"} else 1
    return (main_document, member.size, name)


def read_gzipped_tex(payload: bytes) -> str:
    try:
        decoded = decode_text(gzip.decompress(payload))
    except (OSError, EOFError):
        return ""
    return decoded if "\\" in decoded else ""


def decode_text(payload: bytes) -> str:
    return payload.decode("utf-8", errors="replace")


def normalize_whitespace(value: str) -> str:
    return " ".join(value.split())
