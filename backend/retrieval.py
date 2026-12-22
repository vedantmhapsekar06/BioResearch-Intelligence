"""Literature retrieval and document processing.

* PubMed (NCBI E-utilities) and Europe PMC REST API for metadata + abstracts.
* Europe PMC full-text XML (open-access subset) for full text.
* PyMuPDF for PDF full text when only a PDF is available.
* Deduplication across sources (PMID / PMCID / DOI / normalised title).
* Relevance ranking: Sentence-Transformers embeddings in a FAISS index, blended
  with keyword coverage.

Everything here is deterministic (no LLM). Agents call into this module.
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Optional

import httpx
import numpy as np

from .schemas import Passage, Publication

log = logging.getLogger("bioresearch.retrieval")

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT / "data" / "cache"))
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "")
USER_AGENT = "BioResearch-Intelligence/1.0 (research prototype)"


# --------------------------------------------------------------------------- #
# HTTP with rate limiting, retries and on-disk cache
# --------------------------------------------------------------------------- #
class RateLimitedClient:
    """httpx wrapper enforcing a per-host minimum interval (NCBI: 3 req/s)."""

    def __init__(self, use_cache: bool = True, timeout: float = 60.0):
        self.use_cache = use_cache and os.getenv("DISABLE_CACHE", "0") != "1"
        self._client = httpx.Client(timeout=timeout, headers={"User-Agent": USER_AGENT},
                                    follow_redirects=True)
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._intervals = {"eutils.ncbi.nlm.nih.gov": 0.11 if NCBI_API_KEY else 0.35,
                           "www.ebi.ac.uk": 0.12}

    def _wait(self, host: str) -> None:
        with self._lock:
            gap = self._intervals.get(host, 0.1)
            delta = time.monotonic() - self._last.get(host, 0.0)
            if delta < gap:
                time.sleep(gap - delta)
            self._last[host] = time.monotonic()

    def get(self, url: str, params: Optional[dict] = None, binary: bool = False,
            retries: int = 3) -> Optional[bytes | str]:
        key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
        path = CACHE_DIR / f"{key}.{'bin' if binary else 'txt'}"
        if self.use_cache and path.exists():
            return path.read_bytes() if binary else path.read_text(encoding="utf-8")
        host = httpx.URL(url).host
        for attempt in range(retries):
            self._wait(host)
            try:
                r = self._client.get(url, params=params)
                if r.status_code == 404:
                    return None
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                data = r.content if binary else r.text
                if self.use_cache:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data) if binary else path.write_text(data, encoding="utf-8")
                return data
            except (httpx.HTTPError, httpx.TimeoutException) as exc:
                log.warning("GET %s failed (attempt %d): %s", url, attempt + 1, exc)
                time.sleep(1.5 * (attempt + 1))
        return None


_http: Optional[RateLimitedClient] = None


def http() -> RateLimitedClient:
    global _http
    if _http is None:
        _http = RateLimitedClient()
    return _http


# --------------------------------------------------------------------------- #
# Text utilities
# --------------------------------------------------------------------------- #
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_WS = re.compile(r"\s+")


# Real markup only (<i>, </sup>, <p class="x">). A bare "<" is a comparison sign: "P < .05 ... P > .15"
# must survive, otherwise everything between the two signs is lost.
_TAG = re.compile(r"""</?[A-Za-z][\w:-]*(?:\s+[\w:-]+\s*=\s*(?:"[^"]*"|'[^']*'))*\s*/?>""")
_THIN_THOUSANDS = re.compile("(?<=\\d)[\u2009\u202f\u00a0](?=\\d{3}(?!\\d))")  # "1 795" with a thin space


def clean(text: Optional[str]) -> str:
    text = html.unescape(_TAG.sub(" ", text or ""))
    return _WS.sub(" ", _THIN_THOUSANDS.sub("", text)).strip()


def split_sentences(text: str) -> list[str]:
    # protect common abbreviations that would otherwise break sentences
    protected = re.sub(r"\b(e\.g|i\.e|et al|vs|Fig|approx|ca)\.", lambda m: m.group(0).replace(".", "§"), text)
    out: list[str] = []
    for s in (x.replace("§", ".").strip() for x in _SENT_SPLIT.split(protected)):
        if not s:
            continue
        if out and (len(s) <= 15 or len(out[-1]) <= 15):  # keep short fragments ("N = 412.") with a neighbour
            out[-1] += " " + s
        else:
            out.append(s)
    return out


def chunk_paragraph(text: str, location: str, max_chars: int = 420) -> list[Passage]:
    """Group sentences of one paragraph into passages of <= max_chars."""
    out, buf = [], ""
    for s in split_sentences(text):
        if buf and len(buf) + len(s) > max_chars:
            out.append(Passage(text=buf.strip(), location=location))
            buf = ""
        buf += " " + s
    if buf.strip():
        out.append(Passage(text=buf.strip(), location=location))
    return out


def normalise_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())[:120]


# --------------------------------------------------------------------------- #
# PubMed
# --------------------------------------------------------------------------- #
def _eutils_params(**kw) -> dict:
    p = {"tool": "bioresearch-intelligence", **kw}
    if NCBI_API_KEY:
        p["api_key"] = NCBI_API_KEY
    if CONTACT_EMAIL:
        p["email"] = CONTACT_EMAIL
    return p


def pubmed_search(query: str, retmax: int = 20) -> list[str]:
    raw = http().get(f"{EUTILS}/esearch.fcgi",
                     _eutils_params(db="pubmed", term=query, retmax=retmax, sort="relevance",
                                    retmode="json"))
    if not raw:
        return []
    try:
        return json.loads(raw)["esearchresult"].get("idlist", [])
    except (KeyError, json.JSONDecodeError):
        return []


def pubmed_fetch(pmids: list[str]) -> list[Publication]:
    if not pmids:
        return []
    raw = http().get(f"{EUTILS}/efetch.fcgi",
                     _eutils_params(db="pubmed", id=",".join(pmids), retmode="xml"))
    if not raw:
        return []
    return parse_pubmed_xml(raw)


def parse_pubmed_xml(raw: str) -> list[Publication]:
    pubs = []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        log.error("Unparseable PubMed XML")
        return []
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        title = clean("".join(art.find(".//ArticleTitle").itertext())) if art.find(".//ArticleTitle") is not None else ""
        sections, passages = [], []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label") or ab.get("NlmCategory") or ""
            text = clean("".join(ab.itertext()))
            if not text:
                continue
            sections.append(f"{label}: {text}" if label else text)
            loc = f"Abstract: {label.title()}" if label else "Abstract"
            passages += [Passage(text=s, location=loc) for s in split_sentences(text)]
        authors = []
        for a in art.findall(".//AuthorList/Author"):
            last, ini = a.findtext("LastName"), a.findtext("Initials")
            if last:
                authors.append(f"{last} {ini or ''}".strip())
            elif a.findtext("CollectiveName"):
                authors.append(a.findtext("CollectiveName"))
        year = art.findtext(".//JournalIssue/PubDate/Year") or \
            (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
        ids = {i.get("IdType"): i.text for i in art.findall(".//PubmedData/ArticleIdList/ArticleId")}
        pubs.append(Publication(
            id=f"PMID:{pmid}", title=title, authors=authors,
            year=int(year) if year and year.isdigit() else None,
            journal=art.findtext(".//Journal/Title"),
            pmid=pmid, pmcid=ids.get("pmc"), doi=ids.get("doi"),
            abstract="\n".join(sections) or None,
            mesh_species=[d.text for d in art.findall(".//MeshHeadingList/MeshHeading/DescriptorName")
                          if d.text in ("Humans", "Animals")],
            publication_types=[p.text for p in art.findall(".//PublicationTypeList/PublicationType") if p.text],
            source_db=["pubmed"], url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            passages=passages,
        ))
    return pubs


# --------------------------------------------------------------------------- #
# Europe PMC
# --------------------------------------------------------------------------- #
def europepmc_search(query: str, page_size: int = 20) -> list[Publication]:
    raw = http().get(f"{EUROPEPMC}/search",
                     # relevance is the default order; sending sort=RELEVANCE makes the API answer 503
                     {"query": query, "format": "json", "resultType": "core", "pageSize": page_size})
    if not raw:
        return []
    try:
        results = json.loads(raw)["resultList"]["result"]
    except (KeyError, json.JSONDecodeError):
        return []
    pubs = []
    for r in results:
        if r.get("source") not in ("MED", "PMC"):
            continue  # skip preprints/patents for scientific reliability
        abstract = r.get("abstractText")
        passages = []
        if abstract:
            # Europe PMC marks structured abstracts with <h4>LABEL</h4>
            parts = re.split(r"<h4>(.*?)</h4>", abstract)
            if len(parts) > 1:
                passages = [Passage(text=s, location="Abstract") for s in split_sentences(clean(parts[0]))]
                for label, body in zip(parts[1::2], parts[2::2]):
                    passages += [Passage(text=s, location=f"Abstract: {label.title()}")
                                 for s in split_sentences(clean(body))]
            else:
                passages = [Passage(text=s, location="Abstract") for s in split_sentences(clean(abstract))]
            abstract = clean(re.sub(r"<h4>(.*?)</h4>", r"\n\1: ", abstract))
        pmid = r.get("pmid")
        pmcid = r.get("pmcid")
        authors = [a.get("fullName") for a in r.get("authorList", {}).get("author", []) if a.get("fullName")]
        ptypes = r.get("pubTypeList", {}).get("pubType", [])
        pubs.append(Publication(
            id=f"PMID:{pmid}" if pmid else f"PMC:{pmcid}" if pmcid else f"EPMC:{r.get('id')}",
            title=clean(r.get("title")), authors=authors,
            year=int(r["pubYear"]) if str(r.get("pubYear", "")).isdigit() else None,
            journal=(r.get("journalInfo") or {}).get("journal", {}).get("title"),
            pmid=pmid, pmcid=pmcid, doi=r.get("doi"), abstract=abstract or None,
            publication_types=ptypes if isinstance(ptypes, list) else [ptypes],
            full_text_available=r.get("isOpenAccess") == "Y" and bool(pmcid),
            source_db=["europepmc"],
            url=f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}",
            passages=passages,
        ))
    return pubs


def fetch_full_text(pub: Publication) -> list[Passage]:
    """Europe PMC JATS XML for open-access papers; PDF via PyMuPDF as fallback."""
    if not pub.pmcid:
        return []
    raw = http().get(f"{EUROPEPMC}/{pub.pmcid}/fullTextXML")
    if raw:
        passages = parse_jats(raw)
        if passages:
            return passages
    pdf = http().get(f"https://europepmc.org/articles/{pub.pmcid}?pdf=render", binary=True)
    if pdf and pdf[:4] == b"%PDF":
        return pdf_passages(pdf)
    return []


def parse_jats(raw: str) -> list[Passage]:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []
    body = root.find(".//body")
    if body is None:
        return []
    passages: list[Passage] = []

    def walk(sec, heading: str):
        title = clean("".join(sec.find("title").itertext())) if sec.find("title") is not None else ""
        heading = f"{heading} > {title}" if heading and title else (title or heading)
        n = 0
        for child in sec:
            if child.tag == "p":
                n += 1
                text = clean("".join(child.itertext()))
                passages.extend(chunk_paragraph(text, f"Full text: {heading or 'Body'} ¶{n}"))
            elif child.tag == "sec":
                walk(child, heading)

    walk(body, "")
    return passages


def pdf_passages(pdf_bytes: bytes) -> list[Passage]:
    """Extract paragraph passages from a PDF with PyMuPDF (page-level locations)."""
    import fitz  # PyMuPDF

    out: list[Passage] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for pno, page in enumerate(doc, start=1):
            for b, block in enumerate(page.get_text("blocks"), start=1):
                text = clean(block[4])
                if len(text) > 80:
                    out.extend(chunk_paragraph(text, f"Full text (PDF): page {pno}, block {b}"))
    return out


# --------------------------------------------------------------------------- #
# Merge / deduplicate
# --------------------------------------------------------------------------- #
def deduplicate(pubs: Iterable[Publication]) -> list[Publication]:
    """Merge records describing the same paper; prefer PubMed metadata,
    keep the union of sources, and the richest abstract/passages."""
    merged: list[Publication] = []
    index: dict[str, int] = {}
    for p in pubs:
        keys = [k for k in (p.pmid and f"pmid:{p.pmid}", p.pmcid and f"pmc:{p.pmcid.upper()}",
                            p.doi and f"doi:{p.doi.lower()}",
                            p.title and f"t:{normalise_title(p.title)}") if k]
        hit = next((index[k] for k in keys if k in index), None)
        if hit is None:
            index.update({k: len(merged) for k in keys})
            merged.append(p.model_copy(deep=True))
            continue
        m = merged[hit]
        for field in ("pmid", "pmcid", "doi", "journal", "year"):
            if not getattr(m, field) and getattr(p, field):
                setattr(m, field, getattr(p, field))
        if p.abstract and len(p.abstract) > len(m.abstract or ""):
            m.abstract, m.passages = p.abstract, p.passages
        m.full_text_available = m.full_text_available or p.full_text_available
        m.source_db = sorted(set(m.source_db) | set(p.source_db))
        m.publication_types = sorted(set(m.publication_types) | set(p.publication_types))
        m.mesh_species = sorted(set(m.mesh_species) | set(p.mesh_species))
        if m.pmid:
            m.id = f"PMID:{m.pmid}"
        index.update({k: hit for k in keys})
    return merged


# --------------------------------------------------------------------------- #
# Embeddings + FAISS
# --------------------------------------------------------------------------- #
class Embedder:
    """Lazy singleton around a Sentence-Transformers model."""

    _model = None
    _lock = threading.Lock()
    name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    @classmethod
    def encode(cls, texts: list[str]) -> np.ndarray:
        with cls._lock:
            if cls._model is None:
                from sentence_transformers import SentenceTransformer
                device = os.getenv("EMBEDDING_DEVICE", "cpu")
                try:  # use the local copy if present: avoids slow Hub metadata calls
                    cls._model = SentenceTransformer(cls.name, device=device, local_files_only=True)
                except Exception:  # noqa: BLE001 - first run: download from the Hub
                    cls._model = SentenceTransformer(cls.name, device=device)
        vecs = cls._model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


class PassageIndex:
    """FAISS inner-product index over normalised embeddings (= cosine)."""

    def __init__(self, passages: list[Passage], tags: Optional[list[str]] = None):
        import faiss

        self.passages = passages
        self.tags = tags or [""] * len(passages)
        self.index = faiss.IndexFlatIP(384 if not passages else Embedder.encode(["x"]).shape[1])
        if passages:
            self.index.add(Embedder.encode([p.text for p in passages]))

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, str, float]]:
        if not self.passages:
            return []
        scores, ids = self.index.search(Embedder.encode([query]), min(k, len(self.passages)))
        return [(self.passages[i], self.tags[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


_STOP = set("the of and in to a is for on with by as at an or from that this are be was were "
            "what how does do is between role relationship effect effects disease alzheimer "
            "alzheimer's ad patients".split())


def query_terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if t not in _STOP and len(t) > 2]


def rank_publications(question: str, pubs: list[Publication], keywords: list[str]) -> list[Publication]:
    """Relevance = mean of (0.7 * cosine(question, title+abstract) + 0.3 * keyword coverage)
    and cosine(question, title). The title states a paper's main topic, whereas a long abstract
    can mention the question's terms in passing.

    Papers without an abstract are penalised (they cannot be verified)."""
    if not pubs:
        return []
    import faiss

    docs = [f"{p.title}. {p.abstract or ''}"[:2000] for p in pubs]
    mat = Embedder.encode(docs)
    idx = faiss.IndexFlatIP(mat.shape[1])
    idx.add(mat)
    qvec = Embedder.encode([question])
    sims, order = idx.search(qvec, len(pubs))
    title_sims = Embedder.encode([p.title for p in pubs]) @ qvec[0]
    sim_by_doc = {int(i): float(s) for s, i in zip(sims[0], order[0])}
    terms = sorted(set(query_terms(" ".join(keywords) + " " + question)))
    for i, p in enumerate(pubs):
        hay = docs[i].lower()
        matched = [t for t in terms if t in hay]
        coverage = len(matched) / max(len(terms), 1)
        score = 0.5 * (0.7 * sim_by_doc.get(i, 0.0) + 0.3 * coverage) + 0.5 * float(title_sims[i])
        if not p.abstract:
            score *= 0.5
        p.relevance_score = round(score, 4)
        p.matched_terms = matched
    return sorted(pubs, key=lambda p: p.relevance_score, reverse=True)


def is_retracted(pub: Publication) -> bool:
    """Retracted papers and the notices that retract them."""
    types = " | ".join(pub.publication_types).lower()
    return "retracted publication" in types or "retraction of publication" in types or \
        bool(re.match(r"\W*(retracted|retraction)\b\s*(article|note|notice)?\s*:", pub.title, re.I))


def drop_retracted(pubs: list[Publication]) -> tuple[list[Publication], list[str]]:
    bad = [p for p in pubs if is_retracted(p)]
    if not bad:
        return pubs, []
    return [p for p in pubs if not is_retracted(p)], \
        [f"Excluded {len(bad)} retracted publication(s): {', '.join(p.id for p in bad)}."]


# Relevance-sorted searches are dominated by reviews, so trials and other original studies get
# their own searches. Titles are matched too: not every trial carries the PubMed trial type.
_TRIALS = ('(randomized controlled trial[pt] OR clinical trial[pt] OR "randomized clinical trial"[ti] '
           'OR "randomized controlled trial"[ti])')
_NOT_ORIGINAL = "(review[pt] OR systematic review[pt] OR meta-analysis[pt] OR editorial[pt] OR comment[pt] OR letter[pt])"


def search_with_primary_studies(query: str, per_source: int = 25) -> tuple[list[Publication], list[str]]:
    """search_literature plus PubMed searches restricted to trials and to original studies."""
    pubs, warnings = search_literature(query, per_source)
    base = f"({query}) AND hasabstract[text]"
    ids = pubmed_search(f"{base} AND {_TRIALS}", per_source) + \
        pubmed_search(f"{base} NOT {_NOT_ORIGINAL}", per_source)
    known = {p.pmid for p in pubs}
    extra, w = drop_retracted(pubmed_fetch([i for i in dict.fromkeys(ids) if i not in known]))
    return deduplicate(pubs + extra), warnings + w


def search_literature(query: str, per_source: int = 15) -> tuple[list[Publication], list[str]]:
    """Query PubMed and Europe PMC; returns deduplicated, non-retracted pubs and warnings."""
    warnings = []
    pm = pubmed_fetch(pubmed_search(f"({query}) AND hasabstract[text]", per_source))
    if not pm:
        warnings.append("PubMed returned no results (or was unreachable) for this query.")
    ep = europepmc_search(f"({query}) AND HAS_ABSTRACT:y", per_source)
    if not ep:
        warnings.append("Europe PMC returned no results (or was unreachable) for this query.")
    raw_total = len(pm) + len(ep)
    pubs, w = drop_retracted(deduplicate(pm + ep))  # after merging: either source may carry the flag
    warnings += w
    log.info("search '%s': %d raw -> %d unique", query, raw_total, len(pubs))
    return pubs, warnings


def attach_full_text(pub: Publication) -> Publication:
    """Try to retrieve open-access full text; flags inaccessible papers."""
    if not pub.pmcid:
        return pub
    passages = fetch_full_text(pub)
    if passages:
        abstract_passages = [p for p in pub.passages if p.location.startswith("Abstract")]
        pub.passages = abstract_passages + passages
        pub.full_text_available = True
        pub.full_text_retrieved = True
    return pub
