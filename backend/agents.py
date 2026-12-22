"""The three specialised agents.

Each agent has its own prompt, its own input/output schema and its own
deterministic safeguards. They never share an LLM call:

* LiteratureDiscoveryAgent  - query understanding/expansion + search + ranking
* EvidenceExtractionAgent   - one structured-extraction call per paper
* EvidenceVerificationAgent - re-reads the ORIGINAL source independently (own
  passage retrieval, numeric and causal-language checks, own LLM judgement)
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from decimal import ROUND_HALF_UP, Decimal
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Optional, Protocol

from . import retrieval
from .schemas import (NOT_REPORTED, Claim, EvidenceRecord, Passage, Publication, SearchPlan,
                      VerificationChecks, VerificationResult, VerificationStatus)

log = logging.getLogger("bioresearch.agents")


# --------------------------------------------------------------------------- #
# LLM access through LangChain. Provider is chosen by LLM_PROVIDER:
#   groq   (default) - Qwen3.8-27B on Groq's free tier, OpenAI-compatible API
#   gemini           - Google Gemini free tier, OpenAI-compatible endpoint
#   ollama           - fully local open-weight model (no key, no network)
# --------------------------------------------------------------------------- #
PROVIDERS = {
    # tpm/otpm: free-tier tokens-per-minute budgets enforced client-side (0 = no limit)
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "model": "qwen/qwen3.8-27b", "tpm": 8000, "otpm": 1000},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-2.5-flash", "tpm": 0, "otpm": 0},
    "ollama": {"base_url": "http://localhost:11434", "key_env": None, "model": "llama3.2:3b",
               "tpm": 0, "otpm": 0},
}
_THINK = re.compile(r"<think>.*?</think>", re.S)


def provider_config() -> tuple[str, dict, str]:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER '{provider}' (use one of {', '.join(PROVIDERS)})")
    cfg = PROVIDERS[provider]
    return provider, cfg, os.getenv("LLM_MODEL") or cfg["model"]


class JSONLLM(Protocol):
    name: str

    def json(self, system: str, user: str, max_tokens: Optional[int] = None) -> dict: ...

    def text(self, system: str, user: str, max_tokens: Optional[int] = None) -> str: ...


class TokenBudget:
    """Sliding 60-second window over (estimated) total and output tokens.

    Free API tiers reject requests whose *requested* output (max_tokens) would exceed the
    per-minute budget, so we wait before sending instead of burning a retry."""

    def __init__(self, tpm: int, otpm: int):
        self.tpm, self.otpm = tpm, otpm
        self.events: list[tuple[float, int, int]] = []
        self.lock = threading.Lock()

    def acquire(self, total: int, output: int) -> float:
        if not (self.tpm or self.otpm):
            return 0.0
        waited = 0.0
        while True:
            with self.lock:
                now = time.monotonic()
                self.events = [e for e in self.events if now - e[0] < 60]
                used_t = sum(e[1] for e in self.events)
                used_o = sum(e[2] for e in self.events)
                fits_t = not self.tpm or used_t + total <= self.tpm or not self.events
                fits_o = not self.otpm or used_o + output <= self.otpm or not self.events
                if fits_t and fits_o:
                    self.events.append((now, total, output))
                    return waited
                pause = 60 - (now - self.events[0][0]) + 0.5
            time.sleep(pause)
            waited += pause


class ChatLLM:
    """Provider-agnostic chat model returning validated JSON. Temperature 0.

    Rate-limit (429) and transient errors are retried by the client with backoff,
    which matters on free API tiers."""

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None, retries: int = 2):
        if provider:
            os.environ["LLM_PROVIDER"] = provider
        self.provider, cfg, default_model = provider_config()
        self.model = model or default_model
        self.name = f"{self.provider}:{self.model}"
        self.retries = retries
        self.budget = TokenBudget(int(os.getenv("LLM_TPM", cfg["tpm"])), int(os.getenv("LLM_OTPM", cfg["otpm"])))
        self.default_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "700"))
        if self.provider == "ollama":
            from langchain_ollama import ChatOllama

            kw = dict(model=self.model, base_url=os.getenv("OLLAMA_BASE_URL", cfg["base_url"]),
                      temperature=0, num_ctx=int(os.getenv("LLM_NUM_CTX", "8192")), seed=42)
            self._json, self._text = ChatOllama(format="json", **kw), ChatOllama(**kw)
            return
        from langchain_openai import ChatOpenAI

        key = os.getenv(cfg["key_env"], "")
        if not key:
            raise RuntimeError(f"{cfg['key_env']} is not set (see .env.example)")
        extra = {}
        if self.provider == "groq" and "qwen3" in self.model:
            extra = {"reasoning_effort": "none"}  # answer directly, no <think> block
        kw = dict(model=self.model, api_key=key, base_url=os.getenv("LLM_BASE_URL", cfg["base_url"]),
                  temperature=0, max_retries=int(os.getenv("LLM_MAX_RETRIES", "6")), timeout=120,
                  extra_body=extra or None)
        self._json = ChatOpenAI(model_kwargs={"response_format": {"type": "json_object"}}, **kw)
        self._text = ChatOpenAI(**kw)

    @staticmethod
    def _content(msg) -> str:
        return _THINK.sub("", msg.content if isinstance(msg.content, str) else str(msg.content)).strip()

    def _invoke(self, model, msgs, max_tokens: Optional[int]):
        max_tokens = max_tokens or self.default_max_tokens
        est_in = sum(len(m.content) for m in msgs) // 3 + 50  # conservative chars->tokens
        waited = self.budget.acquire(est_in + max_tokens, max_tokens)
        if waited:
            log.info("rate budget: waited %.0fs before calling %s", waited, self.name)
        if self.provider == "ollama":
            return model.invoke(msgs, num_predict=max_tokens)
        return model.invoke(msgs, max_tokens=max_tokens)

    def json(self, system: str, user: str, max_tokens: Optional[int] = None) -> dict:
        from langchain_core.messages import HumanMessage, SystemMessage

        msgs = [SystemMessage(system + "\nRespond with a single JSON object only."), HumanMessage(user)]
        last_err = None
        model = self._json
        for _ in range(self.retries + 1):
            try:
                out = self._content(self._invoke(model, msgs, max_tokens))
            except Exception as exc:  # noqa: BLE001
                # Provider-side JSON-mode failures (truncated output, "Failed to generate JSON"):
                # retry in plain-text mode with a brevity reminder and parse the JSON ourselves.
                if not re.search(r"generate JSON|length limit|json_validate", str(exc), re.I):
                    raise
                last_err, model = str(exc)[:120], self._text
                msgs.append(HumanMessage("Your previous answer was too long or not valid JSON. Answer again "
                                         "with ONE compact JSON object; keep every string under 25 words."))
                continue
            out = re.sub(r"^```(?:json)?\s*|\s*```$", "", out)
            if not out.startswith("{") and "{" in out:
                out = out[out.index("{"):out.rindex("}") + 1]
            try:
                data = json.loads(out)
                if isinstance(data, dict):
                    return data
                last_err = "top-level JSON must be an object"
            except json.JSONDecodeError as exc:
                last_err = str(exc)
            msgs.append(HumanMessage(f"Your previous output was invalid ({last_err}). "
                                     "Return ONLY one valid JSON object."))
        raise ValueError(f"LLM did not return valid JSON: {last_err}")

    def text(self, system: str, user: str, max_tokens: Optional[int] = None) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        return self._content(self._invoke(self._text, [SystemMessage(system), HumanMessage(user)], max_tokens))


def check_llm() -> tuple[bool, str]:
    """Cheap availability check (no tokens spent): key present / Ollama model pulled."""
    try:
        provider, cfg, model = provider_config()
    except ValueError as exc:
        return False, str(exc)
    if provider == "ollama":
        try:
            import httpx

            base = os.getenv("OLLAMA_BASE_URL", cfg["base_url"])
            names = [m["name"] for m in httpx.get(f"{base}/api/tags", timeout=3).json().get("models", [])]
            if model not in names and f"{model}:latest" not in names:
                return False, f"Model '{model}' not pulled in Ollama (available: {', '.join(names) or 'none'})"
        except Exception as exc:  # noqa: BLE001
            return False, f"Ollama not reachable: {exc}"
    elif not os.getenv(cfg["key_env"]):
        return False, f"{cfg['key_env']} is not set (copy .env.example to .env and add your key)"
    return True, f"{provider}:{model}"


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"(?<![A-Za-z0-9])[-−–]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:\s?%)?")
_COUNTED = re.compile(r"\s*(participants?|patients?|subjects?|individuals?|people|persons|adults|mice)\b", re.I)


def _norm_number(tok: str) -> str:
    """'−1,795' -> '-1795', '.22' -> '0.22', '45 %' -> '45%'."""
    tok = tok.replace("−", "-").replace("–", "-").replace(" ", "")
    tok = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", tok)
    return re.sub(r"^(-?)\.", r"\g<1>0.", tok)


def _decimal_points(text: str) -> str:
    return re.sub(r"[·∙](?=\d)", ".", text or "")  # Lancet/NEJM style "0·45"


def numbers_in(text: str) -> list[str]:
    """Numeric tokens, normalised (commas in thousands removed, unicode minus)."""
    out = []
    text = _decimal_points(text)
    for m in _NUM.finditer(text):
        tok = _norm_number(m.group())
        bare = tok.lstrip("-").rstrip("%")
        # skip years, but not counts such as "1,995" or "2000 participants"
        if re.fullmatch(r"(19|20)\d\d", tok) and "," not in m.group() and not _COUNTED.match(text, m.end()):
            continue
        if bare in {"1", "2", "3", "4"} and "%" not in tok:  # list markers / phases
            continue
        out.append(tok)
    return list(dict.fromkeys(out))


def _value(tok: str) -> Optional[tuple[Decimal, bool]]:
    """(absolute value, is_percent) of a normalised token; None for non-numbers such as '1.2.3'."""
    bare = tok.lstrip("-").rstrip("%")
    return (Decimal(bare), tok.endswith("%")) if re.fullmatch(r"\d+(\.\d+)?", bare) else None


@lru_cache(maxsize=4096)
def _source_values(source: str) -> frozenset:
    toks = (_norm_number(m) for m in _NUM.findall(_decimal_points(source)))
    return frozenset(v for v in map(_value, toks) if v)


def number_in_source(num: str, source: str) -> bool:
    """Compare by value, ignoring sign: .22 = 0.22, 0.5 = 0.50, 45% = 0.45, and 0.96 matches a
    source value of 0.958 (rounding needs at least two significant digits in the claim)."""
    claim = _value(_norm_number(num))
    if claim is None:
        return num in source
    val, pct = claim
    digits = num.lstrip("-").rstrip("%")
    can_round = ("." in digits or pct) and len(digits.replace(".", "").lstrip("0")) >= 2
    step = Decimal(1).scaleb(val.as_tuple().exponent)
    for src, src_pct in _source_values(source):
        # same scale, or one side a percentage and the other a proportion
        same_scale = [src]
        if pct and not src_pct and src <= 1:
            same_scale.append(src * 100)
        elif src_pct and not pct and val <= 1:
            same_scale = [src / 100]
        for s in same_scale:
            if s == val or (can_round and s.quantize(step, ROUND_HALF_UP) == val):
                return True
    return False


def fuzzy_locate(quote: Optional[str], passages: list[Passage], threshold: float = 0.75
                 ) -> tuple[Optional[Passage], float]:
    """Find the passage that best contains `quote` (exact substring or fuzzy)."""
    if not quote or not passages:
        return None, 0.0
    q = re.sub(r"\s+", " ", quote.lower()).strip()
    best, best_score = None, 0.0
    for p in passages:
        t = p.text.lower()
        if q in t:
            return p, 1.0
        score = SequenceMatcher(None, q, t).find_longest_match(0, len(q), 0, len(t)).size / max(len(q), 1)
        if score > best_score:
            best, best_score = p, score
    return (best, best_score) if best_score >= threshold else (None, best_score)


def _clean_str(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, (list, dict)):
        v = json.dumps(v) if isinstance(v, dict) else "; ".join(map(str, v))
    v = str(v).strip()
    return None if not v or v.lower() in {"not reported", "n/a", "na", "none", "null", "unknown"} else v


def _clean_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = [v]
    out = []
    for x in v:
        if isinstance(x, dict):
            x = " ".join(str(y) for y in x.values())
        s = _clean_str(x)
        if s:
            out.append(s)
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------- #
# Agent 1: Literature Discovery
# --------------------------------------------------------------------------- #
DISCOVERY_PROMPT = """You are a biomedical information specialist who builds literature searches
for Alzheimer's disease research. Break the research question into 2-3 core biomedical concepts
(do NOT include "Alzheimer's disease" itself, it is added automatically). For each concept give the
preferred term and up to 3 synonyms or MeSH-style variants that appear in paper titles/abstracts.
Return JSON: {"concepts": [{"term": "...", "synonyms": ["...", "..."]}]}"""


REVIEWS = ("meta_analysis_review", "narrative_review")


def select_publications(pubs: list[Publication], n: int) -> list[Publication]:
    """Top n by relevance, with a small preference for original human studies and at most half the
    places for reviews (they fill the rest only when too few original studies are relevant)."""
    cat = {p.id: classify_study(p, None) for p in pubs}

    def key(p: Publication) -> float:
        return p.relevance_score + (0.05 if cat[p.id] in ("human_rct", "human_observational") else 0.0)

    ordered = sorted(pubs, key=key, reverse=True)
    reviews = [p for p in ordered if cat[p.id] in REVIEWS]
    n_original = len(ordered) - len(reviews)
    keep = {p.id for p in reviews[:max((n + 1) // 2, n - n_original)]}
    return [p for p in ordered if cat[p.id] not in REVIEWS or p.id in keep][:n]


class LiteratureDiscoveryAgent:
    name = "Literature Discovery Agent"

    def __init__(self, llm: JSONLLM, search_fn=retrieval.search_with_primary_studies,
                 rank_fn=retrieval.rank_publications, full_text_fn=retrieval.attach_full_text):
        self.llm, self.search_fn, self.rank_fn, self.full_text_fn = llm, search_fn, rank_fn, full_text_fn

    def understand(self, question: str) -> list[dict]:
        try:
            data = self.llm.json(DISCOVERY_PROMPT, f"Research question: {question}", max_tokens=300)
            concepts = []
            for c in data.get("concepts", [])[:3]:
                term = _clean_str(c.get("term")) if isinstance(c, dict) else _clean_str(c)
                if not term or "alzheimer" in term.lower():
                    continue
                syns = [s for s in _clean_list(c.get("synonyms") if isinstance(c, dict) else [])
                        if len(s) < 60][:3]
                concepts.append({"term": term, "synonyms": syns})
            if concepts:
                return concepts
        except Exception as exc:  # noqa: BLE001
            log.warning("query understanding failed, using keyword fallback: %s", exc)
        return [{"term": t, "synonyms": []} for t in retrieval.query_terms(question)[:3]]

    @staticmethod
    def build_query(concepts: list[dict], round_: int) -> str:
        """Round 1: all concepts AND-ed. Round 2: only the first two concepts.
        Round 3+: any concept (OR) - broadest, used when results are scarce."""
        def group(c):
            terms = [c["term"], *c["synonyms"]]
            return "(" + " OR ".join(f'"{t}"' for t in dict.fromkeys(terms)) + ")"
        groups = [group(c) for c in concepts] or ['"dementia"']
        if round_ == 1:
            core = " AND ".join(groups)
        elif round_ == 2:
            core = " AND ".join(groups[:2]) if len(groups) > 1 else groups[0]
        else:
            core = " OR ".join(groups)
        return f'("Alzheimer disease" OR "Alzheimer\'s disease") AND ({core})'

    def run(self, question: str, max_papers: int, round_: int = 1,
            concepts: Optional[list[dict]] = None, use_full_text: bool = True,
            ) -> tuple[SearchPlan, list[dict], list[Publication], list[str]]:
        concepts = concepts or self.understand(question)
        query = self.build_query(concepts, round_)
        plan = SearchPlan(keywords=[c["term"] for c in concepts],
                          synonyms=[s for c in concepts for s in c["synonyms"]],
                          query=query, round=round_)
        pubs, warnings = self.search_fn(query)
        ranked = self.rank_fn(question, pubs, plan.keywords + plan.synonyms)
        # relevance floor: discard clearly off-topic hits rather than padding the list
        selected = select_publications([p for p in ranked if p.relevance_score >= 0.30], max_papers)
        if use_full_text:
            selected = [self.full_text_fn(p) for p in selected]
        return plan, concepts, selected, warnings


# --------------------------------------------------------------------------- #
# Agent 2: Evidence Extraction
# --------------------------------------------------------------------------- #
EXTRACTION_PROMPT = """You are a biomedical evidence-extraction specialist. Read ONE paper and fill
the JSON schema below using ONLY information explicitly stated in the text. Rules:
- If something is not stated, use null (or [] for lists). Never guess or compute numbers.
- sample_size: total number of participants/subjects analysed, as an integer, only if stated.
- claims: 2-4 of the most important findings. Each claim must be a single factual sentence and
  "quote" must be an EXACT sentence copied verbatim from the text that supports it.
- Copy numeric results exactly as written (effect sizes, p-values, confidence intervals).
- Keep association wording ("associated with") - do not turn associations into causes.
- Be concise: every string under 25 words; at most 5 statistics and 3 limitations.
Schema:
{"objective": str|null, "study_design": str|null,
 "population": str|null, "sample_size": int|null,
 "biomarkers": [str], "interventions": [str], "outcome_measures": [str],
 "statistics": [str], "limitations": [str], "conclusion": str|null,
 "claims": [{"statement": str, "type": "finding"|"statistic"|"conclusion", "quote": str}]}"""

_SECTION_PRIORITY = ("result", "conclusion", "discussion", "method", "limitation", "participant",
                     "abstract")


def build_paper_context(pub: Publication, max_chars: int = 6000) -> str:
    head = (f"TITLE: {pub.title}\nJOURNAL: {pub.journal or NOT_REPORTED} ({pub.year or 'n.d.'})\n"
            f"PUBLICATION TYPES: {', '.join(pub.publication_types) or NOT_REPORTED}\n")
    body = f"ABSTRACT:\n{pub.abstract or NOT_REPORTED}\n"
    if pub.full_text_retrieved:
        def prio(p: Passage) -> int:
            loc = p.location.lower()
            return next((i for i, k in enumerate(_SECTION_PRIORITY) if k in loc), len(_SECTION_PRIORITY))
        extra = [p for p in pub.passages if not p.location.startswith("Abstract")]
        extra.sort(key=prio)
        budget = max_chars - len(head) - len(body)
        chosen = []
        for p in extra:
            if budget - len(p.text) < 0:
                continue
            chosen.append(f"[{p.location}] {p.text}")
            budget -= len(p.text) + len(p.location) + 4
        if chosen:
            body += "\nSELECTED FULL-TEXT PASSAGES:\n" + "\n".join(chosen)
    return head + body


def classify_study(pub: Publication, design_hint: Optional[str]) -> str:
    """Rule-based study category from publication types + text; the LLM hint
    is used only as a tie-breaker. Rules are more reliable than a 3B model here."""
    types = " ".join(pub.publication_types).lower()
    text = f"{pub.title} {pub.abstract or ''} {design_hint or ''}".lower()
    if "meta-analysis" in types or "systematic review" in types or \
            re.search(r"\bmeta-analy|\bsystematic review\b", pub.title.lower()) or \
            re.search(r"\b(this|present|we (performed|conducted|did|carried out) a[n]?|our)\b[^.]{0,40}"
                      r"(meta-analysis|systematic review)\b", text):
        return "meta_analysis_review"
    if "review" in types:
        return "narrative_review"
    # A paper that merely discusses a trial is not one: without the PubMed trial type, the title, the
    # opening of the abstract, the stated design or an explicit allocation sentence must say so.
    trial = r"randomi[sz]ed.{0,40}(trial|placebo)"
    if "randomized controlled trial" in types or \
            re.search(trial, f"{pub.title} | {(pub.abstract or '')[:60]} | {design_hint or ''}".lower()) or \
            re.search(r"\b(were|was) (randomi[sz]ed|randomly (assigned|allocated))\b", text):
        return "human_rct"
    human_only = "Humans" in pub.mesh_species and "Animals" not in pub.mesh_species  # MeSH indexing
    if not human_only and re.search(
            r"\b(mice|mouse|murine|rats?|transgenic|app/ps1|5xfad|3xtg|drosophila|zebrafish|"
            r"c\. elegans|non-human primate|macaque)\b", text):
        return "animal"
    if re.search(r"\b(in vitro|cell line|cultured (neurons|cells)|ipsc|organoid|sh-sy5y)\b", text):
        return "in_vitro"
    if "Animals" in pub.mesh_species and "Humans" not in pub.mesh_species:
        return "animal"
    if re.search(r"\b(cohort|longitudinal|cross-sectional|case-control|observational|registry|"
                 r"population-based|prospective|retrospective)\b", text) or \
            "observational study" in types:
        return "human_observational"
    if re.search(r"\b(simulation|in silico|machine learning model|mendelian randomi[sz]ation)\b", text):
        return "computational"
    if re.search(r"\b(participants|patients|subjects|individuals|people|adults)\b", text):
        return "human_other"
    return "unknown"


class EvidenceExtractionAgent:
    name = "Evidence Extraction Agent"

    def __init__(self, llm: JSONLLM):
        self.llm = llm

    def run(self, pub: Publication) -> EvidenceRecord:
        basis = pub.text_basis
        if basis == "none":
            return EvidenceRecord(publication_id=pub.id, source_basis="none",
                                  study_category=classify_study(pub, None),
                                  extraction_error="No abstract or full text accessible.")
        try:
            data = self.llm.json(EXTRACTION_PROMPT, build_paper_context(pub), max_tokens=800)
        except Exception as exc:  # noqa: BLE001
            log.error("extraction failed for %s: %s", pub.id, exc)
            return EvidenceRecord(publication_id=pub.id, source_basis=basis,
                                  study_category=classify_study(pub, None),
                                  extraction_error=f"Extraction failed: {exc}")
        design = _clean_str(data.get("study_design"))
        rec = EvidenceRecord(
            publication_id=pub.id,
            objective=_clean_str(data.get("objective")),
            study_design=design,
            study_category=classify_study(pub, design),
            population=_clean_str(data.get("population")),
            sample_size=data.get("sample_size"),
            biomarkers=_clean_list(data.get("biomarkers")),
            interventions=_clean_list(data.get("interventions")),
            outcome_measures=_clean_list(data.get("outcome_measures")),
            statistics=_clean_list(data.get("statistics"))[:8],
            limitations=_clean_list(data.get("limitations"))[:6],
            conclusion=_clean_str(data.get("conclusion")),
            source_basis=basis,
        )
        claims = []
        raw_claims = data.get("claims") or []
        for i, c in enumerate(raw_claims[:4] if isinstance(raw_claims, list) else []):
            if not isinstance(c, dict):
                continue
            stmt = _clean_str(c.get("statement"))
            if not stmt:
                continue
            quote = _clean_str(c.get("quote"))
            located, _ = fuzzy_locate(quote, pub.passages)
            ctype = c.get("type") if c.get("type") in ("finding", "statistic", "conclusion") else "finding"
            claims.append(Claim(id=f"{pub.id}#c{i + 1}", publication_id=pub.id, statement=stmt,
                                claim_type=ctype, supporting_quote=quote,
                                quote_location=located.location if located else None))
        if rec.sample_size:
            # sample size becomes an explicit, independently verifiable claim
            claims.append(Claim(id=f"{pub.id}#n", publication_id=pub.id, claim_type="sample_size",
                                statement=f"The study analysed {rec.sample_size} participants/subjects."))
        rec.claims = claims
        return rec


# --------------------------------------------------------------------------- #
# Agent 3: Evidence Verification
# --------------------------------------------------------------------------- #
VERIFICATION_PROMPT = """You are an independent scientific fact-checker. You receive one or more
CLAIMS that another system extracted from a paper. Each claim comes with its own numbered PASSAGES
taken directly from that paper. Do not trust the claims. Judge each claim only against its passages.
Statuses:
- VERIFIED: the passages state the same thing, including any numbers, direction and strength.
- PARTIALLY_VERIFIED: the core is supported but something is overstated, missing a qualifier,
  imprecise, or turns an association into causation.
- UNSUPPORTED: the passages do not contain evidence for the claim.
- CONTRADICTED: the passages state something incompatible (different number, opposite direction,
  non-significant result reported as significant).
Return JSON: {"results": [{"claim": <claim number>, "status": "...",
 "passage": <number of the best passage for that claim, or 0>,
 "explanation": "<one short sentence>",
 "corrected_interpretation": "<faithful restatement if not VERIFIED, else null>"}]}"""

# (?<![\w-]) stops matches inside hyphenated terms such as "Abeta-induced"
_CAUSAL = re.compile(r"(?<![\w-])(causes?|caused|causing|leads? to|led to|results? in|drives?|driving|"
                     r"induces?|induced|is responsible for|prevents?|prevented|triggers?)\b", re.I)
_ASSOC = re.compile(r"\b(associat\w*|correlat\w*|linked|relationship|predict\w*|odds ratio|"
                    r"hazard ratio)\b", re.I)


class EvidenceVerificationAgent:
    """Re-reads the original source for every claim. Retrieval, numeric and causal checks are
    done per claim; the LLM judges all claims of one paper in a single call (free-tier APIs
    allow ~100 requests/day), and deterministic rules are then applied per claim."""
    name = "Evidence Verification Agent"

    def __init__(self, llm: JSONLLM, index_factory=retrieval.PassageIndex, batch_size: int = 6):
        self.llm = llm
        self.index_factory = index_factory
        self.batch_size = batch_size

    def verify_publication(self, pub: Publication, record: EvidenceRecord) -> list[VerificationResult]:
        if not record.claims:
            return []
        basis = pub.text_basis
        if basis == "none" or not pub.passages:
            return [VerificationResult(
                claim_id=c.id, publication_id=pub.id, claim=c.statement,
                status=VerificationStatus.UNVERIFIABLE, evidence_basis="none",
                explanation="The original source text is not accessible, so the claim cannot be checked.")
                for c in record.claims]
        index = self.index_factory(pub.passages)  # verifier's OWN retrieval over the source
        source_text = " ".join(p.text for p in pub.passages)
        observational = record.study_category in ("human_observational", "human_other", "computational") \
            or (record.study_category == "unknown" and bool(_ASSOC.search(pub.abstract or "")))
        return self.verify_claims(record.claims, pub, index, source_text, observational)

    def verify_claim(self, claim: Claim, pub: Publication, index, source_text: str,
                     observational: bool) -> VerificationResult:
        return self.verify_claims([claim], pub, index, source_text, observational)[0]

    def verify_claims(self, claims: list[Claim], pub: Publication, index, source_text: str,
                      observational: bool) -> list[VerificationResult]:
        prepared = [self._prepare(c, pub, index, source_text, observational) for c in claims]
        out = []
        for i in range(0, len(prepared), self.batch_size):
            batch = prepared[i:i + self.batch_size]
            judgements, error = self._judge(batch)
            out += [self._finalize(c, hits, checks, judgements.get(j + 1), error, pub, observational)
                    for j, (c, hits, checks) in enumerate(batch)]
        return out

    @staticmethod
    def _prepare(claim: Claim, pub: Publication, index, source_text: str, observational: bool):
        ranked = index.search(claim.statement, k=max(len(pub.passages), 4))
        hits = ranked[:4]
        nums = numbers_in(claim.statement)
        # Also show the passages holding the claim's numbers: the two that match most numbers (ties
        # broken by similarity), then the best one for any number still not covered.
        by_num = [(sum(number_in_source(n, h[0].text) for n in nums), i) for i, h in enumerate(ranked)]
        extra = [i for c, i in sorted(by_num, key=lambda x: (-x[0], x[1])) if c][:2]
        for n in nums:
            covered = [h[0] for h in hits] + [ranked[i][0] for i in extra]
            if not any(number_in_source(n, p.text) for p in covered):
                extra += [i for i, h in enumerate(ranked) if number_in_source(n, h[0].text)][:1]
        hits = hits + [ranked[i] for i in dict.fromkeys(extra) if i >= 4][:4]
        found = [n for n in nums if number_in_source(n, source_text)]
        checks = VerificationChecks(
            numbers_in_claim=nums, numbers_found_in_source=found,
            numbers_missing_from_source=[n for n in nums if n not in found],
            causal_language_in_claim=bool(_CAUSAL.search(claim.statement)),
            source_is_observational=observational,
            extractor_quote_found=(fuzzy_locate(claim.supporting_quote, pub.passages)[0] is not None)
            if claim.supporting_quote else None,
            retrieval_similarity=round(max((h[2] for h in hits), default=0.0), 3),
        )
        return claim, hits, checks

    def _judge(self, batch) -> tuple[dict[int, dict], Optional[str]]:
        blocks = []
        for j, (c, hits, _) in enumerate(batch, 1):
            ps = "\n".join(f"  [{i + 1}] ({h[0].location}) {h[0].text}" for i, h in enumerate(hits))
            blocks.append(f"CLAIM {j}: {c.statement}\nPASSAGES FOR CLAIM {j}:\n{ps}")
        try:
            data = self.llm.json(VERIFICATION_PROMPT, "\n\n".join(blocks),
                                 max_tokens=min(1000, 90 + 110 * len(batch)))
        except Exception as exc:  # noqa: BLE001
            log.warning("verification LLM failed: %s", exc)
            return {}, str(exc)[:200]
        results = data.get("results", [data] if "status" in data else [])
        out = {}
        for k, r in enumerate(results if isinstance(results, list) else [], 1):
            if isinstance(r, dict):
                n = r.get("claim")
                out[n if isinstance(n, int) else k] = r
        return out, None

    def _finalize(self, claim: Claim, hits, checks: VerificationChecks, data: Optional[dict],
                  error: Optional[str], pub: Publication, observational: bool) -> VerificationResult:
        basis = pub.text_basis
        llm_status, best, explanation, corrected = None, (hits[0][0] if hits else None), "", None
        if data:
            raw = str(data.get("status", "")).upper().replace(" ", "_")
            llm_status = VerificationStatus(raw) if raw in VerificationStatus.__members__ else None
            idx = data.get("passage")
            if isinstance(idx, int) and 1 <= idx <= len(hits):
                best = hits[idx - 1][0]
            explanation = _clean_str(data.get("explanation")) or ""
            corrected = _clean_str(data.get("corrected_interpretation"))
        else:
            explanation = (f"LLM judgement unavailable ({error}); deterministic checks only." if error
                           else "The model returned no judgement for this claim; deterministic checks only.")
        status, notes = self.reconcile(llm_status, checks, best)
        if basis == "abstract":
            notes.append("Checked against the abstract only (full text not accessible).")
        if status == VerificationStatus.VERIFIED:
            corrected = None
        elif not corrected and checks.causal_language_in_claim and observational:
            corrected = _CAUSAL.sub("is associated with", claim.statement)
        return VerificationResult(
            claim_id=claim.id, publication_id=pub.id, claim=claim.statement, status=status,
            supporting_passage=best.text if best else None,
            source_location=best.location if best else None,
            explanation=" ".join([explanation, *notes]).strip() or "No explanation produced.",
            corrected_interpretation=corrected, evidence_basis=basis,
            llm_status=llm_status, checks=checks)

    @staticmethod
    def reconcile(llm_status: Optional[VerificationStatus], checks: VerificationChecks,
                  best: Optional[Passage]) -> tuple[VerificationStatus, list[str]]:
        """Deterministic rules that can only make a verdict MORE conservative."""
        V = VerificationStatus
        notes: list[str] = []
        status = llm_status or V.UNVERIFIABLE
        missing = checks.numbers_missing_from_source
        if missing and status in (V.VERIFIED, V.PARTIALLY_VERIFIED, V.UNVERIFIABLE):
            other_nums = numbers_in(best.text) if best else []
            if other_nums and len(missing) == len(checks.numbers_in_claim):
                status = V.CONTRADICTED
                notes.append(f"Numeric mismatch: {', '.join(missing)} not found in the source; "
                             f"the closest passage reports {', '.join(other_nums[:4])}.")
            elif len(missing) == len(checks.numbers_in_claim):
                status = V.UNSUPPORTED
                notes.append(f"Value(s) {', '.join(missing)} do not appear in the source.")
            else:
                status = V.PARTIALLY_VERIFIED
                notes.append(f"Some values ({', '.join(missing)}) do not appear in the source.")
        if status == V.VERIFIED and checks.causal_language_in_claim and checks.source_is_observational:
            status = V.PARTIALLY_VERIFIED
            notes.append("Claim uses causal language but the study design only supports association.")
        numbers_anchor = bool(checks.numbers_in_claim) and not missing  # every value found in source
        if status == V.VERIFIED and checks.retrieval_similarity < 0.25 and not numbers_anchor:
            status = V.UNSUPPORTED
            notes.append("No sufficiently similar passage found in the source.")
        if llm_status is None and status == V.UNVERIFIABLE and not missing \
                and checks.numbers_in_claim and checks.retrieval_similarity >= 0.5:
            notes.append("Numbers match the source, but no semantic judgement was available.")
        return status, notes
