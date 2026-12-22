"""LangGraph orchestrator: shared state, conditional routing, cross-study
synthesis and final answer generation.

Graph:
    discover ──(too few papers & rounds left)──> refine ──> discover
       │──(no papers)──────────────────────────> report
       └──> extract ──(no claims)───────────────> report
               └──> verify ──(no usable claims)─> report
                       └──> synthesize ────────> report ──> END
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import END, StateGraph

from . import retrieval
from .agents import (REVIEWS, EvidenceExtractionAgent, EvidenceVerificationAgent, JSONLLM,
                     LiteratureDiscoveryAgent, number_in_source, numbers_in, select_publications)
from .schemas import (EvidenceRecord, Publication, ResearchReport, SearchPlan, StudyComparisonRow,
                      Synthesis, SynthesisTheme, VerificationResult, VerificationStatus)

log = logging.getLogger("bioresearch.orchestrator")

MIN_PUBLICATIONS = 3
MAX_SEARCH_ROUNDS = 3
USABLE = (VerificationStatus.VERIFIED, VerificationStatus.PARTIALLY_VERIFIED)
HUMAN = ("human_rct", "human_observational", "human_other")  # original human studies; reviews are not

Progress = Callable[[str, str, str], None]  # (stage_key, state, detail)


class ResearchState(TypedDict, total=False):
    question: str
    max_papers: int
    use_full_text: bool
    round: int
    concepts: list[dict]
    plan: SearchPlan
    publications: list[Publication]
    evidence: list[EvidenceRecord]
    verifications: list[VerificationResult]
    synthesis: Synthesis
    report: ResearchReport
    warnings: list[str]


# --------------------------------------------------------------------------- #
# Synthesis helpers (deterministic, testable without an LLM)
# --------------------------------------------------------------------------- #
_NEG = re.compile(r"\b(no|not|did not|does not|failed to|non-?significant|neither|nor|"
                  r"no significant|was not|were not|unrelated|lack of|absence of)\b", re.I)


# negations that do not negate the main finding: "not only", "tau, but not amyloid, predicted ..."
_SIDE_NEG = re.compile(r"\bnot only\b|\b(?:but|and) not\b[^,.;]*", re.I)


def polarity(text: str) -> int:
    return -1 if _NEG.search(_SIDE_NEG.sub(" ", text)) else 1


_UP = re.compile(r"\b(increas\w*|higher|greater|faster|accelerat\w*|elevat\w*|worsen\w*|rais\w*|more rapid)\b", re.I)
_DOWN = re.compile(r"\b(decreas\w*|lower\w*|reduc\w*|slow\w*|smaller|attenuat\w*|diminish\w*|improv\w*)\b", re.I)


def direction(text: str) -> int:
    """+1 increase, -1 decrease, 0 when unstated or mixed (too ambiguous to compare)."""
    up, down = bool(_UP.search(text)), bool(_DOWN.search(text))
    return up - down


def _content_words(text: str) -> set[str]:
    return set(retrieval.query_terms(_DOWN.sub(" ", _UP.sub(" ", text))))


def opposed(a: str, b: str) -> bool:
    """Do two similar statements disagree? Either one is a null/negated finding and the other is not,
    or they report opposite directions about (mostly) the same things."""
    if polarity(a) != polarity(b):
        return True
    if direction(a) * direction(b) != -1:
        return False
    wa, wb = _content_words(a), _content_words(b)
    return len(wa & wb) >= 0.5 * max(min(len(wa), len(wb)), 1)


def usable_statement(v: VerificationResult) -> str:
    if v.status == VerificationStatus.PARTIALLY_VERIFIED and v.corrected_interpretation:
        return v.corrected_interpretation
    return v.claim


def cluster_claims(items: list[tuple[VerificationResult, str]], threshold: float = 0.70,
                   embed=retrieval.Embedder.encode) -> list[list[int]]:
    """Greedy single-pass clustering on cosine similarity of claim statements."""
    if not items:
        return []
    vecs = embed([s for _, s in items])
    clusters: list[list[int]] = []
    for i in range(len(items)):
        best, best_sim = None, threshold
        for ci, members in enumerate(clusters):
            sim = float(max(vecs[i] @ vecs[j] for j in members))
            if sim >= best_sim:
                best, best_sim = ci, sim
        if best is None:
            clusters.append([i])
        else:
            clusters[best].append(i)
    return clusters


def synthesize(pubs: list[Publication], evidence: list[EvidenceRecord],
               verifications: list[VerificationResult], labels: dict[str, str],
               embed=retrieval.Embedder.encode) -> Synthesis:
    rec_by = {e.publication_id: e for e in evidence}
    usable = [v for v in verifications if v.status in USABLE and not v.claim_id.endswith("#n")]
    items = [(v, usable_statement(v)) for v in usable]
    syn = Synthesis()
    for members in cluster_claims(items, embed=embed):
        vs = [items[i][0] for i in members]
        pub_ids = list(dict.fromkeys(v.publication_id for v in vs))
        cats = sorted({rec_by[p].study_category for p in pub_ids if p in rec_by})
        conflict = any(items[i][0].publication_id != items[j][0].publication_id and opposed(items[i][1], items[j][1])
                       for i in members for j in members if i < j)
        rep = next((items[i][1] for i in members if items[i][0].status == VerificationStatus.VERIFIED),
                   items[members[0]][1])
        theme = SynthesisTheme(statement=rep, claim_ids=[v.claim_id for v in vs],
                               publication_ids=pub_ids, study_categories=cats,
                               support="single_study")
        if conflict:
            theme.support = "conflicting"
            theme.note = "Studies report findings in opposite directions: " + " | ".join(
                f"{labels.get(v.publication_id, '?')}: {usable_statement(v)}" for v in vs)
            syn.conflicts.append(theme)
        elif len(pub_ids) > 1:
            theme.support = "multiple_studies"
            if not any(c in HUMAN + REVIEWS for c in cats):
                theme.note = "Supported only by non-human (animal/in-vitro) studies."
            elif any(c in REVIEWS for c in cats):
                theme.note = "Includes review articles, which may cover the same underlying studies."
            syn.multi_study_findings.append(theme)
        else:
            syn.single_study_findings.append(theme)

    # contradictions found by the verifier are reported, never silently dropped
    for v in verifications:
        if v.status == VerificationStatus.CONTRADICTED:
            syn.limitations.append(f"{labels.get(v.publication_id, '?')}: an extracted claim was "
                                   f"contradicted by the source and excluded - \"{v.claim}\"")

    # methodological differences
    cats = Counter(e.study_category for e in evidence)
    if len(cats) > 1:
        syn.methodological_differences.append(
            "Study types differ: " + ", ".join(f"{k.replace('_', ' ')} ({n})" for k, n in cats.most_common()))
    sizes = [(labels[e.publication_id], e.sample_size) for e in evidence if e.sample_size]
    if len(sizes) > 1:
        lo, hi = min(sizes, key=lambda x: x[1]), max(sizes, key=lambda x: x[1])
        if hi[1] >= 3 * lo[1]:
            syn.methodological_differences.append(
                f"Sample sizes vary widely, from n={lo[1]} ({lo[0]}) to n={hi[1]} ({hi[0]}).")
    outcomes = {labels[e.publication_id]: e.outcome_measures[:2] for e in evidence if e.outcome_measures}
    if len(outcomes) > 1:
        syn.methodological_differences.append(
            "Different outcome measures are used: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in outcomes.items()))

    # evidence gaps
    n_human = sum(cats[c] for c in HUMAN)
    if not cats.get("human_rct"):
        syn.evidence_gaps.append("No randomised controlled trial among the analysed studies; causal "
                                 "conclusions cannot be drawn.")
    n_reviews = sum(cats[c] for c in REVIEWS)
    if n_reviews and n_human == 0:
        syn.evidence_gaps.append("No original human studies: human evidence comes from review articles only.")
    elif evidence and n_human == 0:
        syn.evidence_gaps.append("No human studies: findings come from animal / in-vitro work only.")
    no_n = [labels[e.publication_id] for e in evidence if not e.sample_size and e.study_category not in REVIEWS]
    if no_n:
        syn.evidence_gaps.append(f"Sample size not reported or not extractable for {', '.join(no_n)}.")
    abstract_only = [labels[p.id] for p in pubs if p.text_basis == "abstract"]
    if abstract_only:
        syn.evidence_gaps.append(f"Full text not accessible for {', '.join(abstract_only)}; these were "
                                 "verified against abstracts only.")
    unver = sum(v.status in (VerificationStatus.UNVERIFIABLE, VerificationStatus.UNSUPPORTED) for v in verifications)
    if unver:
        syn.evidence_gaps.append(f"{unver} extracted claim(s) could not be supported by the source text "
                                 "and were excluded from the answer.")
    if len(pubs) < MIN_PUBLICATIONS:
        syn.evidence_gaps.append(f"Only {len(pubs)} relevant publication(s) found.")

    for e in evidence:
        for lim in e.limitations[:2]:
            syn.limitations.append(f"{labels.get(e.publication_id, '?')}: {lim}")

    # comparison table
    ver_by_pub: dict[str, list[VerificationResult]] = {}
    for v in verifications:
        ver_by_pub.setdefault(v.publication_id, []).append(v)
    for p in pubs:
        e = rec_by.get(p.id)
        if e is None:
            continue
        vs = ver_by_pub.get(p.id, [])
        key = next((usable_statement(v) for v in vs if v.status in USABLE and not v.claim_id.endswith("#n")),
                   "No verified finding")
        syn.comparison_table.append(StudyComparisonRow(
            publication_id=p.id, label=labels[p.id], title=p.title, year=p.year,
            study_category=e.study_category.replace("_", " "),
            study_design=e.study_design or "Not reported", population=e.population or "Not reported",
            sample_size=str(e.sample_size) if e.sample_size else "Not reported",
            biomarkers_interventions=", ".join((e.biomarkers + e.interventions)[:4]) or "Not reported",
            outcomes=", ".join(e.outcome_measures[:3]) or "Not reported", key_finding=key,
            source_basis=p.text_basis.replace("_", " "),
            verified_claims=sum(v.status in USABLE for v in vs), total_claims=len(vs)))
    return syn


def evidence_strength(evidence: list[EvidenceRecord], verifications: list[VerificationResult],
                      syn: Synthesis) -> tuple[str, str]:
    """Rule-based grading. LLM confidence is deliberately NOT used.

    Grading counts *independent* sources: each original human study is one; all systematic
    reviews/meta-analyses together are one, because they may pool the same trials; narrative
    reviews are none. A finding is replicated only if two independent sources support it."""
    usable_pubs = {v.publication_id for v in verifications if v.status in USABLE}
    cat = {e.publication_id: e.study_category for e in evidence}
    human = [p for p in usable_pubs if cat.get(p) in HUMAN]
    rct = [p for p in usable_pubs if cat.get(p) == "human_rct"]
    pooled = [p for p in usable_pubs if cat.get(p) == "meta_analysis_review"]
    conflicts = len(syn.conflicts)

    def independent(pub_ids) -> int:
        return len(set(pub_ids) & set(human)) + bool(set(pub_ids) & set(pooled))

    sources = independent(usable_pubs)
    multi = sum(independent(t.publication_ids) >= 2 for t in syn.multi_study_findings)
    if not usable_pubs:
        return "insufficient", "No extracted claim could be verified against its source."
    if sources >= 3 and multi >= 2 and conflicts == 0 and rct:
        level = "substantial"
    elif sources >= 2 and multi >= 1:
        level = "moderate"
    else:
        level = "limited"
    if conflicts and level == "substantial":
        level = "moderate"
    reason = (f"{len(usable_pubs)} publication(s) with verified claims ({len(human)} original human, "
              f"{len(rct)} RCT, {len(pooled)} systematic review/meta-analysis); "
              f"{multi} finding(s) replicated across independent sources; {conflicts} conflict(s).")
    return level, reason


ANSWER_PROMPT = """You are writing the answer section of an evidence report on Alzheimer's disease.
Use ONLY the verified evidence statements provided. Every sentence must end with the citation
label(s) of its source(s), e.g. [P1] or [P2][P3]. Rules:
- 4 to 7 sentences, plain scientific English, no headings, no bullet points.
- State the study type when it matters (e.g. "in mouse models", "in an RCT").
- Say "associated with" for observational evidence; never claim causation unless an RCT shows it.
- Mention conflicting findings and the main limitation/uncertainty explicitly.
- Do not add any fact, number or citation that is not in the evidence."""


def drop_ungrounded_sentences(answer: str, evidence_lines: list[str]) -> tuple[str, list[str]]:
    """Remove answer sentences whose numbers do not occur in the evidence for the labels they cite."""
    sentences = re.split(r"(?<=[.!?])\s+(?!\[P\d)|(?<=\])\s+(?=[A-Z])", answer)
    kept, dropped = [], []
    for s in sentences:
        cited = re.findall(r"\[P\d+\]", s)
        source = " ".join(ln for ln in evidence_lines if not cited or any(c in ln for c in cited))
        text = re.sub(r"\[P\d+\]|\b\d+\s+(?=(?:\w+\s+)?(?:studies|publications|papers|reviews|trials)\b)", " ", s)
        (kept if all(number_in_source(n, source) for n in numbers_in(text)) else dropped).append(s)
    if not dropped:
        return answer, []
    if not kept:
        return answer, ["The answer contains numbers that could not be traced to the cited evidence; check them "
                        "against the claims below."]
    return " ".join(kept), [f"Removed {len(dropped)} answer sentence(s) with numbers not found in the cited evidence."]


def generate_answer(llm: JSONLLM, question: str, syn: Synthesis, labels: dict[str, str],
                    rec_by: dict[str, EvidenceRecord], strength: str) -> tuple[str, list[str]]:
    lines = []
    for title, themes in (("REPLICATED ACROSS STUDIES", syn.multi_study_findings),
                          ("SINGLE-STUDY FINDINGS", syn.single_study_findings),
                          ("CONFLICTING FINDINGS", syn.conflicts)):
        if not themes:
            continue
        lines.append(title + ":")
        for t in themes[:8]:
            cites = "".join(f"[{labels[p]}]" for p in t.publication_ids)
            cats = ", ".join(c.replace("_", " ") for c in t.study_categories)
            # a conflict's note lists every study's finding; other notes only qualify the statement
            body = t.note if t.support == "conflicting" else f"{t.statement} {t.note or ''}".strip()
            lines.append(f"- {body} {cites} (study type: {cats})")
    if syn.evidence_gaps:
        lines.append("EVIDENCE GAPS: " + " ".join(syn.evidence_gaps[:3]))
    lines.append(f"OVERALL EVIDENCE STRENGTH (rule-based): {strength}")
    allowed = set(labels.values())
    warnings: list[str] = []
    try:
        answer = llm.text(ANSWER_PROMPT, f"QUESTION: {question}\n\nEVIDENCE:\n" + "\n".join(lines), max_tokens=450)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Answer generation failed ({exc}); showing the evidence list instead.")
        answer = " ".join(f"{t.statement} " + "".join(f"[{labels[p]}]" for p in t.publication_ids)
                          for t in (syn.multi_study_findings + syn.single_study_findings)[:6])
    # remove citations to labels that do not exist (fabricated citations)
    bad = sorted({c for c in re.findall(r"\[(P\d+)\]", answer) if c not in allowed})
    if bad:
        warnings.append(f"Removed citation(s) to non-existent sources: {', '.join(bad)}.")
        answer = re.sub(r"\[(P\d+)\]", lambda m: m.group(0) if m.group(1) in allowed else "", answer)
    answer = re.sub(r"^\s*(answer|here is.*?):\s*", "", answer, flags=re.I).strip()
    answer, w = drop_ungrounded_sentences(answer, lines)
    warnings += w
    uncited = [s for s in re.split(r"(?<=[.!?])\s+", answer) if len(s) > 30 and not re.search(r"\[P\d+\]", s)]
    if uncited:
        warnings.append(f"{len(uncited)} sentence(s) of the answer carry no citation; treat them as "
                        "connective text, not evidence.")
    return answer, warnings


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
class Orchestrator:
    def __init__(self, llm: JSONLLM, discovery: Optional[LiteratureDiscoveryAgent] = None,
                 extraction: Optional[EvidenceExtractionAgent] = None,
                 verification: Optional[EvidenceVerificationAgent] = None,
                 embed=retrieval.Embedder.encode):
        self.llm = llm
        self.discovery = discovery or LiteratureDiscoveryAgent(llm)
        self.extraction = extraction or EvidenceExtractionAgent(llm)
        self.verification = verification or EvidenceVerificationAgent(llm)
        self.embed = embed
        self.graph = self._build()

    # each node receives (state, config); progress callback lives in config
    @staticmethod
    def _progress(config) -> Progress:
        return (config or {}).get("configurable", {}).get("progress") or (lambda *a: None)

    def _discover(self, state: ResearchState, config=None) -> dict:
        prog = self._progress(config)
        rnd = state.get("round", 0) + 1
        prog("discovery", "running", f"Search round {rnd}: understanding question and querying "
                                     "PubMed + Europe PMC")
        plan, concepts, pubs, warns = self.discovery.run(
            state["question"], state["max_papers"], rnd, state.get("concepts"), state["use_full_text"])
        merged = retrieval.deduplicate(state.get("publications", []) + pubs)
        merged = select_publications(merged, state["max_papers"])
        ft = sum(p.full_text_retrieved for p in merged)
        prog("discovery", "running" if len(merged) < MIN_PUBLICATIONS and rnd < MAX_SEARCH_ROUNDS else "done",
             f"{len(merged)} relevant publication(s) after round {rnd} ({ft} with open-access full text)")
        return {"round": rnd, "concepts": concepts, "plan": plan, "publications": merged,
                "warnings": state.get("warnings", []) + warns}

    def _route_after_discover(self, state: ResearchState) -> str:
        n = len(state.get("publications", []))
        if n < MIN_PUBLICATIONS and state["round"] < MAX_SEARCH_ROUNDS:
            return "refine"
        return "extract" if n else "report"

    def _refine(self, state: ResearchState, config=None) -> dict:
        self._progress(config)("discovery", "running",
                               f"Only {len(state.get('publications', []))} paper(s) found - broadening the search")
        return {"warnings": state.get("warnings", []) +
                [f"Search round {state['round']} returned too few papers; query was broadened."]}

    def _extract(self, state: ResearchState, config=None) -> dict:
        prog = self._progress(config)
        out = []
        pubs = state["publications"]
        for i, p in enumerate(pubs, 1):
            prog("extraction", "running", f"Paper {i}/{len(pubs)}: {p.title[:80]}")
            out.append(self.extraction.run(p))
        n_claims = sum(len(e.claims) for e in out)
        failed = [e.publication_id for e in out if e.extraction_error]
        prog("extraction", "done", f"{n_claims} claim(s) from {len(out)} paper(s)" +
             (f"; {len(failed)} paper(s) could not be processed" if failed else ""))
        warns = [f"Extraction problem for {e.publication_id}: {e.extraction_error}" for e in out if e.extraction_error]
        return {"evidence": out, "warnings": state.get("warnings", []) + warns}

    @staticmethod
    def _route_after_extract(state: ResearchState) -> str:
        return "verify" if any(e.claims for e in state.get("evidence", [])) else "report"

    def _verify(self, state: ResearchState, config=None) -> dict:
        prog = self._progress(config)
        pub_by = {p.id: p for p in state["publications"]}
        out: list[VerificationResult] = []
        recs = [e for e in state["evidence"] if e.claims]
        for i, e in enumerate(recs, 1):
            prog("verification", "running", f"Paper {i}/{len(recs)}: re-reading source for "
                                            f"{len(e.claims)} claim(s)")
            out.extend(self.verification.verify_publication(pub_by[e.publication_id], e))
        c = Counter(v.status.value for v in out)
        prog("verification", "done", ", ".join(f"{k.replace('_', ' ').lower()}: {n}" for k, n in c.items()))
        return {"verifications": out}

    @staticmethod
    def _route_after_verify(state: ResearchState) -> str:
        return "synthesize" if any(v.status in USABLE for v in state.get("verifications", [])) else "report"

    def _labels(self, state: ResearchState) -> dict[str, str]:
        return {p.id: f"P{i}" for i, p in enumerate(state.get("publications", []), 1)}

    def _synthesize(self, state: ResearchState, config=None) -> dict:
        prog = self._progress(config)
        prog("synthesis", "running", "Grouping verified claims across studies")
        syn = synthesize(state["publications"], state["evidence"], state["verifications"],
                         self._labels(state), embed=self.embed)
        prog("synthesis", "done", f"{len(syn.multi_study_findings)} replicated, "
                                  f"{len(syn.single_study_findings)} single-study, {len(syn.conflicts)} conflicting")
        return {"synthesis": syn}

    def _report(self, state: ResearchState, config=None) -> dict:
        prog = self._progress(config)
        labels = self._labels(state)
        pubs, evidence = state.get("publications", []), state.get("evidence", [])
        verifs = state.get("verifications", [])
        warnings = list(state.get("warnings", []))
        syn = state.get("synthesis")
        if syn is None:  # an early-exit route was taken: mark the stages that did not run
            if not pubs:
                prog("extraction", "skipped", "Skipped: no publications found")
            if not verifs:
                prog("verification", "skipped", "Skipped: no claims to verify")
            prog("synthesis", "skipped", "Skipped: no verified evidence to compare")
            syn = synthesize(pubs, evidence, verifs, labels, embed=self.embed) if pubs else Synthesis()
        prog("report", "running", "Writing evidence-grounded answer")
        strength, reason = evidence_strength(evidence, verifs, syn)
        if strength == "insufficient":
            answer = ("The available evidence is insufficient to answer this question reliably. "
                      + (f"{len(pubs)} publication(s) were retrieved, but none of the extracted claims "
                         "could be verified against the original sources." if pubs else
                         "No relevant publications with abstracts were found in PubMed or Europe PMC, "
                         "even after broadening the search."))
        else:
            answer, w = generate_answer(self.llm, state["question"], syn, labels,
                                        {e.publication_id: e for e in evidence}, strength)
            warnings += w
        stats = {
            "publications": len(pubs),
            "full_text": sum(p.full_text_retrieved for p in pubs),
            "abstract_only": sum(p.text_basis == "abstract" for p in pubs),
            "claims": len(verifs),
            "search_rounds": state.get("round", 0),
            **{s.value.lower(): sum(v.status == s for v in verifs) for s in VerificationStatus},
        }
        report = ResearchReport(
            question=state["question"], answer=answer, evidence_strength=strength,
            evidence_strength_reason=reason, search_plan=state.get("plan"), publications=pubs,
            evidence=evidence, verifications=verifs, synthesis=syn, citation_labels=labels,
            warnings=list(dict.fromkeys(warnings)), stats=stats, model=getattr(self.llm, "name", ""))
        prog("report", "done", f"Evidence strength: {strength}")
        return {"report": report}

    def _build(self):
        g = StateGraph(ResearchState)
        g.add_node("discover", self._discover)
        g.add_node("refine", self._refine)
        g.add_node("extract", self._extract)
        g.add_node("verify", self._verify)
        g.add_node("synthesize", self._synthesize)
        g.add_node("report", self._report)
        g.set_entry_point("discover")
        g.add_conditional_edges("discover", self._route_after_discover,
                                {"refine": "refine", "extract": "extract", "report": "report"})
        g.add_edge("refine", "discover")
        g.add_conditional_edges("extract", self._route_after_extract, {"verify": "verify", "report": "report"})
        g.add_conditional_edges("verify", self._route_after_verify,
                                {"synthesize": "synthesize", "report": "report"})
        g.add_edge("synthesize", "report")
        g.add_edge("report", END)
        return g.compile()

    def run(self, question: str, max_papers: int = 6, use_full_text: bool = True,
            progress: Optional[Progress] = None) -> ResearchReport:
        init: ResearchState = {"question": question, "max_papers": max_papers,
                               "use_full_text": use_full_text, "round": 0, "publications": [],
                               "warnings": []}
        final = self.graph.invoke(init, config={"configurable": {"progress": progress},
                                                "recursion_limit": 25})
        return final["report"]
