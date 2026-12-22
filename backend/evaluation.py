"""Evaluation: metrics, baselines and the benchmark runner.

    python -m backend.evaluation verification   # claim-verification benchmark (+ LLM-only ablation)
    python -m backend.evaluation retrieval      # discovery agent vs. plain PubMed search
    python -m backend.evaluation answers        # Basic LLM vs. conventional RAG vs. full system

Results are written to data/benchmark/results/*.json. Final-answer correctness and
completeness need human scoring (see the `human_scores` placeholders in the output).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

from . import retrieval
from .schemas import Claim, VerificationStatus

BENCH = Path(__file__).resolve().parent.parent / "data" / "benchmark"
RESULTS = BENCH / "results"
STATUSES = [s.value for s in VerificationStatus]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    return sum(r in relevant for r in top) / k if k else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> Optional[float]:
    if not relevant:
        return None
    return sum(r in relevant for r in retrieved[:k]) / len(relevant)


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def prf1(predicted: Iterable[str], gold: Iterable[str]) -> dict:
    """Set-based precision/recall/F1 (used for extracted field values)."""
    norm = lambda s: re.sub(r"[^a-z0-9.%]", "", s.lower())  # noqa: E731
    p, g = {norm(x) for x in predicted}, {norm(x) for x in gold}
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def numeric_accuracy(predicted: dict[str, Optional[float]], gold: dict[str, Optional[float]],
                     tol: float = 1e-6) -> float:
    """Fraction of gold numeric fields reproduced exactly (None must stay None)."""
    if not gold:
        return 0.0
    ok = 0
    for k, g in gold.items():
        v = predicted.get(k)
        ok += (g is None and v is None) or (g is not None and v is not None and abs(float(v) - float(g)) <= tol)
    return ok / len(gold)


def classification_report(gold: list[str], pred: list[str], labels: list[str] = STATUSES) -> dict:
    n = len(gold)
    out = {"n": n, "accuracy": sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0, "per_class": {}}
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out["per_class"][lab] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
                                 "support": tp + fn}
        if tp + fn:
            f1s.append(f1)
    out["macro_f1"] = sum(f1s) / len(f1s) if f1s else 0.0
    # the safety-relevant question: how often is a bad claim accepted as VERIFIED?
    bad = [i for i, g in enumerate(gold) if g in ("CONTRADICTED", "UNSUPPORTED")]
    out["false_acceptance_rate"] = (sum(pred[i] == "VERIFIED" for i in bad) / len(bad)) if bad else 0.0
    return out


_CITE = re.compile(r"\[(P\d+)\]")


def citation_metrics(answer: str, labels: set[str], source_texts: dict[str, str]) -> dict:
    """Automatic citation-quality proxies.

    * citation_validity: cited labels that refer to a real retrieved source
    * sentence_coverage (completeness): share of substantive sentences carrying >=1 citation
    * numeric_grounding: numbers in cited sentences that appear in the cited source(s)
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])", answer) if len(s) > 30]
    cites = _CITE.findall(answer)
    valid = [c for c in cites if c in labels]
    cited_sents = [s for s in sentences if _CITE.search(s)]
    from .agents import number_in_source, numbers_in

    nums_total = nums_ok = 0
    for s in cited_sents:
        text = " ".join(source_texts.get(c, "") for c in _CITE.findall(s))
        for n in numbers_in(_CITE.sub("", s)):
            nums_total += 1
            nums_ok += number_in_source(n, text)
    all_nums = len(numbers_in(_CITE.sub("", answer)))
    return {
        "citations": len(cites),
        "citation_validity": len(valid) / len(cites) if cites else None,
        "sentence_coverage": len(cited_sents) / len(sentences) if sentences else 0.0,
        "numbers_in_answer": all_nums,
        "numeric_grounding": nums_ok / nums_total if nums_total else None,
        "ungrounded_numbers": all_nums - nums_ok,
    }


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
BASIC_PROMPT = "You are a biomedical expert. Answer the research question about Alzheimer's disease in 4-7 sentences."
RAG_PROMPT = ("Answer the research question using the retrieved passages. Cite passages with their source "
              "label, e.g. [P1]. Answer in 4-7 sentences.")


class BasicLLMBaseline:
    name = "basic_llm"

    def __init__(self, llm):
        self.llm = llm

    def run(self, question: str, **_) -> dict:
        return {"answer": self.llm.text(BASIC_PROMPT, question), "labels": set(), "sources": {}}


class ConventionalRAGBaseline:
    """Plain PubMed/Europe PMC search on the raw question -> chunk -> FAISS top-k -> one LLM call.
    No query expansion, no structured extraction, no verification."""
    name = "conventional_rag"

    def __init__(self, llm, k_passages: int = 8):
        self.llm, self.k = llm, k_passages

    def retrieve(self, question: str, max_papers: int = 6, use_full_text: bool = True):
        terms = " AND ".join(f'"{t}"' for t in retrieval.query_terms(question)[:4])
        pubs, _ = retrieval.search_literature(f'"Alzheimer disease" AND {terms}' if terms else question)
        pubs = pubs[:max_papers]  # source-native relevance order, no re-ranking
        if use_full_text:
            pubs = [retrieval.attach_full_text(p) for p in pubs]
        return pubs

    def run(self, question: str, max_papers: int = 6, use_full_text: bool = True) -> dict:
        pubs = self.retrieve(question, max_papers, use_full_text)
        labels = {p.id: f"P{i}" for i, p in enumerate(pubs, 1)}
        passages, tags = [], []
        for p in pubs:
            passages += p.passages
            tags += [labels[p.id]] * len(p.passages)
        index = retrieval.PassageIndex(passages, tags)
        hits = index.search(question, self.k)
        ctx = "\n".join(f"[{tag}] {p.text}" for p, tag, _ in hits)
        answer = self.llm.text(RAG_PROMPT, f"QUESTION: {question}\n\nPASSAGES:\n{ctx}") if hits else \
            "No literature was retrieved."
        return {"answer": answer, "labels": set(labels.values()),
                "sources": {labels[p.id]: " ".join(x.text for x in p.passages) for p in pubs},
                "retrieved": [p.pmid for p in pubs if p.pmid]}


class ProposedSystem:
    name = "bioresearch_intelligence"

    def __init__(self, llm):
        from .orchestrator import Orchestrator

        self.orch = Orchestrator(llm)

    def run(self, question: str, max_papers: int = 6, use_full_text: bool = True) -> dict:
        r = self.orch.run(question, max_papers, use_full_text)
        inv = {v: k for k, v in r.citation_labels.items()}
        return {"answer": r.answer, "labels": set(r.citation_labels.values()),
                "sources": {lab: " ".join(x.text for x in next(p for p in r.publications if p.id == pid).passages)
                            for lab, pid in inv.items()},
                "retrieved": [p.pmid for p in r.publications if p.pmid],
                "evidence_strength": r.evidence_strength, "stats": r.stats, "warnings": r.warnings}


# --------------------------------------------------------------------------- #
# Runners
# --------------------------------------------------------------------------- #
LLM_ONLY_VERIFY = ("For each numbered CLAIM decide whether the ABSTRACT supports it. Return JSON "
                   "{\"results\": [{\"claim\": <number>, \"status\": one of VERIFIED, PARTIALLY_VERIFIED, "
                   "UNSUPPORTED, CONTRADICTED}]}.")


def run_verification(llm) -> dict:
    """Agent vs. ablations on claims.json. One agent call and one ablation call per paper
    (free-tier request budgets), so 2 x 3 = 6 LLM calls for the 21-claim benchmark."""
    from .agents import EvidenceVerificationAgent, classify_study

    bench = json.loads((BENCH / "claims.json").read_text(encoding="utf-8"))
    pmids = sorted({c["pmid"] for c in bench["claims"]})
    pubs = {p.pmid: p for p in retrieval.pubmed_fetch(pmids)}
    agent = EvidenceVerificationAgent(llm, batch_size=8)
    rows = []
    for pm in pmids:
        pub, items = pubs[pm], [c for c in bench["claims"] if c["pmid"] == pm]
        observational = classify_study(pub, None) in ("human_observational", "human_other")
        t0 = time.time()
        res = agent.verify_claims([Claim(id=c["id"], publication_id=pub.id, statement=c["claim"]) for c in items],
                                  pub, retrieval.PassageIndex(pub.passages),
                                  " ".join(p.text for p in pub.passages), observational)
        try:  # ablation: whole abstract, no retrieval, no rules
            listing = "\n".join(f"CLAIM {i}: {c['claim']}" for i, c in enumerate(items, 1))
            data = llm.json(LLM_ONLY_VERIFY, f"{listing}\n\nABSTRACT:\n{pub.abstract}", max_tokens=400)
            only = {r.get("claim"): str(r.get("status", "")).upper() for r in data.get("results", [])}
        except Exception:  # noqa: BLE001
            only = {}
        secs = round((time.time() - t0) / len(items), 1)
        for i, (c, r) in enumerate(zip(items, res), 1):
            lo = only.get(i, "UNVERIFIABLE")
            rows.append({**c, "pred": r.status.value, "llm_raw": r.llm_status.value if r.llm_status else None,
                         "llm_only": lo if lo in STATUSES else "UNVERIFIABLE",
                         "explanation": r.explanation, "seconds_per_claim": secs})
            print(f"{c['id']:>3} gold={c['gold']:<19} agent={rows[-1]['pred']:<19} llm_only={rows[-1]['llm_only']}")
    gold = [r["gold"] for r in rows]
    return {"benchmark": "claims.json", "model": llm.name, "rows": rows,
            "agent": classification_report(gold, [r["pred"] for r in rows]),
            "agent_without_rules": classification_report(gold, [r["llm_raw"] or "UNVERIFIABLE" for r in rows]),
            "llm_only_baseline": classification_report(gold, [r["llm_only"] for r in rows]),
            "by_kind": {k: Counter(r["pred"] == r["gold"] for r in rows if r["kind"] == k)[True] /
                        sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})}}


def run_retrieval(llm, k: int = 6) -> dict:
    from .agents import LiteratureDiscoveryAgent

    qs = json.loads((BENCH / "questions.json").read_text(encoding="utf-8"))["questions"]
    jpath = BENCH / "relevance_judgments.json"
    judgments = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else {}
    agent, rag = LiteratureDiscoveryAgent(llm), ConventionalRAGBaseline(llm)
    out = {"k": k, "model": llm.name, "questions": []}
    for q in qs:
        _, _, pubs, _ = agent.run(q["question"], k, 1, use_full_text=False)
        systems = {"discovery_agent": [p.pmid for p in pubs if p.pmid],
                   "plain_search": rag.retrieve(q["question"], k, use_full_text=False)}
        systems["plain_search"] = [p.pmid for p in systems["plain_search"] if p.pmid]
        judged = {pm: rel for pm, rel in judgments.get(q["id"], {}).items() if not pm.startswith("_")}
        relevant = {pm for pm, rel in judged.items() if rel} | set(q["known_relevant_pmids"])
        row = {"id": q["id"], "question": q["question"], "systems": {}}
        for name, got in systems.items():
            unjudged = [pm for pm in got if pm not in judged and pm not in q["known_relevant_pmids"]]
            row["systems"][name] = {
                "retrieved": got, "unjudged": unjudged,
                f"precision@{k}": precision_at_k(got, relevant, k) if got else None,
                f"recall@{k}_pooled": recall_at_k(got, relevant, k),
                "mrr": mrr(got, relevant),
                "known_landmarks_found": [pm for pm in q["known_relevant_pmids"] if pm in got]}
        out["questions"].append(row)
        print(json.dumps(row, indent=1)[:1500])
    return out


def score_retrieval(k: int = 6) -> dict:
    """Re-score saved retrieval results against relevance_judgments.json (no LLM calls)."""
    out = json.loads((RESULTS / "retrieval.json").read_text(encoding="utf-8"))
    judgments = json.loads((BENCH / "relevance_judgments.json").read_text(encoding="utf-8"))
    qs = {q["id"]: q for q in json.loads((BENCH / "questions.json").read_text(encoding="utf-8"))["questions"]}
    summary: dict[str, list] = {}
    for row in out["questions"]:
        judged = {pm: rel for pm, rel in judgments.get(row["id"], {}).items() if not pm.startswith("_")}
        relevant = {pm for pm, rel in judged.items() if rel} | set(qs[row["id"]]["known_relevant_pmids"])
        # pooled recall: relevant = every judged-relevant paper retrieved by ANY system
        for name, m in row["systems"].items():
            got = m["retrieved"]
            m.update({f"precision@{k}": precision_at_k(got, relevant, k) if relevant else None,
                      f"recall@{k}_pooled": recall_at_k(got, relevant, k), "mrr": mrr(got, relevant) if relevant else None,
                      "unjudged": [pm for pm in got if pm not in judged and pm not in relevant]})
            if relevant:
                summary.setdefault(name, []).append(m)
    out["mean_over_questions_with_relevant_papers"] = {
        name: {met: round(sum(x[met] or 0 for x in ms) / len(ms), 3) for met in (f"precision@{k}", f"recall@{k}_pooled", "mrr")}
        for name, ms in summary.items()}
    out["judgments"] = "relevance_judgments.json (developer-judged from titles/abstracts, not expert-reviewed)"
    return out


def run_answers(llm, question_ids: Optional[list[str]] = None, max_papers: int = 5) -> dict:
    qs = json.loads((BENCH / "questions.json").read_text(encoding="utf-8"))["questions"]
    if question_ids:
        qs = [q for q in qs if q["id"] in question_ids]
    systems = [BasicLLMBaseline(llm), ConventionalRAGBaseline(llm), ProposedSystem(llm)]
    out = {"model": llm.name, "questions": []}
    for q in qs:
        row = {"id": q["id"], "question": q["question"], "systems": {}}
        for s in systems:
            t0 = time.time()
            res = s.run(q["question"], max_papers=max_papers)
            m = citation_metrics(res["answer"], res["labels"], res["sources"])
            row["systems"][s.name] = {"answer": res["answer"], "seconds": round(time.time() - t0, 1), **m,
                                      **{k: v for k, v in res.items() if k in ("evidence_strength", "stats", "warnings", "retrieved")},
                                      "human_scores": {"correctness": None, "completeness": None,
                                                       "evidence_coverage": None}}
            print(f"{q['id']} {s.name}: {row['systems'][s.name]['seconds']}s  "
                  f"validity={m['citation_validity']} coverage={m['sentence_coverage']:.2f} "
                  f"ungrounded_numbers={m['ungrounded_numbers']}")
            RESULTS.mkdir(parents=True, exist_ok=True)  # save progress after every system
            (RESULTS / "answers.partial.json").write_text(
                json.dumps({**out, "questions": out["questions"] + [row]}, indent=2, default=list), encoding="utf-8")
        out["questions"].append(row)
    return out


def main(argv=None):
    from dotenv import load_dotenv

    from .agents import ChatLLM

    load_dotenv()

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["verification", "retrieval", "retrieval-score", "answers"])
    ap.add_argument("--questions", nargs="*", help="question ids for the answers task")
    ap.add_argument("--max-papers", type=int, default=5)
    args = ap.parse_args(argv)
    if args.task == "retrieval-score":
        result = score_retrieval()
        (RESULTS / "retrieval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["mean_over_questions_with_relevant_papers"], indent=1))
        return
    llm = ChatLLM()
    result = {"verification": lambda: run_verification(llm),
              "retrieval": lambda: run_retrieval(llm),
              "answers": lambda: run_answers(llm, args.questions, args.max_papers)}[args.task]()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{args.task}.json"
    path.write_text(json.dumps(result, indent=2, default=list), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    sys.exit(main())
