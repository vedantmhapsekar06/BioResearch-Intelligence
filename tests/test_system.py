"""Unit + integration tests. Run offline: the LLM, literature APIs and the
embedding model are replaced by deterministic fakes, so these tests check the
system's logic (routing, schemas, verification rules, no fabrication)."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from backend import retrieval
from backend.agents import (EvidenceExtractionAgent, EvidenceVerificationAgent, LiteratureDiscoveryAgent,
                            classify_study, numbers_in)
from backend.evaluation import citation_metrics, classification_report, mrr, precision_at_k, prf1, recall_at_k
from backend.orchestrator import Orchestrator, polarity
from backend.schemas import (Claim, EvidenceRecord, Passage, Publication, ResearchQuestion,
                             VerificationChecks, VerificationStatus as VS)


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
def fake_embed(texts):
    """Hashed bag-of-words embedding: similar wording -> similar vectors."""
    out = np.zeros((len(texts), 256), dtype="float32")
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


class FakeIndex:
    def __init__(self, passages, tags=None):
        self.passages = passages
        self.vecs = fake_embed([p.text for p in passages]) if passages else None

    def search(self, query, k=5):
        if not self.passages:
            return []
        sims = self.vecs @ fake_embed([query])[0]
        order = np.argsort(-sims)[:k]
        return [(self.passages[i], "", float(sims[i])) for i in order]


class FakeLLM:
    """Responds by prompt type. `verify` maps a substring of a claim to a status."""
    name = "fake-llm"

    def __init__(self, extraction=None, verify=None, fail_extraction=False):
        self.extraction = extraction or {}
        self.verify = verify or {}
        self.fail_extraction = fail_extraction
        self.calls = Counter_()

    def json(self, system, user, max_tokens=None):
        if "information specialist" in system:
            self.calls["discovery"] += 1
            return {"concepts": [{"term": "amyloid-beta", "synonyms": ["amyloid beta"]},
                                 {"term": "cognitive decline", "synonyms": []}]}
        if "evidence-extraction" in system:
            self.calls["extraction"] += 1
            if self.fail_extraction:
                raise ValueError("bad json")
            title = re.search(r"TITLE: (.*)", user).group(1)
            return self.extraction.get(title, {"claims": []})
        if "fact-checker" in system:
            self.calls["verification"] += 1
            results = []
            for n, claim in re.findall(r"^CLAIM (\d+): (.*)$", user, re.M):
                status = next((st for key, st in self.verify.items() if key in claim), "UNSUPPORTED")
                results.append({"claim": int(n), "status": status, "passage": 1 if status != "UNSUPPORTED" else 0,
                                "explanation": "fake judgement", "corrected_interpretation": None})
            return {"results": results}
        raise AssertionError(f"unexpected prompt: {system[:60]}")

    def text(self, system, user, max_tokens=None):
        labels = sorted(set(re.findall(r"\[P\d+\]", user)))
        return f"Evidence indicates an association between amyloid and decline {''.join(labels)}. " \
               f"A fabricated source also says so [P99]."


class Counter_(dict):
    def __missing__(self, k):
        return 0


def make_pub(pid, title, abstract, full_text=None, ptypes=None, doi=None):
    passages = [Passage(text=s, location="Abstract") for s in retrieval.split_sentences(abstract)] if abstract else []
    if full_text:
        passages += [Passage(text=full_text, location="Full text: Results ¶1")]
    return Publication(id=f"PMID:{pid}", pmid=pid, title=title, abstract=abstract, doi=doi,
                       publication_types=ptypes or ["Journal Article"], passages=passages,
                       full_text_retrieved=bool(full_text), full_text_available=bool(full_text),
                       source_db=["pubmed"])


AMY1 = make_pub("1", "Amyloid PET and cognition cohort",
                "In this prospective cohort of 412 older adults, higher amyloid-beta burden was associated with "
                "faster cognitive decline over 6 years (beta = -0.12, p = 0.003). Associations were independent of APOE.")
AMY2 = make_pub("2", "Amyloid burden predicts memory decline",
                "This longitudinal study of 230 participants found that higher amyloid-beta burden was associated "
                "with faster cognitive decline in episodic memory. Results were adjusted for age.",
                full_text="Amyloid-positive participants declined faster on memory tests (p < 0.001).")
AMY3 = make_pub("3", "No amyloid effect on cognition in oldest old",
                "In a cross-sectional cohort of 95 participants aged over 90, amyloid-beta burden was not associated "
                "with cognitive decline. Sample was small.")

EXTRACTION = {
    AMY1.title: {"study_design": "prospective cohort", "population": "older adults", "sample_size": 412,
                 "biomarkers": ["amyloid PET"], "limitations": ["single site"],
                 "claims": [{"statement": "Higher amyloid-beta burden was associated with faster cognitive decline.",
                             "type": "finding",
                             "quote": "higher amyloid-beta burden was associated with faster cognitive decline"}]},
    AMY2.title: {"study_design": "longitudinal study", "sample_size": "Not reported",
                 "claims": [{"statement": "Higher amyloid-beta burden was associated with faster cognitive decline in memory.",
                             "type": "finding", "quote": "made-up quote that is not in the paper"}]},
    AMY3.title: {"study_design": "cross-sectional", "sample_size": 95,
                 "claims": [{"statement": "Amyloid-beta burden was not associated with cognitive decline in the oldest old.",
                             "type": "finding", "quote": "amyloid-beta burden was not associated"}]},
}


def fake_search_factory(pubs_by_round):
    calls = {"n": 0}

    def search(query):
        calls["n"] += 1
        pubs = pubs_by_round[min(calls["n"], len(pubs_by_round)) - 1]
        return [p.model_copy(deep=True) for p in pubs], []
    return search, calls


def fake_rank(question, pubs, keywords):
    for p in pubs:
        p.relevance_score = 0.8
    return pubs


def build_orchestrator(llm, pubs_by_round):
    search, calls = fake_search_factory(pubs_by_round)
    disc = LiteratureDiscoveryAgent(llm, search_fn=search, rank_fn=fake_rank, full_text_fn=lambda p: p)
    orch = Orchestrator(llm, discovery=disc, verification=EvidenceVerificationAgent(llm, index_factory=FakeIndex),
                        embed=fake_embed)
    return orch, calls


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
def test_question_validation():
    assert ResearchQuestion(question="  What   is amyloid doing? ").question == "What is amyloid doing?"
    with pytest.raises(Exception):
        ResearchQuestion(question="short")


@pytest.mark.parametrize("raw,expected", [("Not reported", None), ("1,795", 1795), (None, None),
                                          ("unknown", None), (0, None), (412, 412)])
def test_sample_size_normalisation(raw, expected):
    # scenario 5: missing sample size must become null, never a guess
    assert EvidenceRecord(publication_id="x", sample_size=raw).sample_size == expected


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def test_deduplication_merges_sources():
    # scenario 9: duplicate publications from PubMed and Europe PMC
    a = Publication(id="PMID:9", pmid="9", title="Tau and memory", abstract="short", source_db=["pubmed"])
    b = Publication(id="PMC:PMC1", pmcid="PMC1", title="Tau and Memory.", abstract="a much longer abstract text",
                    full_text_available=True, source_db=["europepmc"])
    c = Publication(id="PMID:10", pmid="10", doi="10.1/X", title="Other", source_db=["pubmed"])
    d = Publication(id="EPMC:1", doi="10.1/x", title="Other paper title variant", source_db=["europepmc"])
    out = retrieval.deduplicate([a, b, c, d])
    assert len(out) == 2
    assert out[0].source_db == ["europepmc", "pubmed"] and out[0].pmcid == "PMC1" and out[0].full_text_available
    assert out[0].abstract == "a much longer abstract text"


def test_pubmed_xml_parsing():
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
      <Journal><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue><Title>J Alz</Title></Journal>
      <ArticleTitle>Test title</ArticleTitle><Abstract>
      <AbstractText Label="RESULTS">We enrolled 50 patients. Tau rose by 10%.</AbstractText></Abstract>
      <AuthorList><Author><LastName>Doe</LastName><Initials>J</Initials></Author></AuthorList>
      <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList></Article>
      </MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/abc</ArticleId>
      <ArticleId IdType="pmc">PMC77</ArticleId></ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"""
    p = retrieval.parse_pubmed_xml(xml)[0]
    assert (p.pmid, p.year, p.doi, p.pmcid, p.authors) == ("123", 2021, "10.1/abc", "PMC77", ["Doe J"])
    assert p.passages[0].location == "Abstract: Results"


def test_jats_parsing_keeps_section_locations():
    xml = ("<article><body><sec><title>Results</title><p>Amyloid was higher in cases. It rose by 20%.</p>"
           "<sec><title>Subgroup</title><p>Effect persisted in APOE4 carriers.</p></sec></sec></body></article>")
    ps = retrieval.parse_jats(xml)
    assert ps[0].location == "Full text: Results ¶1"
    assert ps[-1].location == "Full text: Results > Subgroup ¶1"


def test_full_text_unavailable_is_flagged(monkeypatch):
    # scenario 4: full text unavailable -> abstract-only basis, never claimed as full text
    monkeypatch.setattr(retrieval, "fetch_full_text", lambda p: [])
    p = retrieval.attach_full_text(make_pub("5", "t", "An abstract sentence that is long enough.").model_copy(
        update={"pmcid": "PMC5"}))
    assert not p.full_text_retrieved and p.text_basis == "abstract"


# --------------------------------------------------------------------------- #
# Agents
# --------------------------------------------------------------------------- #
def test_numbers_and_study_classification():
    assert numbers_in("n = 1,795; difference -0.45 (P<0.001) in 2022, 26.4%") == ["1795", "-0.45", "0.001", "26.4%"]
    assert classify_study(make_pub("1", "Lecanemab", "A randomized placebo-controlled trial."), None) == "human_rct"
    assert classify_study(make_pub("1", "APP/PS1 mice", "Transgenic mice showed plaques."), None) == "animal"
    assert classify_study(AMY1, None) == "human_observational"


def test_extraction_marks_missing_values_and_failures():
    llm = FakeLLM(extraction=EXTRACTION)
    rec = EvidenceExtractionAgent(llm).run(AMY2)
    assert rec.sample_size is None and rec.source_basis == "full_text"
    assert rec.claims[0].quote_location is None  # fabricated quote is not located
    rec1 = EvidenceExtractionAgent(llm).run(AMY1)
    assert any(c.claim_type == "sample_size" for c in rec1.claims)
    failed = EvidenceExtractionAgent(FakeLLM(fail_extraction=True)).run(AMY1)
    assert failed.extraction_error and failed.claims == []


def _verify(statement, pub, llm_status, observational=False):
    llm = FakeLLM(verify={statement[:20]: llm_status})
    agent = EvidenceVerificationAgent(llm, index_factory=FakeIndex)
    claim = Claim(id="c", publication_id=pub.id, statement=statement)
    return agent.verify_claim(claim, pub, FakeIndex(pub.passages), " ".join(p.text for p in pub.passages),
                              observational)


def test_incorrect_number_is_contradicted_even_if_llm_agrees():
    # scenario 6: incorrect numerical extraction
    r = _verify("The cohort included 999 older adults.", AMY1, "VERIFIED")
    assert r.status == VS.CONTRADICTED and r.checks.numbers_missing_from_source == ["999"]
    assert r.llm_status == VS.VERIFIED  # the rule overrode the model


def test_correct_number_verified():
    r = _verify("The cohort included 412 older adults.", AMY1, "VERIFIED")
    assert r.status == VS.VERIFIED and r.supporting_passage and r.source_location == "Abstract"
    assert "abstract only" in r.explanation


def test_unsupported_claim():
    # scenario 7
    r = _verify("Amyloid lowering therapy improved sleep architecture.", AMY1, "UNSUPPORTED")
    assert r.status == VS.UNSUPPORTED


def test_causal_overclaim_on_observational_study_is_downgraded():
    r = _verify("Amyloid-beta burden causes faster cognitive decline.", AMY1, "VERIFIED", observational=True)
    assert r.status == VS.PARTIALLY_VERIFIED
    assert "associated with" in r.corrected_interpretation


def test_no_source_text_is_unverifiable():
    pub = Publication(id="PMID:7", pmid="7", title="No abstract")
    rec = EvidenceRecord(publication_id=pub.id, claims=[Claim(id="x", publication_id=pub.id, statement="Something.")])
    out = EvidenceVerificationAgent(FakeLLM(), index_factory=FakeIndex).verify_publication(pub, rec)
    assert out[0].status == VS.UNVERIFIABLE


def test_reconcile_never_upgrades():
    checks = VerificationChecks(retrieval_similarity=0.9)
    for s in (VS.UNSUPPORTED, VS.CONTRADICTED):
        assert EvidenceVerificationAgent.reconcile(s, checks, None)[0] == s


# --------------------------------------------------------------------------- #
# Orchestrator (integration)
# --------------------------------------------------------------------------- #
def test_full_workflow_with_contradictory_studies():
    # scenarios 1 + 8: several papers, one finds no association
    llm = FakeLLM(extraction=EXTRACTION, verify={"Higher amyloid": "VERIFIED", "not associated": "VERIFIED",
                                                 "analysed 412": "VERIFIED", "analysed 95": "VERIFIED"})
    orch, calls = build_orchestrator(llm, [[AMY1, AMY2, AMY3]])
    events = []
    rep = orch.run("What is the relationship between amyloid-beta and cognitive decline?", 6,
                   progress=lambda *a: events.append(a))
    assert calls["n"] == 1 and rep.stats["publications"] == 3
    assert rep.synthesis.conflicts, "opposite findings must be preserved as a conflict"
    assert any("No randomised controlled trial" in g for g in rep.synthesis.evidence_gaps)
    assert "[P99]" not in rep.answer and any("non-existent" in w for w in rep.warnings)
    assert rep.evidence_strength in ("limited", "moderate")  # conflicts cap strength
    assert {e[0] for e in events} == {"discovery", "extraction", "verification", "synthesis", "report"}
    row = next(r for r in rep.synthesis.comparison_table if r.label == "P2")
    assert row.sample_size == "Not reported"


def test_few_papers_triggers_search_refinement():
    # scenario 2: too few papers -> query broadened, results merged
    llm = FakeLLM(extraction=EXTRACTION, verify={"Higher amyloid": "VERIFIED"})
    orch, calls = build_orchestrator(llm, [[AMY1], [AMY1, AMY2], [AMY2, AMY3]])
    rep = orch.run("What is the relationship between amyloid-beta and cognitive decline?", 6)
    assert calls["n"] == 3 and rep.stats["search_rounds"] == 3 and rep.stats["publications"] == 3
    assert any("broadened" in w for w in rep.warnings)


def test_no_publications_gives_insufficient_answer():
    # scenario 3
    llm = FakeLLM()
    orch, calls = build_orchestrator(llm, [[]])
    events = []
    rep = orch.run("Does intranasal oxytocin with lithium improve smell memory?", 6,
                   progress=lambda *a: events.append(a))
    assert rep.evidence_strength == "insufficient" and "insufficient" in rep.answer
    assert llm.calls["extraction"] == 0 and calls["n"] == 3
    assert ("verification", "skipped", "Skipped: no claims to verify") in events


def test_unverified_claims_give_insufficient_evidence():
    # scenario 10: papers exist but nothing verifies -> no answer is invented
    llm = FakeLLM(extraction=EXTRACTION, verify={})  # verifier finds no support
    orch, _ = build_orchestrator(llm, [[AMY1, AMY2, AMY3]])
    rep = orch.run("What is the relationship between amyloid-beta and cognitive decline?", 6)
    assert rep.evidence_strength == "insufficient"
    assert "could be verified" in rep.answer
    assert not rep.synthesis.multi_study_findings


def test_polarity():
    assert polarity("was not associated with decline") == -1
    assert polarity("was associated with decline") == 1


# --------------------------------------------------------------------------- #
# Evaluation metrics
# --------------------------------------------------------------------------- #
def test_retrieval_metrics():
    got, rel = ["a", "b", "c", "d"], {"b", "d", "z"}
    assert precision_at_k(got, rel, 2) == 0.5
    assert recall_at_k(got, rel, 4) == pytest.approx(2 / 3)
    assert mrr(got, rel) == 0.5
    assert prf1(["Amyloid PET", "tau"], ["amyloid pet", "NfL"])["f1"] == 0.5


def test_classification_and_citation_metrics():
    rep = classification_report(["VERIFIED", "CONTRADICTED", "UNSUPPORTED"], ["VERIFIED", "VERIFIED", "UNSUPPORTED"])
    assert rep["accuracy"] == pytest.approx(2 / 3) and rep["false_acceptance_rate"] == 0.5
    m = citation_metrics("Lecanemab slowed decline by 0.45 points on CDR-SB [P1]. Another claim with no citation here.",
                         {"P1"}, {"P1": "difference -0.45 on CDR-SB"})
    assert m["citation_validity"] == 1.0 and m["sentence_coverage"] == 0.5 and m["numeric_grounding"] == 1.0


# --------------------------------------------------------------------------- #
# LLM provider configuration
# --------------------------------------------------------------------------- #
def test_provider_config(monkeypatch):
    from backend.agents import check_llm, provider_config

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert provider_config()[2] == "qwen/qwen3.8-27b"
    ok, msg = check_llm()
    assert not ok and "GROQ_API_KEY" in msg
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    assert check_llm() == (True, "groq:qwen/qwen3.8-27b")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash-lite")
    assert provider_config()[2] == "gemini-2.5-flash-lite"
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    assert check_llm()[0] is False


def test_reasoning_block_is_stripped():
    from types import SimpleNamespace

    from backend.agents import ChatLLM

    msg = SimpleNamespace(content='<think>internal reasoning</think>\n{"status": "VERIFIED"}')
    assert ChatLLM._content(msg) == '{"status": "VERIFIED"}'


def test_verification_is_batched_per_paper_and_causal_rewrite_is_clean():
    llm = FakeLLM(extraction=EXTRACTION, verify={"Higher amyloid": "VERIFIED", "analysed 412": "VERIFIED"})
    rec = EvidenceExtractionAgent(llm).run(AMY1)
    out = EvidenceVerificationAgent(llm, index_factory=FakeIndex).verify_publication(AMY1, rec)
    assert llm.calls["verification"] == 1 and len(out) == len(rec.claims) == 2
    assert all(v.status == VS.VERIFIED for v in out)
    from backend.agents import _CAUSAL
    assert not _CAUSAL.search("HDAC6 facilitated Abeta-induced lifespan shortening")
    assert _CAUSAL.search("Amyloid induces tau spread")


# --------------------------------------------------------------------------- #
# Accuracy regressions
# --------------------------------------------------------------------------- #
def test_clean_keeps_text_between_comparison_signs():
    raw = "A (P < .05). In cohort 2 the AUC was 0.96 (P &lt; .001), not CSF (P > .15). <i>APOE</i><sup>4</sup> x"
    out = retrieval.clean(raw)
    assert "AUC was 0.96 (P < .001)" in out and "<i>" not in out and "APOE 4 x" in out
    assert retrieval.clean('<p class="a">n = 1\u2009795</p>') == "n = 1795"


def test_short_sentence_fragments_are_not_dropped():
    assert " ".join(retrieval.split_sentences("Adults were enrolled at ten sites. N = 412. Tau rose over time.")) == \
        "Adults were enrolled at ten sites. N = 412. Tau rose over time."


@pytest.mark.parametrize("num,source,expected", [
    ("0.22", "not significant (P = .22)", True), ("0.5", "a change of 0.50 points", True),
    ("45%", "accuracy was 0.45", True), ("0.45", "accuracy was 45%", True), ("0.45", "0·45 points", True),
    ("0.96", "AUC 0.958", True), ("27%", "26.8% of patients", True), ("1795", "1,795 people", True),
    ("-0.45", "difference, −0.45", True),
    ("0.76", "AUC 0.96", False), ("0.5", "a change of 0.46", False), ("4.0%", "24.0% of patients", False),
    ("22", "P = .22", False), ("2795", "1795 people", False), ("0.96", "AUC 0.97", False)])
def test_numbers_are_compared_by_value(num, source, expected):
    from backend.agents import number_in_source
    assert number_in_source(num, source) is expected


def test_counts_that_look_like_years_are_checked():
    assert numbers_in("We enrolled 1,995 adults and 2000 participants in 2012.") == ["1995", "2000"]


def test_verifier_shows_the_passage_that_matches_the_number_and_topic():
    texts = [f"Plasma tau separated dementia from other diseases in analysis {w}." for w in
             ("alpha", "beta", "gamma", "delta", "epsilon")]
    texts += ["Unrelated imaging readout had a value of 0.96.",
              "Clinical dementia versus controls: plasma tau AUC, 0.96."]
    pub = make_pub("8", "t", None).model_copy(update={"passages": [Passage(text=t, location="Abstract") for t in texts]})
    claim = Claim(id="c", publication_id=pub.id, statement="Plasma tau separated dementia from other diseases with AUC 0.96.")
    _, hits, _ = EvidenceVerificationAgent._prepare(claim, pub, FakeIndex(pub.passages), " ".join(texts), False)
    assert texts[-1] in [h[0].text for h in hits]


def test_retracted_papers_are_excluded(monkeypatch):
    bad = make_pub("66", "Amyloid star", "An abstract sentence that is long enough.", ptypes=["Retracted Publication"])
    bad2 = make_pub("67", "RETRACTED: Tau study", "An abstract sentence that is long enough.")
    monkeypatch.setattr(retrieval, "pubmed_search", lambda q, n=20: ["1"])
    monkeypatch.setattr(retrieval, "pubmed_fetch", lambda ids: [AMY1, bad, bad2])
    monkeypatch.setattr(retrieval, "europepmc_search", lambda q, n=20: [])
    pubs, warns = retrieval.search_literature("x")
    assert [p.id for p in pubs] == ["PMID:1"] and any("PMID:66, PMID:67" in w for w in warns)


def test_europepmc_request_has_no_sort_parameter(monkeypatch):
    seen = {}

    class Http:
        def get(self, url, params=None, **kw):
            seen.update(params)
            return '{"resultList": {"result": []}}'
    monkeypatch.setattr(retrieval, "http", Http)
    retrieval.europepmc_search("tau")
    assert "sort" not in seen  # sort=RELEVANCE is answered with HTTP 503


def test_ranking_prefers_papers_whose_title_matches(monkeypatch):
    monkeypatch.setattr(retrieval.Embedder, "encode", staticmethod(fake_embed))
    text = "Amyloid burden and cognitive decline were both measured."
    on, off = make_pub("1", "Amyloid burden and cognitive decline", text), make_pub("2", "Surgery outcomes", text)
    ranked = retrieval.rank_publications("Is amyloid burden related to cognitive decline?", [off, on], [])
    assert [p.id for p in ranked] == ["PMID:1", "PMID:2"]


def test_selection_reserves_room_for_original_studies():
    from backend.agents import select_publications
    revs = [make_pub(f"r{i}", f"Overview {i}", "x", ptypes=["Review"]) for i in range(6)]
    trial = make_pub("t", "Drug trial", "x", ptypes=["Randomized Controlled Trial"])
    for i, p in enumerate(revs):
        p.relevance_score = 0.9 - i / 100
    trial.relevance_score = 0.5
    assert trial in select_publications([*revs, trial], 6)
    assert len(select_publications(revs, 6)) == 6  # nothing else relevant: reviews may fill the list
    assert len(select_publications([*revs, trial], 6)) == 6


def test_study_classification_uses_title_and_mesh():
    trial = make_pub("1", "Drug trial", "A randomized placebo-controlled trial. Earlier meta-analyses disagreed.")
    assert classify_study(trial, None) == "human_rct"
    assert classify_study(make_pub("1", "Tau", "x", ptypes=["Review"]), None) == "narrative_review"
    assert classify_study(make_pub("1", "Tau: a meta-analysis", "x"), None) == "meta_analysis_review"
    comment = make_pub("1", "Implications of approval", "Amyloid removal has long been pursued as a therapy for this "
                       "disease. The drug slowed decline in a randomized placebo-controlled trial.")
    assert classify_study(comment, None) != "human_rct"
    assert classify_study(make_pub("1", "HDAC6 in toxicity", "x").model_copy(update={"mesh_species": ["Animals"]}),
                          None) == "animal"
    human = make_pub("1", "Tau cohort", "Building on work in mice, this cohort followed participants.")
    human.mesh_species = ["Humans"]
    assert classify_study(human, None) == "human_observational"


def test_opposite_directions_conflict():
    from backend.orchestrator import opposed
    assert opposed("Lecanemab reduced cognitive decline.", "Lecanemab increased cognitive decline.")
    assert not opposed("Lecanemab reduced cognitive decline.", "Lecanemab slowed cognitive decline.")
    assert not opposed("Plasma tau increased with age.", "Hippocampal volume decreased in carriers.")
    assert polarity("Tau, but not amyloid, predicted decline") == 1


def test_reviews_are_not_independent_replication():
    from backend.orchestrator import evidence_strength
    from backend.schemas import Synthesis, SynthesisTheme, VerificationResult

    def grade(*cats):
        ids = [f"PMID:{i}" for i in range(len(cats))]
        theme = SynthesisTheme(statement="x", claim_ids=[], publication_ids=ids, support="multiple_studies")
        return evidence_strength(
            [EvidenceRecord(publication_id=p, study_category=c) for p, c in zip(ids, cats)],
            [VerificationResult(claim_id=p, publication_id=p, claim="x", status=VS.VERIFIED, explanation="") for p in ids],
            Synthesis(multi_study_findings=[theme, theme]))[0]
    assert grade("meta_analysis_review", "meta_analysis_review", "narrative_review") == "limited"
    assert grade("meta_analysis_review", "human_observational") == "moderate"
    assert grade("human_rct", "human_rct", "meta_analysis_review") == "substantial"


def test_answer_sentences_with_untraceable_numbers_are_removed():
    from backend.orchestrator import drop_ungrounded_sentences
    lines = ["- Decline slowed by 0.45 points [P1] (study type: human rct)", "- AUC was 0.96 [P2]"]
    out, warns = drop_ungrounded_sentences(
        "Decline slowed by 0.45 points [P1]. Risk fell by 62% [P1]. The AUC was 0.96 [P1]. In 5 studies this held [P2].", lines)
    assert out == "Decline slowed by 0.45 points [P1]. In 5 studies this held [P2]." and "Removed 2" in warns[0]


def test_token_budget_waits_when_output_budget_is_spent(monkeypatch):
    from backend import agents
    budget = agents.TokenBudget(tpm=8000, otpm=1000)
    slept = []
    monkeypatch.setattr(agents.time, "sleep", lambda s: slept.append(s) or budget.events.clear())
    assert budget.acquire(1000, 800) == 0.0
    assert budget.acquire(1000, 300) > 0 and slept  # 800 + 300 > 1000 -> must wait
