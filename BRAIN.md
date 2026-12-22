# BRAIN.md — BioResearch Intelligence engineering knowledge base

> Single source of truth for **why** the system is built the way it is.
> Rules: read before significant changes · record reasoning, not only choices · never delete a past
> decision (supersede it and say why) · never mark unimplemented work as done · keep measured results
> separate from expectations.

---

## 1. Project identity

| | |
|---|---|
| **Name** | BioResearch Intelligence |
| **Domain** | Alzheimer's disease (AD) research literature |
| **Objective** | Answer an AD research question with an evidence report in which every claim can be traced to a passage of a real publication and has been independently checked. |
| **Problem** | Researchers manually search, extract and cross-check findings; LLM summarisers add a new failure mode: fluent conclusions that are not in, or contradict, the source. |
| **Core contribution** | Separation of *extraction* from *independent verification*, with deterministic guards (numeric, causal-language, retrieval-similarity) that can only make a verdict more conservative, plus rule-based (not LLM-confidence-based) grading of evidence strength. |

---

## 2. Architecture decisions

### 2.1 Why multi-agent
A single "retrieve-then-generate" call cannot audit itself: the same context and the same model that
wrote a claim would be asked to check it. Splitting work into agents with **different inputs** gives a
real independence property: the verifier never receives the extractor's reasoning or context window,
only the claim statement, and it re-retrieves evidence from the original paper on its own.

### 2.2 Why exactly three agents (+ orchestrator)
| Agent | Distinct because… |
|---|---|
| Literature Discovery | Works on *the question*, talks to external APIs, has no paper-level reasoning. |
| Evidence Extraction | Works on *one paper at a time*, produces structured records; must be allowed to be wrong. |
| Evidence Verification | Works on *one claim against one source*, adversarial to extraction. |

More agents (e.g. separate "statistics agent", "synthesis agent") were rejected: they would share inputs
with an existing agent and add LLM calls on a small local model without adding an independence
property. Cross-study synthesis is mostly deterministic (clustering + rules), so it lives in the orchestrator.

### 2.3 Why LangGraph
Needed: shared typed state, conditional edges (refine search / early exit), loops (search rounds),
and observable node boundaries for progress reporting. LangGraph gives exactly this with a small API.
See §3 for alternatives.

### 2.4 Communication and shared state
- Agents exchange **Pydantic objects only** (`backend/schemas.py`): `Publication`, `EvidenceRecord`
  (+ `Claim`), `VerificationResult`, `Synthesis`, `ResearchReport`.
- LangGraph state = `ResearchState` TypedDict in `orchestrator.py` (question, round, concepts, plan,
  publications, evidence, verifications, synthesis, report, warnings).
- Progress is pushed via a callback passed in the LangGraph `config` (not stored in state), so the
  API can show real stage status without coupling agents to HTTP.

### 2.5 Graph and conditional routing
```
discover ──(<3 papers and round<3)──> refine ──> discover        (broaden query)
   ├──(0 papers after 3 rounds)────> report  (insufficient)
   └──> extract ──(no claims)──────> report
           └──> verify ──(no VERIFIED/PARTIAL)──> report (insufficient)
                   └──> synthesize ──> report ──> END
```
Search rounds: 1 = all concepts AND-ed; 2 = first two concepts; 3 = any concept (OR).

---

## 3. Technology decisions

| Technology | Why chosen | Alternatives considered | Why not | Limitations |
|---|---|---|---|---|
| **Python 3.11** | Ecosystem for NLP/ML; all libs below support it | — | — | — |
| **LangChain (core + langchain-openai + langchain-ollama)** | Uniform chat-model interface; provider switched by config | Raw HTTP clients; LlamaIndex | Raw HTTP loses portability; LlamaIndex is RAG-centric and heavier | Only `ChatOpenAI`/`ChatOllama` + message types are used — deliberately thin |
| **LangGraph** | Typed state, conditional edges, loops | Plain Python control flow; CrewAI; AutoGen | Plain code works but gives no graph structure to document/inspect; CrewAI/AutoGen encourage free-form agent chat, which hurts traceability | Adds a dependency; graph is small |
| **LLM: Groq-hosted Qwen3.8-27B (default since 2026-12-14)** | Open-weight Qwen model on a free API tier (check the model card for its license); far stronger JSON/instruction following than a 3B local model; fast; no GPU needed, so anyone who clones the repo can run it | Gemini 2.5 Flash (free tier) · local Ollama llama3.2:3b · paid OpenAI/Anthropic | Gemini kept as a supported alternative (`LLM_PROVIDER=gemini`); local 3B kept for offline use; paid APIs violate the no-paid-dependency constraint | Needs a free key; rate limits (client retries with backoff); question and paper text leave the machine |
| ~~Ollama + llama3.2:3b (default)~~ **superseded**, still supported as `LLM_PROVIDER=ollama` | Free, local, runs on a 4 GB laptop GPU; Llama 3.2 Community License permits research use | Llama 3.1 8B, Qwen2.5 7B, Mistral 7B, BioMistral | 7–8B models do not fit 4 GB VRAM at usable speed; BioMistral is weaker at JSON instruction following | 3B model makes extraction/verification errors — this is why deterministic guards exist. Configurable via `LLM_MODEL`. |
| **PubMed E-utilities** | Authoritative biomedical index, structured XML abstracts, free | Semantic Scholar | Rate-limited without key; less structured abstracts | 3 req/s without API key — enforced in `RateLimitedClient` |
| **Europe PMC REST** | Adds OA flags, PMCID, and **full-text JATS XML** | CORE, Unpaywall | Unpaywall needs email + gives PDFs only; CORE coverage noisier | Full text only for the OA subset |
| **OpenAlex** | *Not implemented* (optional in spec) | — | PubMed + Europe PMC already cover AD biomedical literature; OpenAlex would add citation counts, which we deliberately do not use for relevance | Possible future work |
| **PyMuPDF** | Fast PDF text extraction with page/block positions → source locations | pdfplumber, pypdf | Slower / weaker layout | Used only as fallback when JATS XML is missing |
| **Sentence-Transformers `all-MiniLM-L6-v2`** | Small (80 MB), fast on CPU, good general semantic similarity | PubMedBERT-based models, BGE | Bigger/slower; marginal gain for ranking 20–40 abstracts | Not biomedical-specialised; configurable via `EMBEDDING_MODEL` |
| **FAISS (IndexFlatIP)** | Exact cosine search, zero config, local | Chroma, Qdrant, pgvector | Persistent DB unnecessary: indexes are per-question and tiny | Rebuilt per request (cheap at this size) |
| **FastAPI** | Async-friendly, Pydantic-native, auto OpenAPI docs | Flask, Django | Flask lacks Pydantic integration; Django far too heavy | In-memory job store (lost on restart) |
| **HTML/CSS/vanilla JS** | Required; no build step; easy to audit | React/Vue/Streamlit | Excluded by project constraints | Manual DOM rendering |
| **Pydantic v2** | Validation at every agent boundary | dataclasses, marshmallow | No validation / less ergonomic | — |
| **Pytest** | Standard | unittest | More boilerplate | — |

---

## 4. Agent design

### 4.1 Literature Discovery Agent (`agents.LiteratureDiscoveryAgent`)
- **Input:** question, `max_papers`, search round, (cached) concepts.
- **LLM role:** split question into 2–3 concepts with ≤3 synonyms each (`DISCOVERY_PROMPT`, JSON).
  Fallback on failure: stop-word-filtered keywords.
- **Deterministic:** boolean query construction; PubMed + Europe PMC (abstract required, preprints
  excluded); dedup; retracted papers dropped; ranking = `0.5·(0.7·cosine(question, title+abstract) + 0.3·keyword
  coverage) + 0.5·cosine(question, title)`; +0.05 for original human studies and at most half the places for reviews
  when enough original studies are relevant; extra PubMed searches for trials and original studies; ×0.5 if no
  abstract; relevance floor 0.30 (no padding with off-topic papers); OA full text attached.
- **Output:** `SearchPlan`, `list[Publication]` (with located `passages`), warnings.
- **Boundary:** never judges scientific content.

### 4.2 Evidence Extraction Agent (`agents.EvidenceExtractionAgent`)
- **Input:** one `Publication` (abstract + up to ~7k chars of prioritised full-text sections: results,
  conclusion, discussion, methods, limitations).
- **LLM role:** fill the extraction schema; 2–4 claims each with a verbatim quote (`EXTRACTION_PROMPT`).
- **Deterministic:** "Not reported"/"unknown"/"n/a" → `null`; sample size coerced to positive int or
  `null`; study category by **rules** over publication types + text (RCT, observational, animal,
  in-vitro, review, computational) — more reliable than a 3B model; quote located in passages to record
  `quote_location`. A non-null sample size is turned into an explicit `sample_size` claim so it gets verified.
- **Boundary:** may be wrong; correctness is not its job.

### 4.3 Evidence Verification Agent (`agents.EvidenceVerificationAgent`)
- **Input:** claim *statement only* + the original `Publication`.
- **Independence:** builds its **own** FAISS index over the paper's passages and retrieves top-4 by the
  claim text, plus any passage containing the claim's numbers. The extractor's quote is *not* given to
  the LLM; it is only checked as a diagnostic (`extractor_quote_found`).
- **LLM role:** judge claim vs. numbered passages → status, passage, explanation, corrected interpretation.
- **Deterministic rules (`reconcile`) — may only make verdicts more conservative:**
  1. All claim numbers absent from source and best passage has other numbers → `CONTRADICTED`;
     absent with no competing numbers → `UNSUPPORTED`; some absent → `PARTIALLY_VERIFIED`.
  2. `VERIFIED` + causal wording + observational design → `PARTIALLY_VERIFIED` (+ "associated with" rewrite).
  3. `VERIFIED` but best retrieval similarity < 0.25 → `UNSUPPORTED`.
  4. No source text → `UNVERIFIABLE`. Abstract-only verification is labelled as such.
- **Output:** `VerificationResult` with passage, location, explanation, checks, raw LLM verdict.

### 4.4 Orchestrator (`orchestrator.Orchestrator`)
- LangGraph graph (§2.5), progress callbacks, warnings aggregation.
- **Synthesis** (deterministic): cluster usable claims (VERIFIED/PARTIAL; partial ones use the
  corrected interpretation) by embedding cosine ≥ 0.70 → multi-study / single-study / conflicting
  (negated vs. not, or opposite direction words, across papers). Methodological differences (study types, sample-size spread,
  outcome measures), evidence gaps (no RCT, no human studies, missing n, abstract-only, rejected claims,
  few papers), per-study limitations, comparison table.
- **Evidence strength (rules, not LLM confidence):** insufficient (no verified claim) · limited ·
  moderate (≥2 independent sources & ≥1 replicated finding) · substantial (≥3 independent sources incl. an RCT,
  ≥2 replicated findings, no conflicts). Each original human study is one source; all systematic reviews together
  are one; narrative reviews are none. Conflicts cap at moderate.
- **Answer:** one LLM call over the synthesis only (`ANSWER_PROMPT`); citations to non-existent labels
  are stripped and reported; sentences with numbers not in the cited evidence are removed; uncited sentences are flagged.

---

## 5. Data schema decisions
- All models in `backend/schemas.py`. Missing data = `None`/`[]`, never a placeholder string in data
  (UI renders "Not reported").
- **Verification statuses:** `VERIFIED`, `PARTIALLY_VERIFIED`, `UNSUPPORTED`, `CONTRADICTED`, `UNVERIFIABLE`.
- **Provenance:** every `Passage` has a `location` string: `Abstract: <Section>`,
  `Full text: <Section > Subsection> ¶n`, or `Full text (PDF): page p, block b`. Claims carry
  `publication_id` (`PMID:…`), verifications carry `supporting_passage` + `source_location` +
  `evidence_basis` (full_text/abstract/none).
- **Citation labels:** `P1…Pn` assigned in ranked order, mapped in `ResearchReport.citation_labels`.

---

## 6. Research & scientific decisions
- **Relevance:** semantic similarity + keyword coverage; citation counts / journal prestige are
  intentionally not used (they measure popularity, not relevance).
- **Full text vs abstract:** full text used when OA; verification on abstract-only papers is allowed but
  always labelled, and the UI shows "Abstract only".
- **Correlation vs causation:** enforced in three places — extraction prompt, verifier rule 2, answer prompt.
- **Conflicts** are kept as first-class output, never averaged away.
- **More papers ≠ stronger evidence:** strength depends on study type, replication and conflicts.
- **Uncertainty communication:** rule-based strength + reason string, evidence gaps, warnings,
  per-claim status pills, "abstract only" badges.

---

## 7. Evaluation decisions

### Planned design
| Component | Metric | Implementation |
|---|---|---|
| Discovery | P@K, pooled R@K, MRR | `evaluation.run_retrieval`; judgments in `data/benchmark/relevance_judgments.json` |
| Extraction | P/R/F1 (set), numeric accuracy | metric functions implemented; **gold extraction set not yet built** |
| Verification | accuracy, per-class P/R/F1, macro-F1, false-acceptance rate | `evaluation.run_verification` on `claims.json` (21 claims, 3 papers) |
| Citations | validity, sentence coverage, numeric grounding | `evaluation.citation_metrics` |
| Final answer | correctness, completeness, evidence coverage | human scoring placeholders in `answers.json` |

Baselines: **Basic LLM** (no retrieval), **Conventional RAG** (raw-question search, chunk → FAISS
top-8 → one LLM call, no verification), **Proposed system**. Plus an ablation for verification:
single LLM call with the whole abstract and no rules.

### Actual results
### 7.0 Results after the accuracy fixes (2026-12-22, current)
`groq:qwen/qwen3.8-27b`. The 2026-12-14 numbers in §7.1 are kept as history.

| Benchmark | 2026-12-14 | 2026-12-22 |
|---|---|---|
| Verification agent, accuracy / macro-F1 | 0.905 / 0.905 | **1.00 / 1.00** (21 claims) |
| LLM-only baseline, accuracy / macro-F1 | 0.857 / 0.634 | 0.952 / 0.714 |
| False acceptance | 0.00 | 0.00 |
| Discovery agent P@6 / pooled R@6 / MRR | 0.72 / 0.47 / 1.00 | **0.89 / 0.57** / 0.83 |
| Plain search P@6 / pooled R@6 / MRR | 0.28 / 0.17 / 0.33 | 0.33 / 0.20 / 0.67 |

Discovery rows: both versions scored against the same expanded judgments (developer, AI-assisted), so old recall
is 0.47 here and 0.76 in §7.1.

- **§7.1's explanation of the T1/T2 errors was wrong.** They were not retrieval failures: `clean()` stripped
  `<[^>]+>`, which deleted about 1,600 characters of the P-tau217 abstract (from `P < .05` to `P > .15`), including the
  sentence with the AUC. That is why the whole-abstract baseline failed on the same claims, and why it improved too.
- The rules again changed no verdict. The number-rule fix is covered by unit tests, not shown by this benchmark.
- Remaining misses: donanemab trial (Q1), 2020 P-tau217 study (Q2), first hit on Q3 is off-target.
- Caveat: title weighting in the ranking was chosen by comparing two formulas on Q1-Q3, the same questions scored
  here. A held-out question set is needed for an unbiased estimate.

### 7.1 Results of 2026-12-14 (superseded by §7.0)
All runs: 2026-12-14, `groq:qwen/qwen3.8-27b`, temperature 0, Sentence-Transformers `all-MiniLM-L6-v2`.
Raw outputs: `data/benchmark/results/*.json`. Benchmarks are small and developer-built (AI-assisted), so
treat these numbers as a smoke test, not as evidence of scientific reliability.

**Claim verification** (`claims.json`, 21 claims from 3 PubMed abstracts; one batched call per paper)

| Setup | Accuracy | Macro-F1 | False acceptance (bad claim → VERIFIED) |
|---|---|---|---|
| Verification agent (own retrieval + LLM + rules) | **0.905** | **0.905** | 0.00 |
| Same agent, LLM verdict before rules | 0.905 | 0.905 | 0.00 |
| LLM-only baseline (whole abstract, no retrieval, no rules) | 0.857 | 0.634 | 0.00 |

- The agent beat the LLM-only baseline only on the causal overclaim (T3: PARTIALLY_VERIFIED vs UNSUPPORTED),
  which explains the macro-F1 gap (the baseline never uses PARTIALLY_VERIFIED).
- **The deterministic rules changed no verdict on this benchmark.** Qwen3.8-27B already handled altered
  numbers and reversed directions. The rules were designed for the 3B model; their value with a stronger
  model is not demonstrated here.
- Both errors (T1, T2: AUC 0.96 vs altered 0.76, P-tau217 paper) were **retrieval failures**: the agent's
  top passages did not include the sentence with the cohort-2 AUC, so it answered UNSUPPORTED. The
  whole-abstract baseline made the same two errors. Not tuned against, to avoid fitting 21 claims.
- Per claim type: altered number 2/3, faithful numeric 3/4, everything else 100%.

**Literature discovery** (`questions.json`; K = 6; pooled developer judgments in `relevance_judgments.json`;
known landmarks count as relevant)

| System | Precision@6 | Pooled recall@6 | MRR |
|---|---|---|---|
| Discovery agent (LLM concepts + synonyms, embedding re-ranking) | **0.72** | **0.76** | **1.00** |
| Plain search (raw question terms AND-ed, source order) | 0.28 | 0.21 | 0.33 |

- Plain search returned **no papers** for Q1 (too strict an AND query) and only general reviews for Q3; it
  tied the agent on Q2 and was the only system to find the 2020 P-tau217 landmark (PMID 32722745).
- The agent ranked reviews above primary RCTs on Q1: both landmark trials (lecanemab 36449413, donanemab
  37459141) were missed. This is a real weakness: relevance ranking has no preference for primary evidence.
- Q4 (no-literature question): both systems correctly returned nothing.

**Final answers (Basic LLM vs conventional RAG vs full system)**: run started for Q2/Q4 but was stopped
before the full system finished. Only partial data exists (`results/answers.partial.json`: Q2 Basic LLM
and RAG). No comparison result is claimed. Human scoring of answers has not been done.

**Live end-to-end runs (2026-12-14, `groq:qwen/qwen3.8-27b`, observations, not benchmark results):**
- Q "effects of anti-amyloid monoclonal antibodies such as lecanemab": 6 papers (5 OA full text), 21 claims,
  21 VERIFIED, 3 replicated findings, evidence strength *moderate*, about 12 min (rate-limit pacing). The
  answer surfaced the disagreement between a Cochrane review (little to no cognitive difference) and the
  other meta-analyses. Concern: the 21/21 verification rate suggests the verifier may be lenient on
  faithful paraphrases of review abstracts; the claim benchmark is needed to quantify this.
- First attempt of the same run: 2/6 papers failed extraction (Groq JSON-mode truncation at 800 tokens,
  and "Failed to generate JSON"). Fixed with a plain-text JSON fallback and a brevity rule.
- Earlier run before rate limiting: 8 of 19 claims became UNVERIFIABLE because of HTTP 429s (1,000 output
  tokens/min on the free tier). Fixed with the client-side `TokenBudget` and per-paper batched verification.
- (Cause found 2026-12-22: the `sort` parameter, see change log.) Europe PMC search returned 503 or timed out on long boolean queries in every run; PubMed alone supplied
  the papers, and the UI shows the warning.

---

## 8. Engineering trade-offs

| Decision | Reasoning | Alternatives | + | − | Consequence |
|---|---|---|---|---|---|
| Deterministic guards around LLM verdicts | 3B model over-accepts claims | Bigger model; trust LLM | Cheap, auditable, testable | Rules are heuristic (e.g. number matching ignores units) | Verdicts can only become stricter, never laxer |
| Rule-based study classification | Publication types are curated metadata | LLM classification | Reproducible | Misses designs not in rules → `unknown` | Shown in UI as a label, not a judgement |
| Synthesis in orchestrator, mostly deterministic | Avoid a 4th agent; reproducibility | LLM synthesis agent | Testable offline | Clustering threshold is a heuristic | Conflicts detected by negation polarity only |
| In-memory jobs + polling | Single local user | WebSockets, Redis | Simple | Lost on restart | Fine for a prototype |
| One job at a time | One local GPU | Parallel jobs | Predictable latency | Queueing | `MAX_CONCURRENT_JOBS` env var |
| Disk cache of API responses | Rate limits, reproducible evaluation | No cache | Fast re-runs | Stale results | `DISABLE_CACHE=1` |
| Sequential per-paper LLM calls | Local GPU is the bottleneck | Async batch | Simple | Slow (minutes per question) | Progress UI shows per-paper status |

---

## 9. Known issues and limitations
- LLM errors: extraction can miss or paraphrase; verification explanations can be shallow (worse with the local 3B model).
- Free API tiers (Groq/Gemini) are rate-limited; a 6-paper run makes ~30 calls and may be slowed by retries.
- Number matching is by value with simple rounding; units are not checked.
- Conflict detection relies on negation and direction words; it misses differences in effect size.
- Full text only for the Europe PMC open-access subset; PDF fallback is best-effort.
- Study-type rules can misclassify (e.g. a review mentioning mice → `animal` is avoided only because
  review is checked first).
- OpenAlex not integrated. Gold extraction dataset not yet built. Human answer scoring not yet done.
- Discovery still misses some landmark papers (donanemab trial on Q1, 2020 P-tau217 study on Q2).
- Benchmarks were constructed by the developer with AI assistance — not reviewed by a domain expert.

---

## 10. Development progress

| Phase | Status |
|---|---|
| 1 Architecture & planning | ✅ done (this document) |
| 2 Literature retrieval | ✅ PubMed, Europe PMC, full text (JATS + PDF fallback), dedup, ranking |
| 3 Agents | ✅ three agents with independent prompts and guards |
| 4 Orchestration | ✅ LangGraph graph, routing, synthesis, answer |
| 5 Backend | ✅ FastAPI job API + static frontend |
| 6 Frontend | ✅ dashboard, live stages, comparison table, traceable claims, publication drawer |
| 7 Evaluation | 🟡 verification + retrieval benchmarks run (§7.1); answer comparison partial; human answer scoring and gold extraction set pending |
| 8 GitHub & docs | ✅ README, BRAIN.md, public repository |

### Change log
- **2026-12-22**: Accuracy fixes. (1) `clean()` removes real markup only, so text between `<` and `>` signs survives.
  (2) Europe PMC: `sort=RELEVANCE` is answered with 503; removed, so the second source works for the first time.
  (3) Numbers compared by value (`.22`=0.22, 0.5=0.50, 45%=0.45, `0·45`, rounding); counts like "1,995" are no longer
  skipped as years. (4) Verifier is shown the best passages holding the claim's numbers, not the first one.
  (5) Retracted papers excluded. (6) Discovery searches for original studies and limits reviews. (7) `narrative_review`
  split from `meta_analysis_review`; MeSH species used; papers that only discuss a trial are not RCTs. (8) Evidence
  strength counts independent sources: all systematic reviews together are one, narrative reviews none. (9) Conflicts
  include opposite directions. (10) Answer sentences with numbers not in the cited evidence are removed.
- **2026-12-14** — Free-tier hardening: `TokenBudget` (sliding 60 s TPM/OTPM window), per-call `max_tokens`,
  verifier judges all claims of a paper in **one** call (retrieval and rules still per claim; this cuts a
  6-paper run from ~25 to ~14 requests, given Groq's 100 requests/day), JSON-mode fallback, similarity rule exempts claims whose
  numbers are all found in the source, causal regex no longer matches inside hyphenated terms ("Aβ-induced").
- **2026-12-14** — **LLM provider changed** from local Ollama `llama3.2:3b` to a configurable provider layer (`agents.ChatLLM`): default Groq `qwen/qwen3.8-27b` (the originally planned `qwen/qwen3-32b` is no longer served by Groq), alternative Gemini `gemini-2.5-flash`, local Ollama still supported. Reason: the project is published on GitHub and should run for anyone without a 4 GB GPU, and the 3B model's extraction quality was the weakest part of the pipeline. Qwen3's `<think>` reasoning is disabled (`reasoning_effort=none`) and stripped if present. Embeddings stay local (Sentence-Transformers).
- **2026-12-14** — Initial build of all phases in one pass (user approved skipping per-phase approval gates).
