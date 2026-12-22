# BioResearch Intelligence

**Evidence-grounded multi-agent research assistant for Alzheimer's disease literature.**

BioResearch Intelligence takes a biomedical research question, finds relevant publications in
PubMed and Europe PMC, extracts structured evidence from each paper, **independently verifies every
extracted claim against the original source**, compares evidence across studies, and writes a short
answer in which every sentence cites a verified source. It uses free tools only: the default LLM is the
open-weight **Qwen3.8-27B served by Groq's free API tier**. Google Gemini (free tier) or a fully local
Ollama model can be swapped in through one setting. No paid API is needed.

![Research dashboard](docs/images/dashboard-home.png)

---

## Problem

Researchers and students working on Alzheimer's disease spend a lot of time searching the literature,
pulling out findings, and checking them against the papers. LLM summarisers speed this up, but they
add a new failure mode: confident conclusions that the source does not support, numbers that were
changed, and associations reported as causes. This project treats **verification as a separate,
adversarial step**, so the system's answer is built only from claims that survived an independent check.

## Dashboard

**Live workflow status**: each stage reflects the real backend state.

![Progress](docs/images/dashboard-progress.png)

| Research answer and evidence summary | Claim traceability (passage, location, checks) |
|---|---|
| ![Results](docs/images/dashboard-results.png) | ![Claims](docs/images/dashboard-claims.png) |

**Publication details**: extracted study information, per-claim verification, abstract and full text.

![Publication](docs/images/dashboard-publication.png)

<details><summary>Full results page</summary>

![Full results page](docs/images/dashboard-full.png)
</details>

The screenshots come from a real run of the app (Qwen3.8-27B via Groq, embeddings on a laptop CPU).
Nothing in them is mocked or hard-coded.

---

## Architecture

```
                       ┌─────────────────────────────────────────────┐
 User question ──────▶ │          LangGraph orchestrator             │
                       │  shared typed state · conditional routing   │
                       └─────────────────────────────────────────────┘
          │                         │                          │
          ▼                         ▼                          ▼
┌───────────────────┐   ┌──────────────────────┐   ┌──────────────────────────┐
│ 1 Literature      │   │ 2 Evidence           │   │ 3 Evidence               │
│   Discovery Agent │──▶│   Extraction Agent   │──▶│   Verification Agent     │
│ concepts+synonyms │   │ design, population,  │   │ OWN retrieval over the   │
│ PubMed+Europe PMC │   │ n, biomarkers,       │   │ source · numeric check · │
│ dedup · FAISS     │   │ outcomes, stats,     │   │ causal-language check ·  │
│ ranking · OA text │   │ limitations, claims  │   │ LLM judge · strict rules │
└───────────────────┘   └──────────────────────┘   └──────────────────────────┘
                                                               │
                         Cross-study synthesis ◀───────────────┘
          (replicated / single-study / conflicting findings, method differences,
           evidence gaps, rule-based evidence strength) ──▶ cited answer
```

**Conditional routing:** fewer than 3 papers → the query is broadened (up to 3 rounds). No papers,
no extractable claims, or no verified claims → the run ends with an explicit *insufficient evidence*
report and no answer is invented.

### Agent responsibilities

| Agent | Input | Output | Independent safeguards |
|---|---|---|---|
| **Literature Discovery** | question | ranked `Publication`s with located passages | relevance floor, dedup across PMID/PMCID/DOI/title, abstract required, preprints and retracted papers excluded, places reserved for original studies |
| **Evidence Extraction** | one paper | `EvidenceRecord` with claims and verbatim quotes | missing values become `null`, rule-based study type, sample size turned into a checkable claim |
| **Evidence Verification** | claim text + original paper | `VerificationResult` (status, passage, location, explanation, correction) | never sees the extractor's context; re-retrieves passages itself; rules can only make a verdict **stricter** |

Verification statuses: `VERIFIED` · `PARTIALLY_VERIFIED` · `UNSUPPORTED` · `CONTRADICTED` · `UNVERIFIABLE`.

Deterministic rules the verifier applies on top of the LLM's verdict:
- a number in the claim that is missing from the source, while the best passage reports a different number → **CONTRADICTED**
- causal wording ("causes", "leads to") on an observational study → **PARTIALLY_VERIFIED**, plus an "associated with" correction
- the model says VERIFIED but no similar passage exists → **UNSUPPORTED**
- no accessible source → **UNVERIFIABLE**; abstract-only checks are always labelled as abstract-only

Evidence strength (*insufficient / limited / moderate / substantial*) comes from **rules over study
type, replication and conflicts**, never from the model's confidence. More papers do not
automatically mean stronger evidence.

---

## Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Agents / LLM interface | LangChain (`langchain-core`, `langchain-openai` for Groq/Gemini, `langchain-ollama` for local) |
| Orchestration | LangGraph |
| LLM | `LLM_PROVIDER=groq` (default, `qwen/qwen3.8-27b`) · `gemini` (`gemini-2.5-flash`) · `ollama` (any local model) |
| Literature | PubMed E-utilities, Europe PMC REST (open-access full text, JATS XML) |
| Documents | PyMuPDF (PDF fallback) |
| Embeddings / vector search | Sentence-Transformers `all-MiniLM-L6-v2` + FAISS |
| Validation | Pydantic v2 |
| Backend | FastAPI |
| Frontend | HTML, CSS and vanilla JavaScript (no frameworks) |
| Tests | Pytest |

## Project structure

```
BioResearch-Intelligence/
├── backend/
│   ├── main.py           FastAPI app, job API, static frontend
│   ├── agents.py         the three agents, prompts, LLM wrapper, verification rules
│   ├── orchestrator.py   LangGraph graph, routing, cross-study synthesis, answer
│   ├── retrieval.py      PubMed, Europe PMC, full text, PyMuPDF, dedup, FAISS ranking
│   ├── schemas.py        Pydantic models exchanged between agents
│   └── evaluation.py     metrics, baselines, benchmark runner
├── frontend/             index.html · style.css · script.js
├── tests/test_system.py  57 offline unit and integration tests
├── data/benchmark/       questions, claim benchmark, judgments, results
├── docs/images/          dashboard screenshots
├── BRAIN.md              engineering decisions and their reasoning
└── requirements.txt · .env.example · .gitignore
```

---

## Installation

Prerequisites: Python 3.10+ and a free API key from [Groq](https://console.groq.com/keys) **or**
[Google AI Studio](https://aistudio.google.com/apikey) (Gemini). For a fully offline setup, use
[Ollama](https://ollama.com) instead.

```bash
git clone https://github.com/vedantmhapsekar06/BioResearch-Intelligence.git
cd BioResearch-Intelligence
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: small CPU-only torch
pip install -r requirements.txt
cp .env.example .env   # then set GROQ_API_KEY (or LLM_PROVIDER=gemini + GEMINI_API_KEY)
```

## Running

```bash
uvicorn backend.main:app --port 8000
```

Open <http://localhost:8000>, then type a question or pick a suggested one. A run with 6 papers takes a
few minutes on a laptop GPU. The stage list shows real backend progress.

**Example question:** *What is the relationship between amyloid-beta accumulation and cognitive
decline in Alzheimer's disease?*

API endpoints: `POST /api/research` → `{job_id}` · `GET /api/research/{job_id}` (stages, log, report) ·
`GET /api/health` · `GET /api/examples` · interactive docs at `/docs`.

## Tests

```bash
python -m pytest -q
```

The tests run offline with a fake LLM, fake literature APIs and a hashing embedder. They cover the ten
required scenarios: many papers, few papers (search refinement), no papers, full text unavailable,
missing sample size, incorrect numbers, unsupported claims, contradictory studies, duplicate
publications, and insufficient evidence. They also cover parsing and the metric functions.

---

## Evaluation

```bash
python -m backend.evaluation verification   # claim-verification benchmark + LLM-only ablation
python -m backend.evaluation retrieval      # discovery agent vs plain search
python -m backend.evaluation answers --questions Q1 Q2   # Basic LLM vs RAG vs full system
```

| Component | Metrics |
|---|---|
| Literature discovery | Precision@K, pooled Recall@K, MRR |
| Claim verification | accuracy, per-class P/R/F1, macro-F1, **false-acceptance rate** |
| Citations | validity, sentence coverage, numeric grounding |
| Final answer | correctness / completeness / evidence coverage (human scoring) |

Baselines: **Basic LLM** (no retrieval), **Conventional RAG** (search, chunk, FAISS top-k, one LLM
call), and the **proposed system**.

### Results (Qwen3.8-27B via Groq, 2026-12-22)

**Claim verification**: 21 claims from 3 PubMed abstracts, including faithful claims, altered numbers,
reversed directions, exaggerations, causal overclaims and unsupported statements.

| Setup | Accuracy | Macro-F1 | Bad claims accepted as VERIFIED |
|---|---|---|---|
| Verification agent (own retrieval + LLM judge + rules) | **1.00** (was 0.905) | **1.00** (was 0.905) | 0% |
| LLM-only baseline (whole abstract, single prompt) | 0.952 (was 0.857) | 0.714 (was 0.634) | 0% |

**Literature discovery**: precision and recall at 6 papers, pooled relevance judgments, questions Q1–Q3.

| System | Precision@6 | Pooled recall@6 | MRR |
|---|---|---|---|
| Discovery agent (concept expansion + embedding re-ranking) | **0.89** (was 0.72) | **0.57** (was 0.47) | 0.83 (was 1.00) |
| Plain keyword search | 0.33 (was 0.28) | 0.20 (was 0.17) | 0.67 (was 0.33) |

"Was" values are the 2026-12-14 version, re-scored against the same, now larger, set of relevance judgments
(so its recall differs from the 0.76 first published). On the no-literature question (Q4) the agent
correctly returned nothing; plain search returned six off-topic papers.

What changed: both earlier verification errors came from a text-cleaning bug that deleted everything between
`P < .05` and the next `>`, including the sentence being checked. Europe PMC had also been rejecting every
search. Observed weaknesses:
- The donanemab trial (Q1) and the 2020 P-tau217 landmark study (Q2) are still missed in the top 6.
- On Q3 the first-ranked paper is not directly relevant (hence the lower MRR).
- 21/21 on a benchmark this small, used while debugging, does not mean the verifier is error-free.
- The ranking formula was chosen while looking at these same three questions, so expect lower scores on new ones.
- The deterministic rules changed no verdict with this model.

The benchmarks are small and were built by the developer, so these numbers are a sanity check, not
proof of scientific reliability.

Full results, settings and failure analysis are in [`BRAIN.md`](BRAIN.md) §7 and
`data/benchmark/results/`.

---

## Current limitations

- The LLM can miss or paraphrase findings; deterministic guards reduce but do not remove errors.
- Groq and Gemini free tiers have rate limits; the client retries with backoff, so long runs can slow down. The question and paper text are sent to the chosen provider, so use `LLM_PROVIDER=ollama` to keep everything on your machine.
- Numbers are compared by value (`.22` = 0.22, 45% = 0.45, simple rounding), but units are not checked.
- Conflicts are detected through negation and opposite-direction words, so disagreements in effect size can be missed.
- Full text is available only for the Europe PMC open-access subset; other papers are checked against abstracts and labelled as such.
- The benchmarks are small and were built by the developer with AI assistance. A domain expert has not reviewed them.
- Human scoring of final answers and a gold extraction dataset are still pending.
- This is a research prototype, **not** a clinical or medical-advice tool.

See [`BRAIN.md`](BRAIN.md) for every architectural decision, the alternatives considered, the trade-offs and the development history.
