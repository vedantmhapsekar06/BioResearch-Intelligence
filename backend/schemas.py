"""Pydantic schemas shared by every component.

All data exchanged between agents passes through these models, so a malformed
LLM output is caught at the boundary instead of propagating silently.
Missing scientific information is represented as ``None`` (or an empty list),
never as an invented value.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

NOT_REPORTED = "Not reported"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
class ResearchQuestion(BaseModel):
    question: str = Field(..., min_length=10, max_length=500)
    max_papers: int = Field(6, ge=1, le=15)
    use_full_text: bool = True

    @field_validator("question")
    @classmethod
    def _strip(cls, v: str) -> str:
        return " ".join(v.split())


# --------------------------------------------------------------------------- #
# Literature Discovery Agent output
# --------------------------------------------------------------------------- #
class SearchPlan(BaseModel):
    """Query understanding produced by the Literature Discovery Agent."""
    keywords: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    query: str = ""
    round: int = 1


class Passage(BaseModel):
    """A locatable piece of source text (sentence or short paragraph)."""
    text: str
    location: str  # e.g. "Abstract: RESULTS", "Full text: Discussion ¶4"


StudyCategory = Literal[
    "human_rct", "human_observational", "human_other",
    "meta_analysis_review",  # systematic reviews and meta-analyses
    "narrative_review",
    "animal", "in_vitro", "computational", "unknown",
]


class Publication(BaseModel):
    id: str  # stable local id, e.g. "PMID:36449413"
    title: str
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    journal: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    doi: Optional[str] = None
    abstract: Optional[str] = None
    publication_types: list[str] = Field(default_factory=list)
    mesh_species: list[str] = Field(default_factory=list)  # MeSH "Humans" / "Animals"
    full_text_available: bool = False
    full_text_retrieved: bool = False
    source_db: list[str] = Field(default_factory=list)  # ["pubmed", "europepmc"]
    url: Optional[str] = None
    relevance_score: float = 0.0
    matched_terms: list[str] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list, exclude=False)

    @property
    def text_basis(self) -> Literal["full_text", "abstract", "none"]:
        if self.full_text_retrieved:
            return "full_text"
        if self.abstract:
            return "abstract"
        return "none"


# --------------------------------------------------------------------------- #
# Evidence Extraction Agent output
# --------------------------------------------------------------------------- #
ClaimType = Literal["finding", "statistic", "sample_size", "conclusion"]


class Claim(BaseModel):
    id: str
    publication_id: str
    statement: str
    claim_type: ClaimType = "finding"
    supporting_quote: Optional[str] = None  # quote the *extractor* cited
    quote_location: Optional[str] = None


class EvidenceRecord(BaseModel):
    publication_id: str
    objective: Optional[str] = None
    study_design: Optional[str] = None
    study_category: StudyCategory = "unknown"
    population: Optional[str] = None
    sample_size: Optional[int] = None
    biomarkers: list[str] = Field(default_factory=list)
    interventions: list[str] = Field(default_factory=list)
    outcome_measures: list[str] = Field(default_factory=list)
    statistics: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    conclusion: Optional[str] = None
    claims: list[Claim] = Field(default_factory=list)
    source_basis: Literal["full_text", "abstract", "none"] = "abstract"
    extraction_error: Optional[str] = None

    @field_validator("sample_size", mode="before")
    @classmethod
    def _sample_size(cls, v):
        if v in (None, "", NOT_REPORTED) or isinstance(v, bool):
            return None
        try:
            n = int(str(v).replace(",", "").strip())
        except ValueError:
            return None
        return n if n > 0 else None


# --------------------------------------------------------------------------- #
# Evidence Verification Agent output
# --------------------------------------------------------------------------- #
class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIABLE = "UNVERIFIABLE"


class VerificationChecks(BaseModel):
    """Deterministic checks run by the verifier before/around the LLM judgement."""
    numbers_in_claim: list[str] = Field(default_factory=list)
    numbers_found_in_source: list[str] = Field(default_factory=list)
    numbers_missing_from_source: list[str] = Field(default_factory=list)
    causal_language_in_claim: bool = False
    source_is_observational: bool = False
    extractor_quote_found: Optional[bool] = None
    retrieval_similarity: float = 0.0


class VerificationResult(BaseModel):
    claim_id: str
    publication_id: str
    claim: str
    status: VerificationStatus
    supporting_passage: Optional[str] = None
    source_location: Optional[str] = None
    explanation: str
    corrected_interpretation: Optional[str] = None
    evidence_basis: Literal["full_text", "abstract", "none"] = "abstract"
    llm_status: Optional[VerificationStatus] = None  # raw LLM verdict before rules
    checks: VerificationChecks = Field(default_factory=VerificationChecks)


# --------------------------------------------------------------------------- #
# Cross-study synthesis + final report
# --------------------------------------------------------------------------- #
class SynthesisTheme(BaseModel):
    statement: str
    claim_ids: list[str]
    publication_ids: list[str]
    support: Literal["multiple_studies", "single_study", "conflicting"]
    study_categories: list[str] = Field(default_factory=list)
    note: Optional[str] = None


class StudyComparisonRow(BaseModel):
    publication_id: str
    label: str  # "[P1]"
    title: str
    year: Optional[int]
    study_category: str
    study_design: str
    population: str
    sample_size: str
    biomarkers_interventions: str
    outcomes: str
    key_finding: str
    source_basis: str
    verified_claims: int
    total_claims: int


class Synthesis(BaseModel):
    multi_study_findings: list[SynthesisTheme] = Field(default_factory=list)
    single_study_findings: list[SynthesisTheme] = Field(default_factory=list)
    conflicts: list[SynthesisTheme] = Field(default_factory=list)
    methodological_differences: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    comparison_table: list[StudyComparisonRow] = Field(default_factory=list)


EvidenceStrength = Literal["insufficient", "limited", "moderate", "substantial"]


class ResearchReport(BaseModel):
    question: str
    answer: str
    evidence_strength: EvidenceStrength
    evidence_strength_reason: str
    search_plan: Optional[SearchPlan] = None
    publications: list[Publication] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    verifications: list[VerificationResult] = Field(default_factory=list)
    synthesis: Synthesis = Field(default_factory=Synthesis)
    citation_labels: dict[str, str] = Field(default_factory=dict)  # pub id -> "P1"
    warnings: list[str] = Field(default_factory=list)
    stats: dict[str, int] = Field(default_factory=dict)
    model: str = ""
    generated_at: str = Field(default_factory=_now)


# --------------------------------------------------------------------------- #
# Job / progress tracking (API layer)
# --------------------------------------------------------------------------- #
STAGES = [
    ("discovery", "Literature Discovery"),
    ("extraction", "Evidence Extraction"),
    ("verification", "Evidence Verification"),
    ("synthesis", "Cross-Study Synthesis"),
    ("report", "Report Generation"),
]

StageState = Literal["pending", "running", "done", "failed", "skipped"]


class StageStatus(BaseModel):
    key: str
    name: str
    state: StageState = "pending"
    detail: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


class JobStatus(BaseModel):
    job_id: str
    question: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    stages: list[StageStatus] = Field(
        default_factory=lambda: [StageStatus(key=k, name=n) for k, n in STAGES]
    )
    log: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    report: Optional[ResearchReport] = None
    created_at: str = Field(default_factory=_now)
