"""FastAPI backend: research job endpoints + static frontend.

Endpoints
    GET  /api/health                 LLM / service availability
    GET  /api/examples               suggested research questions
    POST /api/research               start a research job -> {job_id}
    GET  /api/research/{job_id}      live stage status, log and (when done) the report
    GET  /api/research               recent jobs
"""
from __future__ import annotations

import logging
import os
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from .agents import ChatLLM, check_llm  # noqa: E402
from .orchestrator import Orchestrator  # noqa: E402
from .schemas import JobStatus, ResearchQuestion, _now  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("bioresearch.api")

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
MAX_JOBS = 50

app = FastAPI(title="BioResearch Intelligence", version="1.0.0",
              description="Evidence-grounded multi-agent research assistant for Alzheimer's disease.")

_jobs: "OrderedDict[str, JobStatus]" = OrderedDict()
_lock = threading.Lock()
_orchestrator: Orchestrator | None = None
_run_lock = threading.Semaphore(int(os.getenv("MAX_CONCURRENT_JOBS", "1")))  # local GPU: one at a time

EXAMPLES = [
    "What is the relationship between amyloid-beta accumulation and cognitive decline in Alzheimer's disease?",
    "Does plasma phosphorylated tau 217 accurately detect Alzheimer's disease pathology?",
    "What are the effects of anti-amyloid monoclonal antibodies such as lecanemab on cognitive decline?",
    "Is APOE4 associated with faster progression from mild cognitive impairment to Alzheimer's disease?",
    "What role does neuroinflammation mediated by microglia play in Alzheimer's disease progression?",
]


def get_orchestrator() -> Orchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = Orchestrator(ChatLLM())
    return _orchestrator


def _run_job(job_id: str, req: ResearchQuestion) -> None:
    job = _jobs[job_id]

    def progress(stage: str, state: str, detail: str) -> None:
        with _lock:
            for s in job.stages:
                if s.key == stage:
                    if state == "running" and not s.started_at:
                        s.started_at = _now()
                    if state in ("done", "failed", "skipped"):
                        s.finished_at = _now()
                    s.state, s.detail = state, detail
            job.log.append(f"[{_now()[11:19]}] {stage}: {detail}")

    with _run_lock:
        job.status = "running"
        try:
            job.report = get_orchestrator().run(req.question, req.max_papers, req.use_full_text, progress)
            job.status = "completed"
        except Exception as exc:  # noqa: BLE001
            log.exception("job %s failed", job_id)
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
            with _lock:
                for s in job.stages:
                    if s.state == "running":
                        s.state, s.detail = "failed", str(exc)[:300]


@app.on_event("startup")
def _warm_up() -> None:
    """Load the embedding model in the background so the first job does not pay for it."""
    from .retrieval import Embedder

    threading.Thread(target=lambda: Embedder.encode(["warm-up"]), daemon=True).start()


@app.get("/api/health")
def health():
    ok, info = check_llm()
    return {"status": "ok" if ok else "degraded", "llm_available": ok,
            "llm": info if ok else None, "llm_error": None if ok else info,
            "embedding_model": os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")}


@app.get("/api/examples")
def examples():
    return {"examples": EXAMPLES}


@app.post("/api/research", status_code=202)
def start_research(req: ResearchQuestion):
    ok, info = check_llm()
    if not ok:
        raise HTTPException(503, f"Local LLM unavailable: {info}")
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = JobStatus(job_id=job_id, question=req.question)
        while len(_jobs) > MAX_JOBS:
            _jobs.popitem(last=False)
    threading.Thread(target=_run_job, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/research/{job_id}")
def get_research(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job id")
    with _lock:
        return job.model_dump(mode="json")


@app.get("/api/research")
def list_research():
    return [{"job_id": j.job_id, "question": j.question, "status": j.status, "created_at": j.created_at}
            for j in reversed(_jobs.values())]


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")
