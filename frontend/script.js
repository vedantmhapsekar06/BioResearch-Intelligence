/* BioResearch Intelligence – dashboard logic (vanilla JS, no frameworks). */
"use strict";

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const STATUS_LABEL = {
  VERIFIED: "Verified", PARTIALLY_VERIFIED: "Partially verified", UNSUPPORTED: "Unsupported",
  CONTRADICTED: "Contradicted", UNVERIFIABLE: "Unverifiable",
};
const POLL_MS = 1500;

let report = null;
let pollTimer = null;
let startTime = null;
let statusFilter = "ALL";

/* ------------------------------------------------------------------ init */
async function init() {
  checkHealth();
  try {
    const { examples } = await (await fetch("/api/examples")).json();
    $("#examples").innerHTML = examples.map((q) => `<button type="button" class="chip">${esc(q)}</button>`).join("");
    $("#examples").addEventListener("click", (e) => {
      if (e.target.classList.contains("chip")) $("#question").value = e.target.textContent;
    });
  } catch { /* examples are optional */ }

  $("#research-form").addEventListener("submit", submitQuestion);
  $("#drawer-close").addEventListener("click", closeDrawer);
  $("#drawer-backdrop").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => e.key === "Escape" && closeDrawer());
  document.addEventListener("click", (e) => {
    const pub = e.target.closest("[data-pub]");
    if (pub) { e.preventDefault(); openPublication(pub.dataset.pub); }
  });

  const m = location.hash.match(/job=([a-f0-9]+)/);
  if (m) track(m[1]);
}

async function checkHealth() {
  const el = $("#health");
  try {
    const h = await (await fetch("/api/health")).json();
    el.classList.toggle("ok", h.llm_available);
    el.classList.toggle("bad", !h.llm_available);
    $("#health-text").textContent = h.llm_available ? `Model: ${h.llm}` : "Model unavailable";
    el.title = h.llm_error || `Embeddings: ${h.embedding_model}`;
  } catch {
    el.classList.add("bad");
    $("#health-text").textContent = "Backend unreachable";
  }
}

/* ------------------------------------------------------------- submit */
async function submitQuestion(e) {
  e.preventDefault();
  const question = $("#question").value.trim();
  if (question.length < 10) return alert("Please enter a complete research question.");
  const btn = $("#submit-btn");
  btn.disabled = true;
  try {
    const res = await fetch("/api/research", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question, max_papers: Number($("#max-papers").value), use_full_text: $("#full-text").checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail?.[0]?.msg || data.detail || res.statusText);
    location.hash = `job=${data.job_id}`;
    track(data.job_id);
  } catch (err) {
    alert(`Could not start research: ${err.message}`);
    btn.disabled = false;
  }
}

/* ------------------------------------------------------------- polling */
function track(jobId) {
  clearTimeout(pollTimer);
  $("#results").classList.add("hidden");
  $("#progress").classList.remove("hidden");
  $("#workflow-overview").classList.add("hidden");
  startTime = null;
  const tick = async () => {
    let job;
    try {
      const res = await fetch(`/api/research/${jobId}`);
      if (res.status === 404) { $("#progress").classList.add("hidden"); $("#submit-btn").disabled = false; return; }
      job = await res.json();
    } catch {
      pollTimer = setTimeout(tick, POLL_MS * 2);
      return;
    }
    renderProgress(job);
    if (job.status === "completed") {
      $("#submit-btn").disabled = false;
      renderReport(job.report);
    } else if (job.status === "failed") {
      $("#submit-btn").disabled = false;
    } else {
      pollTimer = setTimeout(tick, POLL_MS);
    }
  };
  tick();
}

function fmtDuration(a, b) {
  if (!a) return "";
  const s = Math.max(0, Math.round(((b ? new Date(b) : new Date()) - new Date(a)) / 1000));
  return s >= 60 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${s}s`;
}

function renderProgress(job) {
  $("#progress-question").textContent = job.question;
  startTime = job.created_at;
  const end = job.status === "completed" || job.status === "failed"
    ? job.stages.map((s) => s.finished_at).filter(Boolean).sort().pop() : null;
  $("#elapsed").textContent = `${job.status} · ${fmtDuration(startTime, end)}`;
  const icon = { done: "✓", failed: "!", skipped: "–" };
  $("#stages").innerHTML = job.stages.map((s) => `
    <li class="stage ${s.state}">
      <span class="icon">${icon[s.state] || ""}</span>
      <div><div class="name">${esc(s.name)}</div><div class="detail">${esc(s.detail || (s.state === "pending" ? "Waiting" : ""))}</div></div>
      <span class="time">${s.started_at ? fmtDuration(s.started_at, s.finished_at) : ""}</span>
    </li>`).join("") +
    (job.error ? `<li class="warning">Workflow failed: ${esc(job.error)}</li>` : "");
  $("#log").textContent = job.log.join("\n");
}

/* -------------------------------------------------------------- report */
function label(pubId) { return report.citation_labels[pubId] || "?"; }
function pubById(id) { return report.publications.find((p) => p.id === id); }
function citeBtn(pubId) { return `<button class="cite" data-pub="${esc(pubId)}">${label(pubId)}</button>`; }
function linkCitations(text) {
  const byLabel = Object.fromEntries(Object.entries(report.citation_labels).map(([k, v]) => [v, k]));
  return esc(text).replace(/\[(P\d+)\]/g, (m, l) => (byLabel[l] ? citeBtn(byLabel[l]) : m));
}
const catLabel = (c) => (c || "unknown").replace(/_/g, " ");

function renderReport(r) {
  report = r;
  $("#results").classList.remove("hidden");
  $("#result-question").textContent = r.question;
  $("#answer").innerHTML = linkCitations(r.answer).split(/\n+/).map((p) => `<p>${p}</p>`).join("");
  const st = $("#strength");
  st.className = `strength ${r.evidence_strength}`;
  st.textContent = `Evidence: ${r.evidence_strength}`;
  $("#strength-reason").textContent = `Evidence strength is graded by rules, not model confidence: ${r.evidence_strength_reason}`;
  $("#warnings").innerHTML = r.warnings.map((w) => `<div class="warning">⚠ ${esc(w)}</div>`).join("");

  const s = r.stats;
  const stats = [
    ["Publications", s.publications], ["Open-access full text", s.full_text], ["Claims checked", s.claims],
    ["Verified", s.verified], ["Partially verified", s.partially_verified],
    ["Rejected / unverifiable", (s.unsupported || 0) + (s.contradicted || 0) + (s.unverifiable || 0)],
  ];
  $("#stats").innerHTML = stats.map(([k, v]) => `<div class="stat"><div class="v">${v ?? 0}</div><div class="k">${k}</div></div>`).join("");

  const syn = r.synthesis;
  const theme = (t, cls, tag) => `
    <div class="theme"><span class="tag ${cls}">${tag}</span>
      <p>${esc(t.statement)} ${t.publication_ids.map(citeBtn).join("")}</p>
      <div class="meta">${t.study_categories.map(catLabel).join(", ")}${t.note ? " · " + esc(t.note) : ""}</div></div>`;
  $("#themes").innerHTML =
    (syn.multi_study_findings.map((t) => theme(t, "multi", `Supported by ${t.publication_ids.length} studies`)).join("") +
     syn.single_study_findings.map((t) => theme(t, "single", "Single study")).join("")) ||
    `<p class="empty">No verified findings.</p>`;
  $("#conflicts").innerHTML = syn.conflicts.length
    ? syn.conflicts.map((t) => `<div class="theme"><span class="tag conflict">Conflicting</span><p>${linkCitations(t.note || t.statement)}</p></div>`).join("")
    : `<p class="empty">No conflicting findings detected among verified claims${syn.multi_study_findings.length ? "; agreement is listed under the evidence summary" : ""}.</p>`;
  const list = (arr, empty) => (arr.length ? arr.map((x) => `<li>${linkCitationsLabelled(x)}</li>`).join("") : `<li class="empty">${empty}</li>`);
  $("#methods").innerHTML = list(syn.methodological_differences, "No notable differences detected.");
  $("#gaps").innerHTML = list(syn.evidence_gaps, "None identified.");
  $("#limitations").innerHTML = list(syn.limitations, "No limitations reported by the studies.");

  $("#comparison").innerHTML = `
    <thead><tr><th>#</th><th>Study</th><th>Type</th><th>Design</th><th>Population</th><th>n</th>
      <th>Biomarkers / interventions</th><th>Outcomes</th><th>Key verified finding</th><th>Source</th><th>Verified</th></tr></thead>
    <tbody>${syn.comparison_table.map((row) => `
      <tr data-pub="${esc(row.publication_id)}">
        <td class="lbl">${row.label}</td><td>${esc(row.title.slice(0, 70))}${row.title.length > 70 ? "…" : ""} <span class="muted">(${row.year ?? "n.d."})</span></td>
        <td><span class="cat">${esc(row.study_category)}</span></td><td>${esc(row.study_design)}</td>
        <td>${esc(row.population)}</td><td>${esc(row.sample_size)}</td><td>${esc(row.biomarkers_interventions)}</td>
        <td>${esc(row.outcomes)}</td><td class="finding">${esc(row.key_finding)}</td><td>${esc(row.source_basis)}</td>
        <td>${row.verified_claims}/${row.total_claims}</td></tr>`).join("")}</tbody>`;

  renderFilters();
  renderClaims();

  $("#references").innerHTML = r.publications.map((p) => `
    <li><span class="t" data-pub="${esc(p.id)}">${esc(p.title)}</span><br>
      <span class="muted">${esc(authorsShort(p.authors))} ${esc(p.journal || "")} ${p.year ?? ""}.</span>
      <div class="ids">${idLinks(p)}</div></li>`).join("");
  const plan = r.search_plan;
  $("#search-plan").innerHTML = plan
    ? `Search round ${plan.round}. Query: <code>${esc(plan.query)}</code> · Model: ${esc(r.model)}` : "";
  $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
}

function linkCitationsLabelled(text) {
  // synthesis strings use "P1:" style labels – make them clickable too
  const byLabel = Object.fromEntries(Object.entries(report.citation_labels).map(([k, v]) => [v, k]));
  return esc(text).replace(/\b(P\d+)\b/g, (m, l) => (byLabel[l] ? citeBtn(byLabel[l]) : m));
}

function authorsShort(a) {
  if (!a?.length) return "";
  return a.length > 3 ? `${a.slice(0, 3).join(", ")}, et al.` : `${a.join(", ")}.`;
}

function idLinks(p) {
  const out = [];
  if (p.pmid) out.push(`<a href="https://pubmed.ncbi.nlm.nih.gov/${esc(p.pmid)}/" target="_blank" rel="noopener">PMID ${esc(p.pmid)}</a>`);
  if (p.pmcid) out.push(`<a href="https://www.ncbi.nlm.nih.gov/pmc/articles/${esc(p.pmcid)}/" target="_blank" rel="noopener">${esc(p.pmcid)}</a>`);
  if (p.doi) out.push(`<a href="https://doi.org/${esc(p.doi)}" target="_blank" rel="noopener">DOI ${esc(p.doi)}</a>`);
  return out.join("");
}

function renderFilters() {
  const counts = { ALL: report.verifications.length };
  report.verifications.forEach((v) => (counts[v.status] = (counts[v.status] || 0) + 1));
  $("#status-filters").innerHTML = ["ALL", ...Object.keys(STATUS_LABEL)].filter((k) => counts[k])
    .map((k) => `<button class="filter ${k === statusFilter ? "active" : ""}" data-f="${k}">${k === "ALL" ? "All" : STATUS_LABEL[k]} (${counts[k]})</button>`).join("");
  $("#status-filters").onclick = (e) => {
    if (!e.target.dataset.f) return;
    statusFilter = e.target.dataset.f;
    renderFilters();
    renderClaims();
  };
}

function claimCard(v, open = false) {
  const c = v.checks;
  const pills = [];
  if (c.numbers_in_claim.length) {
    pills.push(c.numbers_missing_from_source.length
      ? `<span class="check-pill bad">Numbers missing in source: ${esc(c.numbers_missing_from_source.join(", "))}</span>`
      : `<span class="check-pill good">Numbers found in source: ${esc(c.numbers_found_in_source.join(", "))}</span>`);
  }
  if (c.causal_language_in_claim) pills.push(`<span class="check-pill ${c.source_is_observational ? "bad" : ""}">Causal wording${c.source_is_observational ? " on observational study" : ""}</span>`);
  if (c.extractor_quote_found === false) pills.push(`<span class="check-pill bad">Extractor's quote not found in source</span>`);
  if (c.extractor_quote_found === true) pills.push(`<span class="check-pill good">Extractor's quote located</span>`);
  pills.push(`<span class="check-pill">Retrieval similarity ${c.retrieval_similarity.toFixed(2)}</span>`);
  if (v.llm_status && v.llm_status !== v.status) pills.push(`<span class="check-pill bad">Model said ${STATUS_LABEL[v.llm_status]}; overridden by rule</span>`);
  return `
    <details class="claim" ${open ? "open" : ""}>
      <summary><span class="status ${v.status}">${STATUS_LABEL[v.status]}</span><span class="lbl">${label(v.publication_id)}</span><span>${esc(v.claim)}</span></summary>
      <div class="body">
        <div class="kv"><span class="k">Supporting publication</span><span><a href="#" data-pub="${esc(v.publication_id)}">${esc(pubById(v.publication_id)?.title || v.publication_id)}</a></span></div>
        <div class="kv"><span class="k">Source passage</span><span>${v.supporting_passage ? `<blockquote class="passage">${esc(v.supporting_passage)}</blockquote>` : '<span class="empty">No supporting passage located</span>'}</span></div>
        <div class="kv"><span class="k">Source location</span><span class="loc">${esc(v.source_location || "—")} · checked against ${esc(v.evidence_basis.replace("_", " "))}</span></div>
        <div class="kv"><span class="k">Verifier explanation</span><span>${esc(v.explanation)}</span></div>
        ${v.corrected_interpretation ? `<div class="kv"><span class="k">Corrected interpretation</span><span>${esc(v.corrected_interpretation)}</span></div>` : ""}
        <div class="kv"><span class="k">Independent checks</span><span class="checks">${pills.join("")}</span></div>
      </div>
    </details>`;
}

function renderClaims() {
  const vs = report.verifications.filter((v) => statusFilter === "ALL" || v.status === statusFilter);
  $("#claims").innerHTML = vs.map((v) => claimCard(v)).join("") || `<p class="empty">No claims.</p>`;
}

/* ------------------------------------------------------ publication drawer */
function openPublication(pubId) {
  const p = pubById(pubId);
  if (!p) return;
  const e = report.evidence.find((x) => x.publication_id === pubId) || {};
  const vs = report.verifications.filter((v) => v.publication_id === pubId);
  const field = (k, v) => `<div class="kv"><span class="k">${k}</span><span>${v ? esc(v) : '<span class="empty">Not reported</span>'}</span></div>`;
  const arr = (a) => (a?.length ? a.join("; ") : null);
  const full = p.passages.filter((x) => !x.location.startsWith("Abstract"));
  $("#drawer-body").innerHTML = `
    <span class="lbl cite">${label(pubId)}</span> <span class="cat">${esc(catLabel(e.study_category))}</span>
    <h2>${esc(p.title)}</h2>
    <p class="muted small">${esc(authorsShort(p.authors))} <i>${esc(p.journal || "")}</i> ${p.year ?? ""}</p>
    <div class="pill-row">${idLinks(p)}</div>
    <div class="pill-row">
      <span class="check-pill">Sources: ${esc(p.source_db.join(", "))}</span>
      <span class="check-pill ${p.full_text_retrieved ? "good" : "bad"}">${p.full_text_retrieved ? "Open-access full text retrieved" : "Abstract only – full text not accessible"}</span>
      <span class="check-pill">Relevance ${p.relevance_score.toFixed(2)}</span>
    </div>
    <div class="section"><h4>Extracted study information</h4>
      ${e.extraction_error ? `<div class="warning">${esc(e.extraction_error)}</div>` : ""}
      ${field("Objective", e.objective)}${field("Study design", e.study_design)}${field("Population", e.population)}
      ${field("Sample size", e.sample_size)}${field("Biomarkers", arr(e.biomarkers))}${field("Interventions", arr(e.interventions))}
      ${field("Outcome measures", arr(e.outcome_measures))}${field("Statistics", arr(e.statistics))}
      ${field("Limitations", arr(e.limitations))}${field("Authors' conclusion", e.conclusion)}
    </div>
    <div class="section"><h4>Claims and verification (${vs.length})</h4>${vs.map((v) => claimCard(v, false)).join("") || '<p class="empty">No claims extracted.</p>'}</div>
    <div class="section"><h4>Abstract</h4><div class="abstract">${esc(p.abstract || "No abstract available.")}</div></div>
    ${full.length ? `<div class="section"><h4>Accessible full text (${full.length} passages)</h4><div class="fulltext">${full.map((x) => `<p><span class="loc">${esc(x.location)}</span><br>${esc(x.text)}</p>`).join("")}</div></div>` : ""}`;
  $("#drawer").classList.remove("hidden");
  $("#drawer-backdrop").classList.remove("hidden");
  $("#drawer").scrollTop = 0;
}

function closeDrawer() {
  $("#drawer").classList.add("hidden");
  $("#drawer-backdrop").classList.add("hidden");
}

init();
