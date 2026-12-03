"use strict";
/* ResumeLens front-end. No frameworks, no external scripts. All user text is inserted
   with textContent (via h()), so nothing a resume contains can inject markup. */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  kids.flat().forEach(k => { if (k != null && k !== false) e.append(k instanceof Node ? k : document.createTextNode(k)); });
  return e;
}
const pct = x => Math.round(x * 100) + "%";
const nice = s => String(s).replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase()).replace(/\bMl\b/, "ML").replace(/\bDevops\b/, "DevOps");
const size = b => b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB";
const tone = p => p >= .7 ? "var(--teal)" : p >= .45 ? "var(--amber)" : "var(--coral)";
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("on"); setTimeout(() => t.classList.remove("on"), 2600); }

const SAMPLE_RESUME = `Priya Sharma
priya.sharma@gmail.com | +91 98765 43210 | linkedin.com/in/priyasharma | github.com/priyas | Rajkot, Gujarat

Summary
Data analyst with 4 years of experience turning messy data into decisions. Strong in Python, SQL and dashboards.

Experience
Data Analyst, Infosys, Jan 2021 - Present
- Built Tableau dashboards that cut weekly reporting time by 40%
- Developed machine learning models with scikit-learn and pandas to predict churn, improving retention by 12%
- Automated ETL pipelines in SQL and Python for 5 teams, saving 120 hours per month

Junior Analyst, TCS, Jun 2019 - Dec 2020
- Analysed sales data in Excel and SQL and shared weekly insights with 30 managers
- Improved forecast accuracy by 18% using statistical methods

Education
B.Tech in Computer Science, Gujarat Technological University, 2019

Skills
Python, SQL, Tableau, Excel, pandas, scikit-learn, machine learning, statistics, data visualization

Certifications
Google Data Analytics Certificate`;

/* ================================ routing ================================ */
const VIEWS = ["analyze", "build", "improve", "compare", "model"];
function route() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "analyze";
  $$("[data-view-panel]").forEach(p => p.classList.toggle("hidden", p.id !== "view-" + v));
  $$("nav a").forEach(a => a.classList.toggle("on", a.dataset.view === v));
  window.scrollTo({ top: 0 });
  if (v === "model") loadModel();
  if (v === "build" && window.wizardOpen) window.wizardOpen();
  if (v === "improve" && window.improveOpen) window.improveOpen();
}
window.addEventListener("hashchange", route);

/* ============================ model status dot ============================ */
async function refreshStatus() {
  const dot = $("#status");
  try {
    const m = await (await fetch("/api/model")).json();
    dot.classList.toggle("bad", !m.ready);
    $("span", dot).textContent = m.ready ? "Model ready" : "Model needs training";
  } catch { dot.classList.add("bad"); $("span", dot).textContent = "Server not reachable"; }
}

/* ============================ photo (OCR) availability ============================ */
window.OCR = { available: true };
fetch("/api/health").then(r => r.json()).then(d => {
  window.OCR = d.ocr || { available: true };
  $$("[data-ocrnote]").forEach(n => n.classList.toggle("hidden", !!window.OCR.available));
}).catch(() => { });
const IMG_RE = /\.(png|jpe?g|webp|bmp|tiff?)$/i;
function ocrBlocked(file) { return file && IMG_RE.test(file.name) && !window.OCR.available; }

/* ============================ analyze: inputs ============================ */
let mode = "file";
const fileIn = $("#resumeFile"), picked = $("#picked");
function setMode(m) {
  mode = m;
  $('[data-pane="file"]').classList.toggle("hidden", m !== "file");
  $('[data-pane="text"]').classList.toggle("hidden", m !== "text");
  $("#toggleMode").textContent = m === "file" ? "Paste text instead" : "Upload a file instead";
}
$("#toggleMode").addEventListener("click", () => setMode(mode === "file" ? "text" : "file"));
function showPicked() {
  const f = fileIn.files[0];
  picked.classList.toggle("on", !!f);
  if (f) { $("#pickedName").textContent = f.name; $("#pickedSize").textContent = size(f.size) + " · ready"; }
}
fileIn.addEventListener("change", showPicked);
$("#pickedClear").addEventListener("click", () => { fileIn.value = ""; showPicked(); });
$("#useSample").addEventListener("click", () => { fileIn.value = ""; showPicked(); setMode("text"); $("#resumeText").value = SAMPLE_RESUME; toast("Sample resume added — hit Analyze"); });
$("#jdToggle").addEventListener("change", e => {
  $("#jdBox").classList.toggle("off", !e.target.checked);
  if (e.target.checked) $("#jdText").focus();
});
$("#useJd").addEventListener("click", () => { $("#jdToggle").checked = true; $("#jdBox").classList.remove("off"); $("#jdText").value = window.SAMPLE_JD; });

function wireDrop(drop, input, after) {
  drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => { if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; after(); } });
}
wireDrop($(".drop", $("#analyzeForm")), fileIn, showPicked);

/* ============================ analyze: submit ============================ */
const LOAD_MSGS = ["Reading your resume…", "Spotting your skills…", "Checking sections and dates…",
  "Counting the numbers recruiters love…", "Working out your score…", "Writing your feedback…"];
let loadTimer;
function startLoading(first) {
  $("#loading").classList.remove("hidden"); $("#results").replaceChildren();
  let i = 0, w = 8; const bar = $("#loadBar"), msg = $("#loadMsg");
  msg.textContent = first ? "Warming up the model (the first check takes a little longer)…" : LOAD_MSGS[0];
  bar.style.width = w + "%";
  clearInterval(loadTimer);
  loadTimer = setInterval(() => {
    i = Math.min(i + 1, LOAD_MSGS.length - 1); w = Math.min(w + 14, 92);
    if (!(first && i < 2)) msg.textContent = LOAD_MSGS[i];
    bar.style.width = w + "%";
  }, 1100);
}
function stopLoading() { clearInterval(loadTimer); $("#loading").classList.add("hidden"); }
function showErr(el, text) { el.textContent = text; el.classList.add("on"); el.scrollIntoView({ block: "center", behavior: "smooth" }); }

let firstRun = true;
$("#analyzeForm").addEventListener("submit", async e => {
  e.preventDefault();
  const err = $("#err"); err.classList.remove("on");
  const useJd = $("#jdToggle").checked, jd = $("#jdText").value.trim();
  const file = fileIn.files[0], text = $("#resumeText").value.trim();

  if (mode === "file" && ocrBlocked(file)) return showErr(err, window.OCR.help || "Photo reading is not set up yet. Paste the text or upload a PDF / DOCX instead.");
  if (mode === "file" && !file) return showErr(err, text ? "You've pasted text but the paste box is hidden. Switch to “Paste text instead”, or choose a file." : "Please add your resume first. Drop a file in step 1, or choose “Paste text instead”.");
  if (mode === "text" && text.split(/\s+/).filter(Boolean).length < 20) return showErr(err, "That looks too short to analyze. Paste your whole resume (at least a few lines).");
  if (useJd && jd.split(/\s+/).filter(Boolean).length < 10) return showErr(err, "The job description is empty or very short. Paste the full posting, or switch the comparison off.");

  const fd = new FormData();
  if (mode === "file") fd.append("resume_file", file); else fd.append("resume_text", text);
  if (useJd) fd.append("jd_text", jd);

  const btn = $("#goBtn"), label = btn.textContent;
  btn.disabled = true; btn.replaceChildren(h("span", { class: "spin" }), "Analyzing…");
  startLoading(firstRun);
  $("#loading").scrollIntoView({ behavior: "smooth", block: "center" });
  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    let d; try { d = await r.json(); } catch { d = { error: "The server sent back something unreadable." }; }
    if (!r.ok) throw new Error(d.error || "Something went wrong.");
    firstRun = false; window.lastResumeText = d.resume_text || "";
    stopLoading(); renderAnalysis(d);
    $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (ex) {
    stopLoading();
    showErr(err, ex.message === "Failed to fetch" ? "Couldn't reach the app. Is the terminal window with `python app/app.py` still running?" : ex.message);
  } finally { btn.disabled = false; btn.textContent = label; }
});

/* ============================ analyze: results ============================ */
const FRIENDLY = {
  completeness: ["Completeness", "Does it have all the key sections?"],
  contact: ["Contact details", "Can a recruiter reach you easily?"],
  skills: ["Skills", "Are your tools and skills clear?"],
  experience: ["Experience", "Dated roles with enough detail"],
  impact: ["Impact", "Numbers and results, not just duties"],
  readability: ["Readability", "Length and clarity"],
};
function verdict(s) {
  if (s >= 80) return ["Strong resume. Recruiters will notice.", "var(--teal-bg)", "#066d61", "Excellent"];
  if (s >= 65) return ["Good foundation. A few quick wins will make it shine.", "var(--sky-bg)", "#1d4e9e", "Good"];
  if (s >= 45) return ["Decent start, but it needs some work.", "var(--amber-bg)", "#8a5200", "Needs work"];
  return ["Let's rebuild this together. The fixes below will help most.", "var(--coral-bg)", "#a32b12", "Needs a rework"];
}
function ring(score, max) {
  const p = score / max, r = 80, c = 2 * Math.PI * r, ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  [["width", 190], ["height", 190], ["viewBox", "0 0 190 190"]].forEach(([a, v]) => svg.setAttribute(a, v));
  const mk = (stroke, off) => {
    const k = document.createElementNS(ns, "circle");
    [["cx", 95], ["cy", 95], ["r", r], ["fill", "none"], ["stroke-width", 15], ["stroke", stroke], ["stroke-linecap", "round"]].forEach(([a, v]) => k.setAttribute(a, v));
    if (off != null) { k.setAttribute("stroke-dasharray", c); k.setAttribute("stroke-dashoffset", c); k.style.transition = "stroke-dashoffset 1.1s cubic-bezier(.2,.8,.2,1)"; requestAnimationFrame(() => requestAnimationFrame(() => k.setAttribute("stroke-dashoffset", off))); }
    return k;
  };
  svg.append(mk("#f3eee2"), mk(tone(p), c * (1 - p)));
  return h("div", { class: "ring" }, svg, h("div", { class: "num" }, h("b", {}, String(Math.round(score))), h("span", {}, "out of " + max)));
}
const tile = (cls, l, v) => h("div", { class: "tile " + cls }, h("small", {}, l), h("b", {}, String(v)));
const list = (cls, items) => h("ul", { class: "list " + cls }, items.map(t => h("li", {}, t)));
const card = (...k) => h("section", { class: "card" }, ...k);

function roleBlock(c, p) {
  if (c.confidence === "low") {
    const areas = Object.entries(p.skills_by_bucket).sort((a, b) => b[1].length - a[1].length).slice(0, 3).map(([b]) => nice(b));
    return h("div", {},
      h("div", { class: "roles" }, h("small", {}, areas.length ? "Your strongest skill areas:" : "Role match:"),
        areas.map(a => h("span", { class: "pill" }, a))),
      h("p", { class: "note", style: "margin:8px 0 0" }, "It doesn't closely match any of the 24 job categories the model knows. That's common for newer fields such as data science."));
  }
  const list = c.confidence === "high" ? c.top.slice(0, 1) : c.top;
  return h("div", { class: "roles" }, h("small", {}, c.confidence === "high" ? "Reads clearly like:" : "Best guess at your field:"),
    list.map(t => h("span", { class: "pill" }, t.category)));
}

function renderAnalysis(d, opt = {}) {
  const q = d.quality, p = d.parsed, e = p.experience, c = d.classification.display;
  const [headline, gbg, gfg, gname] = verdict(q.total);
  const out = [];

  // 1. summary
  out.push(card(h("div", { class: "top" },
    ring(q.total, 100),
    h("div", {},
      h("span", { class: "grade", style: `background:${gbg};color:${gfg}` }, gname + " · grade " + (q.grade || "").split(" ")[0]),
      h("h2", {}, headline),
      opt.extras ? h("div", { class: "roles" }, h("small", {}, "Aiming for:"), h("span", { class: "pill" }, opt.target)) : roleBlock(c, p),
      h("div", { class: "tiles" },
        tile("t1", "Experience", (e.years_experience || 0) + " yrs"), tile("t2", "Roles found", e.n_positions),
        tile("t3", "Level", e.seniority), tile("t4", "Education", p.education.highest_degree || "Not found"),
        tile("t5", "Skills found", p.n_skills), tile("t6", "Words read", d.extracted_words))))));

  if (opt.extras) out.push(...opt.extras);

  // 2. top fixes (checkable)
  const sug = q.suggestions || [];
  if (sug.length) {
    const first = sug.slice(0, 3), prog = h("span", { class: "prog" }, "0 of " + first.length + " done");
    let done = 0;
    const cards = first.map((t, i) => {
      const el = h("div", { class: "fix", role: "checkbox", "aria-checked": "false", tabindex: "0" },
        h("div", { class: "cb" }, "✓"), h("div", {}, h("div", { class: "n" }, "Fix #" + (i + 1)), h("p", {}, t)));
      const toggle = () => { const on = el.classList.toggle("done"); el.setAttribute("aria-checked", on); done += on ? 1 : -1; prog.textContent = done + " of " + first.length + " done"; if (done === first.length) toast("Nice work. Re-upload to see your new score."); };
      el.addEventListener("click", toggle);
      el.addEventListener("keydown", ev => { if (ev.key === " " || ev.key === "Enter") { ev.preventDefault(); toggle(); } });
      return el;
    });
    out.push(card(h("div", { style: "display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:baseline" },
      h("h3", { class: "h3" }, "Start here: your top " + first.length + " fixes"), prog),
      h("p", { class: "sub", style: "margin:2px 0 0" }, "Tick them off as you go."), h("div", { class: "fixes" }, cards)));
  }

  // 3. breakdown
  const bars = Object.entries(q.breakdown).map(([k, v]) => {
    const mx = q.max_points[k], i = h("i"), [nm, hint] = FRIENDLY[k] || [nice(k), ""];
    i.style.background = tone(v / mx);
    requestAnimationFrame(() => requestAnimationFrame(() => i.style.width = Math.max(3, v / mx * 100) + "%"));
    return h("div", { class: "bar2" }, h("div", { class: "l" }, h("span", {}, nm, h("small", {}, hint)), h("span", {}, v + " / " + mx)), h("div", { class: "t" }, i));
  });
  out.push(card(h("h3", { class: "h3" }, "Where your points come from"), h("div", { class: "bars" }, bars)));

  // 4. strengths / issues
  const two = h("div", { class: "two" });
  two.append(card(h("h3", { class: "h3" }, "What's working"), q.strengths.length ? list("good", q.strengths) : h("div", { class: "empty" }, "Nothing stands out yet. The fixes above will change that.")));
  two.append(card(h("h3", { class: "h3" }, "What to improve"), q.issues.length ? list("bad", q.issues) : h("div", { class: "empty" }, "No major problems found. Nice.")));
  out.push(two);

  // 5. skills
  const buckets = Object.entries(p.skills_by_bucket);
  out.push(card(h("h3", { class: "h3" }, "Skills we found"),
    buckets.length ? buckets.map(([b, s], i) => h("div", {}, h("div", { class: "bk" }, nice(b)), h("div", { class: "chips" }, s.map(x => h("span", { class: "chip b" + (i % 4) }, x)))))
      : h("div", { class: "empty", style: "margin-top:12px" }, "We couldn't spot any known skills. Add a clear “Skills” section listing the tools and technologies you use.")));

  // 6. more ideas
  if (sug.length > 3) out.push(card(h("h3", { class: "h3" }, "More ideas"), list("tip", sug.slice(3))));

  // 7. job match
  if (d.job_match) out.push(matchCard(d.job_match, d.calibrated));

  // actions
  out.push(h("div", { class: "actions" },
    h("button", { class: "btn alt sm", type: "button", onclick: () => window.print() }, "Print or save as PDF"),
    h("button", { class: "btn alt sm", type: "button", onclick: () => copyChecklist(d) }, "Copy my checklist"),
    d.resume_text ? h("button", { class: "btn sm", type: "button", onclick: () => { window.lastResumeText = d.resume_text; location.hash = "#improve"; } }, "Improve this resume →") : null,
    opt.onEdit ? h("button", { class: "btn sm", type: "button", onclick: opt.onEdit }, "← Edit my details")
      : h("button", { class: "btn alt sm", type: "button", onclick: () => { window.scrollTo({ top: 0, behavior: "smooth" }); } }, "Check another resume")));
  $(opt.mount || "#results").replaceChildren(...out);
}

function matchCard(m, calibrated) {
  const sc = m.overall_score, col = tone(sc);
  const body = [h("div", { class: "match" },
    h("div", {}, h("div", { class: "big", style: "color:" + col }, pct(sc)), h("b", {}, m.verdict)),
    h("div", { class: "tiles", style: "margin-top:0" },
      tile("t2", "Required skills you have", pct(m.required_coverage)),
      tile("t1", "Experience fit", m.resume_years + " vs " + (m.jd_years_required ?? "—") + " yrs"),
      tile("t3", "Wording match", pct(calibrated ? m.semantic_percentile : m.semantic_score))))];
  const two = h("div", { class: "two", style: "margin-top:18px" });
  two.append(h("div", {}, h("div", { class: "bk" }, "You already show"),
    m.matched_skills.length ? h("div", { class: "chips" }, m.matched_skills.map(s => h("span", { class: "chip ok" }, s))) : h("div", { class: "empty" }, "None of the required skills were found yet.")));
  two.append(h("div", {}, h("div", { class: "bk" }, "Missing, and required"),
    m.missing_required.length ? h("div", { class: "chips" }, m.missing_required.map(s => h("span", { class: "chip miss" }, s))) : h("div", { class: "empty" }, "You cover every required skill. 🎉")));
  body.push(two);
  if (m.missing_preferred.length) body.push(h("div", { class: "bk" }, "Nice to have"), h("div", { class: "chips" }, m.missing_preferred.map(s => h("span", { class: "chip" }, s))));
  if (m.recommendations.length) body.push(h("div", { class: "bk", style: "margin-top:20px" }, "How to close the gap"), list("tip", m.recommendations));
  return card(h("h3", { class: "h3" }, "How well you fit this job"), ...body);
}

function copyChecklist(d) {
  const lines = ["My resume checklist (score " + Math.round(d.quality.total) + "/100)", ""];
  (d.quality.suggestions || []).forEach((s, i) => lines.push((i + 1) + ". " + s));
  if (d.job_match) { lines.push("", "Missing required skills: " + (d.job_match.missing_required.join(", ") || "none")); }
  navigator.clipboard.writeText(lines.join("\n")).then(() => toast("Checklist copied"), () => toast("Couldn't copy. Select and copy manually."));
}

/* ============================ compare candidates ============================ */
const scFiles = $("#scFiles"), scPicked = $("#scPicked");
function showSc() {
  const n = scFiles.files.length; scPicked.classList.toggle("on", n > 0);
  $("#scName").textContent = n === 1 ? scFiles.files[0].name : n + " files selected";
}
scFiles.addEventListener("change", showSc);
$("#scClear").addEventListener("click", () => { scFiles.value = ""; showSc(); });
wireDrop($(".drop", $("#screenForm")), scFiles, showSc);
$("#scUseJd").addEventListener("click", () => { $("#scJd").value = window.SAMPLE_JD; });

$("#screenForm").addEventListener("submit", async e => {
  e.preventDefault();
  const err = $("#scErr"); err.classList.remove("on");
  if (!$("#scJd").value.trim()) return showErr(err, "Add the job description first. It's what the resumes are ranked against.");
  if (!scFiles.files.length) return showErr(err, "Choose at least one resume file.");
  const fd = new FormData(); fd.append("jd_text", $("#scJd").value.trim());
  [...scFiles.files].forEach(f => fd.append("resume_files", f));
  const btn = $("#scBtn"), label = btn.textContent; btn.disabled = true; btn.replaceChildren(h("span", { class: "spin" }), "Ranking…");
  try {
    const r = await fetch("/api/screen", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Failed.");
    renderScreen(d); $("#scResults").scrollIntoView({ behavior: "smooth" });
  } catch (ex) { showErr(err, ex.message); }
  finally { btn.disabled = false; btn.textContent = label; }
});
function renderScreen(d) {
  const head = ["Rank", "Resume", "Match", "Verdict", "Quality", "Years", "Missing required skills"];
  const rows = d.results.map((r, i) => h("tr", {},
    h("td", {}, h("span", { class: "rk " + (i < 3 ? "r" + (i + 1) : "") }, String(i + 1))),
    h("td", {}, h("b", {}, r.name), h("div", { class: "note" }, r.predicted_category)),
    h("td", {}, h("span", { class: "mbar" }, h("i", { style: `width:${Math.round(r.match_score * 100)}%;background:${tone(r.match_score)}` })), h("b", {}, pct(r.match_score))),
    h("td", {}, r.verdict), h("td", {}, String(r.quality_score)), h("td", {}, String(r.years_experience)),
    h("td", {}, r.missing_required.slice(0, 4).join(", ") || "None")));
  const csv = [["rank", "resume", "match", "verdict", "quality", "years", "category", "missing_required"],
    ...d.results.map((r, i) => [i + 1, r.name, r.match_score, r.verdict, r.quality_score, r.years_experience, r.predicted_category, r.missing_required.join("; ")])]
    .map(row => row.map(v => '"' + String(v).replace(/"/g, '""') + '"').join(",")).join("\n");
  const kids = [h("div", { style: "display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap" },
    h("h3", { class: "h3" }, "Ranked: " + d.results.length + " resume" + (d.results.length === 1 ? "" : "s")),
    h("a", { class: "btn alt sm", download: "ranking.csv", href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), style: "text-decoration:none" }, "Download CSV"))];
  if (d.skipped?.length) kids.push(list("bad", d.skipped.map(s => s.file + ": " + s.reason)));
  kids.push(h("div", { class: "tw" }, h("table", {}, h("thead", {}, h("tr", {}, head.map(x => h("th", {}, x)))), h("tbody", {}, rows))));
  $("#scResults").replaceChildren(card(...kids));
}

/* ============================ model page ============================ */
let poll;
async function loadModel() {
  const body = $("#modelBody");
  let m; try { m = await (await fetch("/api/model")).json(); } catch { body.replaceChildren(card(h("div", { class: "empty" }, "Couldn't reach the server."))); return; }
  const fmt = v => v == null ? "—" : (v * 100).toFixed(1) + "%";
  const st = (cls, v, l) => h("div", { class: "stat tile " + cls }, h("b", {}, v), h("small", {}, l));
  const nodes = [];

  nodes.push(card(h("h3", { class: "h3" }, "How good is it?"),
    h("div", { class: "stats", style: "margin-top:14px" },
      st("t2", fmt(m.accuracy), "Exact job category right"), st("t1", fmt(m.top3), "Right answer in top 3"),
      st("t3", fmt(m.macro_f1), "Macro-F1 (fair across categories)"), st("t4", m.n_train ? (m.n_train + m.n_test).toLocaleString() : "—", "Resumes used"),
      st("t6", m.n_classes ?? "—", "Job categories")),
    h("p", { class: "note", style: "margin-top:14px" },
      `In plain words: if you show the model 100 resumes it has never seen, it names the exact job category for about ${Math.round((m.accuracy || 0) * 100)} of them, and the correct one is among its top three guesses for about ${Math.round((m.top3 || 0) * 100)}. Some categories overlap heavily (for example Consultant and Business Development), so a perfect score isn't realistic.`)));

  if (m.comparison?.length) {
    const max = Math.max(...m.comparison.map(r => r.cv_f1_macro));
    nodes.push(card(h("h3", { class: "h3" }, "Seven models, one winner for this site"),
      h("p", { class: "sub" }, "Each was cross-validated on the training resumes (macro-F1). We use the Linear SVM: about as accurate as the Random Forest, but several times faster and its decisions can be explained."),
      h("div", { class: "cmp" }, m.comparison.map(r => h("div", { class: "row" + (r.model === "LinearSVC" ? " win" : "") },
        h("span", {}, r.model === "LinearSVC" ? r.model + " ★" : r.model), h("div", { class: "t" }, h("i", { style: `width:${(r.cv_f1_macro / max * 100).toFixed(0)}%` })), h("span", {}, (r.cv_f1_macro * 100).toFixed(1) + "%"))))));
  }

  if (m.strongest?.length) {
    nodes.push(h("div", { class: "two" },
      card(h("h3", { class: "h3" }, "Easiest to recognise"), h("div", { class: "chips" }, m.strongest.map(s => h("span", { class: "chip ok" }, s.name + " · " + Math.round(s.f1 * 100) + "%")))),
      card(h("h3", { class: "h3" }, "Hardest to recognise"), h("div", { class: "chips" }, m.weakest.map(s => h("span", { class: "chip miss" }, s.name + " · " + Math.round(s.f1 * 100) + "%"))))));
  }

  const when = m.trained_at ? new Date(m.trained_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "unknown";
  const bar = h("i"), msg = h("p", { class: "note", style: "margin:10px 0 0" }), btn = h("button", { class: "btn", type: "button" }, "Retrain the model");
  const wrap = h("div", { class: "tpb hidden" }, bar);
  btn.addEventListener("click", async () => {
    btn.disabled = true; btn.replaceChildren(h("span", { class: "spin" }), "Training…"); wrap.classList.remove("hidden");
    await fetch("/api/train", { method: "POST" }); watch(bar, msg, btn, wrap);
  });
  nodes.push(h("section", { class: "card train" },
    h("h3", { class: "h3" }, "Train it again"),
    h("p", { class: "sub", style: "margin-bottom:12px" }, `Last trained ${when} · scikit-learn ${m.sklearn}. Retraining takes about half a minute and uses the resume dataset in the project's data folder. The site keeps working while it trains.`),
    btn, wrap, msg));
  body.replaceChildren(...nodes);
  const s = await (await fetch("/api/train/status")).json();
  if (s.state === "running") { btn.disabled = true; btn.replaceChildren(h("span", { class: "spin" }), "Training…"); wrap.classList.remove("hidden"); watch(bar, msg, btn, wrap); }
}
function watch(bar, msg, btn, wrap) {
  clearInterval(poll);
  poll = setInterval(async () => {
    let s; try { s = await (await fetch("/api/train/status")).json(); } catch { return; }
    bar.style.width = s.pct + "%"; msg.textContent = s.message || "";
    if (s.state === "done") { clearInterval(poll); toast("Model retrained ✓"); refreshStatus(); loadModel(); }
    if (s.state === "error") { clearInterval(poll); btn.disabled = false; btn.textContent = "Try again"; msg.textContent = "Training failed: " + s.error; msg.style.color = "#a32b12"; }
  }, 900);
}

/* ================================ start ================================ */
setMode("file"); route(); refreshStatus();
