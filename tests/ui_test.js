// ui_test.js: drives the real page in a headless DOM (jsdom) against a running server.
// Setup:  cd tests && npm install jsdom@24   |  Run:  python app/app.py  (in another terminal)
//         node tests/ui_test.js
const { JSDOM, VirtualConsole } = require("jsdom");
const fs = require("fs");

const base = process.env.RESUMELENS_URL || "http://127.0.0.1:5000";
const path = require("path");
const appJs = fs.readFileSync(path.join(__dirname, "..", "app", "static", "app.js"), "utf8");
const SAMPLE_RESUME = `Priya Sharma
priya.sharma@gmail.com | +91 98765 43210 | linkedin.com/in/priyasharma | Rajkot, Gujarat

Summary
Data analyst with 4 years of experience turning messy data into decisions. Strong in Python, SQL and dashboards.

Experience
Data Analyst, Infosys, Jan 2021 - Present
- Built Tableau dashboards that cut weekly reporting time by 40%
- Developed machine learning models with scikit-learn and pandas to predict churn, improving retention by 12%
- Automated ETL pipelines in SQL and Python for 5 teams, saving 120 hours per month

Junior Analyst, TCS, Jun 2019 - Dec 2020
- Analysed sales data in Excel and SQL and shared weekly insights with 30 managers

Education
B.Tech in Computer Science, Gujarat Technological University, 2019

Skills
Python, SQL, Tableau, Excel, pandas, scikit-learn, machine learning, statistics, data visualization

Certifications
Google Data Analytics Certificate`;
const JD = `Senior Data Analyst\n\nWe are looking for a Senior Data Analyst with 5+ years of experience.\n\nRequirements:\n- Strong SQL and Python\n- Experience building ETL pipelines and data warehousing\n- Data visualization using Tableau or Power BI\n- Solid statistics and A/B testing background\n- Excellent communication skills\n\nPreferred:\n- Exposure to AWS\n- Machine learning familiarity\n- Experience with Spark\n`;

const errors = [];
const vc = new VirtualConsole();
vc.on("jsdomError", e => errors.push("jsdomError: " + (e.message || e)));
vc.on("error", e => errors.push("console.error: " + e));

let passed = 0, failed = 0;
function check(name, cond, extra = "") {
  if (cond) { passed++; console.log("  PASS  " + name); }
  else { failed++; console.log("  FAIL  " + name + (extra ? "  -> " + extra : "")); }
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitFor(fn, timeout = 20000, step = 150) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    try { const v = fn(); if (v) return v; } catch (_) {}
    await sleep(step);
  }
  return null;
}

(async () => {
  const html = await (await fetch(base + "/")).text();
  const dom = new JSDOM(html, { url: base + "/", runScripts: "outside-only", pretendToBeVisual: true, virtualConsole: vc });
  const w = dom.window, d = w.document;
  const $ = s => d.querySelector(s);
  const $$ = s => [...d.querySelectorAll(s)];
  const text = el => (el ? el.textContent : "");

  // jsdom lacks these browser APIs; stub them.
  w.scrollTo = () => {};
  w.print = () => {};
  w.HTMLElement.prototype.scrollIntoView = () => {};
  w.URL.createObjectURL = () => "blob:test";
  Object.defineProperty(w.navigator, "clipboard", { value: { writeText: async () => {} }, configurable: true });
  // bridge jsdom's fetch to the real server
  w.fetch = async (url, opts = {}) => {
    let body = opts.body;
    if (body && typeof body.entries === "function") {
      const fd = new FormData();
      for (const [k, v] of body.entries()) fd.append(k, v);
      body = fd;
    }
    let r; try { r = await fetch(base + url, { method: opts.method || "GET", body }); } catch (e) { console.log("BRIDGE FAIL", url, e.cause && e.cause.code, e.message); throw e; }
    const t = await r.text();
    return { ok: r.ok, status: r.status, json: async () => JSON.parse(t), text: async () => t };
  };
  w.SAMPLE_JD = JD;
  w.eval(appJs);
  await sleep(300);

  console.log("\n[1] startup and field selector");
  const optsOk = await waitFor(() => $("#fieldSelect").options.length === 25);
  check("field select lists auto + 24 fields", !!optsOk, `options=${$("#fieldSelect").options.length}`);
  check("auto-detect is the default", $("#fieldSelect").value === "");
  check("options summary shows three analyses",
    $$("#optsSummary .opt").length === 3, `got ${$$("#optsSummary .opt").length}`);
  const status = await waitFor(() => text($("#status")).includes("Model"));
  check("model status dot updates", !!status, text($("#status")));

  console.log("\n[2] analyze a pasted resume, auto field");
  $("#useSample").click();
  check("sample switches to paste mode", !$('[data-pane="text"]').classList.contains("hidden"));
  $("#goBtn").click();
  const res = await waitFor(() => $("#results") && text($("#results")).includes("How you fit"), 30000);
  check("field analysis card renders", !!res, text($("#results")).slice(0, 120));
  const fc = $("#results");
  check("shows 'Detected automatically' label", text(fc).includes("Detected automatically"));
  check("summary score ring rendered", !!$("#results .ring"));
  check("component bars rendered (3)", $$("#results .bar2").length >= 3, `bars=${$$("#results .bar2").length}`);
  check("changes list rendered with priority tags", $$("#results .prio").length >= 1, `prio=${$$("#results .prio").length}`);
  check("priority tags are high/medium/low", $$("#results .prio").every(p => ["High", "Medium", "Low"].includes(p.textContent)));
  check("field-specific wording (not generic) in changes",
    $$("#results .chg .act").some(a => /typical|resumes|field|Add /i.test(a.textContent)));
  check("'Not the right field?' correction box present", text(fc).includes("Not the right field?"));
  check("alternatives rendered", text(fc).includes("Also fits your resume"));
  check("quality rubric section still present", text(fc).includes("Where your points come from"));
  check("no 'Hr' mis-capitalisation in detected field", !text(fc).includes(" Hr"));

  const detectedLabel = (text(fc).match(/We detected ([^(]+?) \(/) || [])[1] || "";
  check("correction note names the detected field", detectedLabel.length > 1, detectedLabel);

  console.log("\n[3] direct correction: re-analyse as a different field");
  const corrSel = $("#results select.inp");
  check("correction dropdown has all 24 fields", corrSel && corrSel.options.length === 24, `n=${corrSel && corrSel.options.length}`);
  const modelBefore = await (await fetch(base + "/api/model")).json();
  const target = detectedLabel.trim() === "Healthcare" ? "FINANCE" : "HEALTHCARE";
  corrSel.value = target;
  const reBtn = [...$$("#results button")].find(b => b.textContent.includes("Re-analyze as this field"));
  reBtn.click();
  const corrected = await waitFor(() => text($("#results")).includes("You chose this field"), 30000);
  check("re-analysis shows 'You chose this field'", !!corrected);
  check("re-analysis reflects the chosen field", text($("#results")).includes("How you fit " + (target === "FINANCE" ? "Finance" : "Healthcare")),
    text($("#results")).slice(0, 200));
  const modelAfter = await (await fetch(base + "/api/model")).json();
  check("correction was logged on the server",
    modelAfter.corrections.total === modelBefore.corrections.total + 1,
    `${modelBefore.corrections.total} -> ${modelAfter.corrections.total}`);

  console.log("\n[4] job posting option changes the analysis");
  $("#jdToggle").checked = true;
  $("#jdToggle").dispatchEvent(new w.Event("change"));
  $("#jdText").value = JD;
  $("#jdText").dispatchEvent(new w.Event("input"));
  check("options summary shows job-posting match on",
    $$("#optsSummary .opt.on").some(o => o.textContent.includes("job posting")));
  $("#goBtn").click();
  const jdRes = await waitFor(() => text($("#results")).includes("How well you fit this job posting"), 30000);
  check("job-match card renders when a posting is added", !!jdRes);
  check("job-match keeps field analysis too", text($("#results")).includes("How you fit"));

  console.log("\n[5] validation messages");
  $("#jdToggle").checked = false; $("#jdToggle").dispatchEvent(new w.Event("change"));
  $("#resumeText").value = "too short";
  $("#goBtn").click();
  const shortErr = await waitFor(() => $("#err").classList.contains("on"));
  check("short resume shows an error, no request", !!shortErr && text($("#err")).includes("too short"), text($("#err")));

  console.log("\n[6] job categories explorer");
  w.location.hash = "#fields";
  const grid = await waitFor(() => $$("#catGrid .catcard").length === 24, 15000);
  check("categories page shows all 24 fields", !!grid, `cards=${$$("#catGrid .catcard").length}`);
  const search = $("#fieldSearch");
  search.value = "chef"; search.dispatchEvent(new w.Event("input"));
  check("search filters the field list", $$("#catGrid .catcard").length === 1, `cards=${$$("#catGrid .catcard").length}`);
  search.value = "zzzz"; search.dispatchEvent(new w.Event("input"));
  check("search with no match shows a message", text($("#catGrid")).includes("No job field matches"));
  search.value = ""; search.dispatchEvent(new w.Event("input"));
  const finCard = $$("#catGrid .catcard").find(c => c.querySelector("b").textContent === "Finance");
  check("Finance card exists", !!finCard);
  finCard.click();
  const detail = await waitFor(() => text($("#fieldDetail")).includes("Skills most Finance resumes list"), 15000);
  check("clicking a field shows its profile", !!detail);
  check("profile lists expected skills as bars", $$("#fieldDetail .bar2").length >= 3, `bars=${$$("#fieldDetail .bar2").length}`);
  const checkBtn = [...$$("#fieldDetail button")].find(b => b.textContent.includes("Check my resume for Finance"));
  check("'Check my resume for Finance' button exists", !!checkBtn);
  checkBtn.click();
  const onAnalyze = await waitFor(() => !$("#view-analyze").classList.contains("hidden"), 5000);
  const pre = await waitFor(() => $("#fieldSelect").value === "FINANCE", 5000);
  check("jumping from a field preselects it on the check page", !!onAnalyze && !!pre, `select=${$("#fieldSelect").value}`);
  check("options summary reflects the chosen field",
    $$("#optsSummary .opt").some(o => o.textContent.includes("Finance")));

  console.log("\n[7] model page");
  w.location.hash = "#model";
  const model = await waitFor(() => text($("#modelBody")).includes("How good is it?"), 15000);
  check("model stats render", !!model);
  check("field-fit explanation renders", text($("#modelBody")).includes("How the field fit score is checked"));
  check("corrections card renders", text($("#modelBody")).includes("Field corrections from users"));
  check("retrain button renders", [...$$("#modelBody button")].some(b => b.textContent.includes("Retrain")));

  console.log("\n[8] compare candidates page");
  w.location.hash = "#compare";
  await sleep(300);
  $("#scBtn").click();
  const scErr = await waitFor(() => $("#scErr").classList.contains("on"));
  check("compare validates an empty job description", !!scErr && text($("#scErr")).includes("Add the job description"));

  console.log("\n[9] navigation and errors");
  check("nav has four tabs", $$("nav a").length === 4, `n=${$$("nav a").length}`);
  w.location.hash = "#analyze";
  await sleep(300);
  check("analyze page is visible again", !$("#view-analyze").classList.contains("hidden"));
  check("no uncaught JavaScript errors", errors.length === 0, errors.slice(0, 3).join(" | "));

  console.log(`\nRESULT: ${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error("TEST CRASH", e); process.exit(2); });
