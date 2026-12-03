"use strict";
/* "Improve my resume" page.
   1. Read a file / photo with /api/extract (or paste text) and show the text for checking.
   2. /api/improve rewrites it into a clean ATS-friendly draft (rule-based, no invented facts).
   3. The person edits the draft, re-scores it, and downloads a Word file.
   Uses helpers from app.js (h, $, toast, tone, card, list, showErr, ocrBlocked). */
(function () {
  let draft = null, ready = false;

  const FIELDS = [
    ["name", "Full name"], ["email", "Email"], ["phone", "Phone"], ["city", "City"],
    ["linkedin", "LinkedIn"], ["github", "GitHub or portfolio"],
  ];
  const BLOCKS = [
    ["summary", "Summary", 4, true], ["skills", "Skills (separate with commas)", 3, true],
    ["experience", "Experience", 10, true], ["education", "Education", 4, false], ["extras", "Certifications, projects and other sections", 5, false],
  ];

  function open() {
    if (!ready) {
      ready = true;
      const input = $("#impFile");
      const drop = $(".drop", $("#view-improve"));
      input.addEventListener("change", () => readFile(input));
      drop.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
      ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
      ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
      drop.addEventListener("drop", e => { if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; readFile(input); } });
      $("#impGo").addEventListener("click", run);
    }
    // arriving from "Improve this resume" on the results page
    if (window.lastResumeText && !$("#impText").value.trim()) {
      $("#impText").value = window.lastResumeText;
      $("#impReadMsg").textContent = "Using the resume you just analyzed. Check the text, then press Improve.";
    }
  }

  async function readFile(input) {
    const f = input.files[0]; if (!f) return;
    const msg = $("#impReadMsg"), err = $("#impErr"); err.classList.remove("on");
    if (ocrBlocked(f)) { showErr(err, window.OCR.help || "Photo reading is not set up yet."); input.value = ""; return; }
    msg.textContent = /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name) ? "Reading the text in your photo… this can take 10–20 seconds." : "Reading your file…";
    const fd = new FormData(); fd.append("resume_file", f);
    try {
      const r = await fetch("/api/extract", { method: "POST", body: fd });
      const d = await r.json(); if (!r.ok) throw new Error(d.error || "Couldn't read that file.");
      $("#impText").value = d.text;
      msg.textContent = `✓ Read ${d.words} words from ${f.name}. Fix anything that looks wrong below, then press Improve.`;
    } catch (ex) { msg.textContent = ""; showErr(err, ex.message === "Failed to fetch" ? "Couldn't reach the app. Is it still running?" : ex.message); input.value = ""; }
  }

  async function run() {
    const err = $("#impErr"); err.classList.remove("on");
    const text = $("#impText").value.trim();
    if (text.split(/\s+/).filter(Boolean).length < 30) return showErr(err, "Add your resume first: upload a file or paste at least a few lines of text.");
    const btn = $("#impGo"), label = btn.textContent;
    btn.disabled = true; btn.replaceChildren(h("span", { class: "spin" }), "Improving…");
    try {
      const r = await fetch("/api/improve", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
      let d; try { d = await r.json(); } catch { d = { error: "The server sent back something unreadable." }; }
      if (!r.ok) throw new Error(d.error || "Something went wrong.");
      draft = d.draft; show(d);
      $("#impResults").scrollIntoView({ behavior: "smooth" });
    } catch (ex) { showErr(err, ex.message === "Failed to fetch" ? "Couldn't reach the app. Is it still running?" : ex.message); }
    finally { btn.disabled = false; btn.textContent = label; }
  }

  function scoreBlock(before, after) {
    const delta = Math.round((after.total - before.total) * 10) / 10;
    const afterEl = h("div", { class: "n", style: "color:" + tone(after.total / 100) }, String(Math.round(after.total)));
    const deltaEl = h("span", { class: "delta" + (delta > 0 ? "" : " flat") }, delta > 0 ? `+${delta} points` : "Already well structured");
    const box = h("div", {},
      h("div", { class: "cmpscore" },
        h("div", {}, h("div", { class: "n", style: "color:" + tone(before.total / 100) }, String(Math.round(before.total))), h("small", {}, "Before")),
        h("div", { class: "arrow" }, "→"),
        h("div", {}, afterEl, h("small", {}, "After"))),
      h("div", { style: "text-align:center" }, deltaEl));
    box.update = a => {
      afterEl.textContent = String(Math.round(a.total)); afterEl.style.color = tone(a.total / 100);
      const dl = Math.round((a.total - before.total) * 10) / 10;
      deltaEl.className = "delta" + (dl > 0 ? "" : " flat"); deltaEl.textContent = dl > 0 ? `+${dl} points` : dl < 0 ? `${dl} points` : "Same as before";
    };
    return box;
  }

  function show(d) {
    const out = [];
    const sb = scoreBlock(d.before, d.after);
    out.push(card(h("h3", { class: "h3" }, "Your resume score"), h("p", { class: "sub" }, "Same scoring rules before and after the rewrite."), sb));

    out.push(card(h("h3", { class: "h3" }, "What we changed"), list("good", d.changes),
      h("p", { class: "note", style: "margin:12px 0 0" }, "Please read the rewritten lines to be sure they're still accurate. We never add numbers, employers, dates or skills you didn't mention.")));

    if (d.needs_input && d.needs_input.length) {
      const ul = list("bad needs", d.needs_input.filter(t => t.trim()));
      out.push(card(h("h3", { class: "h3" }, "Only you can add these"), h("p", { class: "sub" }, "These would raise your score further, but we can't make them up."), ul));
    }

    // editable draft
    const fields = h("div", { class: "draftgrid" });
    FIELDS.forEach(([k, label]) => fields.append(input(k, label)));
    BLOCKS.forEach(([k, label, rows, wide]) => fields.append(block(k, label, rows, true)));
    const msg = h("p", { class: "note", style: "margin:12px 0 0" });
    const rescore = h("button", { class: "btn alt sm", type: "button" }, "Re-score my edits");
    rescore.addEventListener("click", async () => {
      rescore.disabled = true; msg.textContent = "Re-scoring…";
      try {
        const r = await fetch("/api/improve/rescore", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ draft: clean() }) });
        const j = await r.json(); if (!r.ok) throw new Error(j.error);
        sb.update(j.after); msg.textContent = "Score updated: " + Math.round(j.after.total) + " / 100"; toast("Score updated");
      } catch (ex) { msg.textContent = ex.message || "Couldn't re-score."; } finally { rescore.disabled = false; }
    });
    const dl = h("button", { class: "btn teal sm", type: "button" }, "Download Word (.docx)");
    dl.addEventListener("click", async () => {
      dl.disabled = true;
      try {
        const r = await fetch("/api/improve/docx", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ draft: clean() }) });
        if (!r.ok) throw new Error((await r.json()).error || "Couldn't build the file.");
        const blob = await r.blob(), a = h("a", { href: URL.createObjectURL(blob), download: ((draft.name || "resume").replace(/[^\w-]+/g, "_") || "resume") + "_improved.docx" });
        document.body.append(a); a.click(); a.remove(); toast("Word file downloaded");
      } catch (ex) { msg.textContent = ex.message; } finally { dl.disabled = false; }
    });
    const cp = h("button", { class: "btn alt sm", type: "button" }, "Copy as text");
    cp.addEventListener("click", async () => {
      try {
        const r = await fetch("/api/improve/rescore", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ draft: clean() }) });
        const j = await r.json(); await navigator.clipboard.writeText(j.resume_text); toast("Copied");
      } catch { toast("Couldn't copy. Select the text manually."); }
    });
    out.push(card(h("h3", { class: "h3" }, "Your improved resume"), h("p", { class: "sub" }, "Edit anything, then re-score or download."),
      fields, h("div", { class: "row", style: "display:flex;gap:12px;flex-wrap:wrap;margin-top:18px" }, rescore, dl, cp), msg));
    $("#impResults").replaceChildren(...out);
  }

  function input(key, label) {
    const el = h("input", { type: "text", id: "imp_" + key }); el.value = draft[key] || "";
    el.addEventListener("input", () => { draft[key] = el.value; });
    return h("div", { class: "fld" }, h("label", { for: "imp_" + key }, label), el);
  }
  function block(key, label, rows) {
    const el = h("textarea", { id: "imp_" + key, rows: String(rows) });
    el.value = Array.isArray(draft[key]) ? draft[key].join(", ") : (draft[key] || "");
    el.addEventListener("input", () => { draft[key] = el.value; });
    return h("div", { class: "fld wide" + (key === "experience" ? " tall" : "") }, h("label", { for: "imp_" + key }, label), el);
  }
  const clean = () => Object.assign({}, draft, { skills: (typeof draft.skills === "string" ? draft.skills : (draft.skills || []).join(",")) });

  window.improveOpen = open;
  if (location.hash === "#improve") open();       // app.js routes before this file loads
})();
