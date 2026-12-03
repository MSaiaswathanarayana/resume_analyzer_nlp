"use strict";
/* Step-by-step profile builder.
   Steps: goal -> about you -> education -> experience -> skills & extras -> review.
   Answers are kept in memory and, as a convenience, in this browser's localStorage
   (never sent anywhere until you press "Analyze"). Uses helpers from app.js. */
(function () {
  const KEY = "resumelens_draft_v1";
  const STEPS = ["Your goal", "About you", "Education", "Experience", "Skills & extras", "Review"];
  const DEGREES = ["10th", "12th", "Diploma", "B.Tech", "B.E.", "B.Sc", "B.Com", "BBA", "BCA", "B.A.", "LLB", "M.Tech", "M.Sc", "M.Com", "MBA", "MCA", "M.A.", "PhD"];

  const blank = () => ({
    step: 0, max: 0,
    target: { profession: "", level: "", title: "", jd: "" },
    person: { name: "", email: "", phone: "", city: "", linkedin: "", github: "", summary: "" },
    education: [{ degree: "", field: "", institution: "", year: "", grade: "" }],
    fresher: false, experience: [],
    skills: [], certifications: "", projects: "",
  });
  function load() { try { const v = JSON.parse(localStorage.getItem(KEY)); if (v && v.target) return Object.assign(blank(), v); } catch { } return blank(); }
  let S = load(), META = null, built = false, stepErr = "";
  function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch { } }
  const words = t => (t || "").trim().split(/\s+/).filter(Boolean).length;
  const emptyEdu = () => ({ degree: "", field: "", institution: "", year: "", grade: "" });
  const emptyExp = () => ({ title: "", company: "", start: "", end: "", current: false, bullets: "" });

  /* ------------------------------------------------------------ form helpers */
  function field(label, obj, key, o = {}) {
    const id = "f" + Math.random().toString(36).slice(2, 8);
    let el;
    if (o.type === "textarea") el = h("textarea", { id, rows: o.rows || 4, placeholder: o.ph || "" });
    else if (o.type === "select") {
      el = h("select", { id }, h("option", { value: "" }, o.ph || "Choose…"), (o.options || []).map(x => h("option", { value: x.value }, x.label)));
    } else {
      const a = { id, type: o.type || "text", placeholder: o.ph || "", autocomplete: o.ac || "off" };
      if (o.list) a.list = o.list; if (o.min) a.min = o.min; if (o.max) a.max = o.max; if (o.inputmode) a.inputmode = o.inputmode;
      el = h("input", a);
    }
    el.value = obj[key] || "";
    el.addEventListener("input", () => { obj[key] = el.value; save(); if (stepErr) { stepErr = ""; const eb = $("#wizard .err"); if (eb) eb.classList.remove("on"); } if (o.onInput) o.onInput(el.value); });
    const hint = o.hint ? h("small", { class: "fh", id: id + "h" }, o.hint) : null;
    const box = h("div", { class: "fld " + (o.wide ? "wide" : "") }, h("label", { for: id }, label, o.req ? h("b", { class: "req" }, " *") : null), el, hint);
    box._el = el; box._hint = hint;
    return box;
  }
  const entryCard = (title, onRemove, ...kids) => h("div", { class: "entry" },
    h("div", { class: "head" }, h("b", {}, title), onRemove ? h("button", { class: "rm", type: "button", "aria-label": "Remove", onclick: onRemove }, "×") : null),
    h("div", { class: "fgrid" }, ...kids));

  /* ------------------------------------------------------------ steps */
  function stepGoal() {
    const root = h("div", {}, h("h2", {}, "What are you aiming for?"),
      h("p", { class: "sub" }, "We'll judge your profile against this profession and level."));
    const opts = META ? META.professions.map(p => ({ value: p.code, label: p.name })) : [];
    const lv = META ? META.levels.map(l => ({ value: l.code, label: l.label })) : [];
    const g = h("div", { class: "fgrid" },
      field("Profession / field", S.target, "profession", { type: "select", options: opts, req: true, ph: META ? "Choose your field…" : "Loading…" }),
      field("Level you're applying for", S.target, "level", { type: "select", options: lv, req: true, ph: "Choose a level…" }),
      field("Job title (optional)", S.target, "title", { ph: "e.g. Data Analyst, Staff Nurse, Site Engineer", wide: true }),
      field("Job posting (optional)", S.target, "jd", { type: "textarea", rows: 5, wide: true, ph: "Paste the job description to also check how well you fit that exact job…", hint: "Skip this if you don't have one." }));
    root.append(g); return root;
  }

  function stepAbout() {
    const sum = field("Short summary", S.person, "summary", {
      type: "textarea", rows: 4, wide: true, hint: "Aim for 30–60 words: your role, years of experience and one or two strengths.",
      ph: "e.g. Data analyst with 4 years of experience turning messy data into decisions. Strong in SQL, Python and dashboards.",
      onInput: v => { const n = words(v), hnt = sum._hint; hnt.textContent = `${n} words · ` + (n === 0 ? "optional, but recruiters read this first" : n < 25 ? "a bit short, add your strengths" : n <= 70 ? "great length" : "a little long, try trimming"); hnt.className = "fh" + (n >= 25 && n <= 70 ? " good" : ""); },
    });
    return h("div", {}, h("h2", {}, "A little about you"), h("p", { class: "sub" }, "This goes at the top of your resume."),
      h("div", { class: "fgrid" },
        field("Full name", S.person, "name", { req: true, ph: "e.g. Priya Sharma", ac: "name" }),
        field("Email", S.person, "email", { req: true, type: "email", ph: "you@example.com", ac: "email" }),
        field("Phone", S.person, "phone", { type: "tel", ph: "+91 98765 43210", ac: "tel" }),
        field("City", S.person, "city", { ph: "Rajkot, Gujarat", ac: "address-level2" }),
        field("LinkedIn", S.person, "linkedin", { ph: "linkedin.com/in/your-name" }),
        field("GitHub or portfolio", S.person, "github", { ph: "github.com/your-name" }), sum));
  }

  function stepEdu() {
    const dl = h("datalist", { id: "degrees" }, DEGREES.map(d => h("option", { value: d })));
    const wrap = h("div", {});
    const draw = () => {
      wrap.replaceChildren(...S.education.map((e, i) => entryCard("Education " + (i + 1), S.education.length > 1 ? () => { S.education.splice(i, 1); save(); draw(); } : null,
        field("Degree / qualification", e, "degree", { req: true, list: "degrees", ph: "e.g. B.Tech" }),
        field("Field of study", e, "field", { ph: "e.g. Computer Science" }),
        field("School / college", e, "institution", { req: true, ph: "e.g. Gujarat Technological University", wide: true }),
        field("Year of passing", e, "year", { type: "number", min: "1980", max: "2035", ph: "2022", inputmode: "numeric" }),
        field("CGPA / percentage", e, "grade", { ph: "e.g. 8.4 or 76%" }))),
        h("button", { class: "addbtn", type: "button", onclick: () => { if (S.education.length < 8) { S.education.push(emptyEdu()); save(); draw(); } } }, "+ Add another qualification"));
    };
    draw();
    return h("div", {}, h("h2", {}, "Your education"), h("p", { class: "sub" }, "Start with your highest qualification. Add more if you like."), dl, wrap);
  }

  function stepExp() {
    const wrap = h("div", {});
    const draw = () => {
      wrap.replaceChildren();
      const fr = h("label", { class: "chk" }, h("input", { type: "checkbox" }), "I'm a fresher, with no work experience yet");
      const cb = $("input", fr); cb.checked = S.fresher;
      cb.addEventListener("change", () => { S.fresher = cb.checked; save(); draw(); });
      wrap.append(fr);
      if (S.fresher) { wrap.append(h("div", { class: "empty", style: "margin-top:14px" }, "No problem. Use the next step to show projects, internships and certifications instead.")); return; }
      if (!S.experience.length) S.experience.push(emptyExp());
      S.experience.forEach((e, i) => {
        const end = field("End date", e, "end", { type: "month" });
        const setEnd = () => { end._el.disabled = !!e.current; };
        const cur = h("label", { class: "chk", style: "margin-top:0" }, h("input", { type: "checkbox" }), "I currently work here");
        const ci = $("input", cur); ci.checked = !!e.current; ci.addEventListener("change", () => { e.current = ci.checked; if (e.current) { e.end = ""; end._el.value = ""; } setEnd(); save(); });
        setEnd();
        wrap.append(entryCard("Job " + (i + 1), S.experience.length > 1 ? () => { S.experience.splice(i, 1); save(); draw(); } : null,
          field("Job title", e, "title", { req: true, ph: "e.g. Data Analyst" }),
          field("Company", e, "company", { req: true, ph: "e.g. Infosys" }),
          field("Start date", e, "start", { type: "month", req: true }), h("div", {}, end, cur),
          field("What did you achieve? (one point per line)", e, "bullets", {
            type: "textarea", rows: 4, wide: true,
            ph: "Built Tableau dashboards that cut weekly reporting time by 40%\nAutomated 5 ETL pipelines in SQL and Python",
            hint: "Start each line with a verb and add a number where you can: “Reduced…by 30%”, “Led a team of 5”, “Handled 200+ customers a day”.",
          })));
      });
      wrap.append(h("button", { class: "addbtn", type: "button", onclick: () => { if (S.experience.length < 12) { S.experience.push(emptyExp()); save(); draw(); } } }, "+ Add another job"));
    };
    draw();
    return h("div", {}, h("h2", {}, "Your work experience"), h("p", { class: "sub" }, "Most recent job first. Dates help us work out your total experience."), wrap);
  }

  function stepSkills() {
    const wrap = h("div", {});
    const inp = h("input", { type: "text", placeholder: S.skills.length ? "Add another…" : "Type a skill and press Enter", "aria-label": "Add a skill", maxlength: "40" });
    const box = h("div", { class: "tagbox" });
    const sug = h("div", { class: "sug" }), sugWrap = h("div", { class: "hidden" }, h("small", { class: "fh", style: "margin-top:12px" }, "Popular in resumes for this field. Tap the ones that are true for you:"), sug);
    const has = s => S.skills.some(x => x.toLowerCase() === s.toLowerCase());
    const add = raw => { raw.split(",").map(x => x.trim()).filter(Boolean).forEach(s => { if (!has(s) && S.skills.length < 40) S.skills.push(s); }); inp.value = ""; save(); draw(); inp.focus(); };
    let suggestions = [];
    function draw() {
      box.replaceChildren(...S.skills.map((s, i) => h("span", { class: "tag" }, s, h("button", { type: "button", "aria-label": "Remove " + s, onclick: () => { S.skills.splice(i, 1); save(); draw(); } }, "×"))), inp);
      sug.replaceChildren(...suggestions.map(s => h("button", { type: "button", disabled: has(s) ? "" : null, onclick: () => add(s) }, (has(s) ? "✓ " : "+ ") + s)));
      sugWrap.classList.toggle("hidden", !suggestions.length);
    }
    inp.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === ",") { e.preventDefault(); if (inp.value.trim()) add(inp.value); }
      else if (e.key === "Backspace" && !inp.value && S.skills.length) { S.skills.pop(); save(); draw(); }
    });
    inp.addEventListener("blur", () => { if (inp.value.trim()) add(inp.value); });
    box.addEventListener("click", () => inp.focus());
    draw();
    if (S.target.profession) fetch("/api/suggest-skills/" + encodeURIComponent(S.target.profession)).then(r => r.json()).then(d => { suggestions = d.skills || []; draw(); }).catch(() => { });
    wrap.append(h("div", { class: "fld" }, h("label", {}, "Your skills ", h("b", { class: "req" }, "*")), box,
      h("small", { class: "fh" }, "Add at least 5. Press Enter or comma after each one. Tools, software, languages and strengths all count.")), sugWrap,
      h("div", { class: "fgrid" },
        field("Certifications (one per line)", S, "certifications", { type: "textarea", rows: 3, ph: "Google Data Analytics Certificate\nAWS Cloud Practitioner" }),
        field("Projects (one per line)", S, "projects", { type: "textarea", rows: 3, ph: "Sales dashboard: built in Power BI, used by 3 teams" })));
    return h("div", {}, h("h2", {}, "Skills and extras"), h("p", { class: "sub" }, "The skills section is the first thing recruiter software scans."), wrap);
  }

  function stepReview() {
    const T = S.target, P = S.person;
    const prof = META && META.professions.find(p => p.code === T.profession), lvl = META && META.levels.find(l => l.code === T.level);
    const rc = (title, step, ...lines) => h("div", { class: "revc" }, h("div", { class: "rh" }, h("b", {}, title), h("button", { class: "linkbtn", type: "button", onclick: () => go(step) }, "Edit")), ...lines);
    const ln = t => h("p", {}, t), none = t => h("p", { class: "none" }, t);
    const edu = S.education.filter(e => e.degree || e.institution), exp = S.experience.filter(e => e.title && e.company);
    const checks = [
      [words(P.summary) >= 25, "A summary of 25+ words", "Add a short summary in “About you”"],
      [S.fresher || exp.length > 0, "Work experience added", "Add at least one job, or tick “fresher”"],
      [S.fresher || exp.some(e => words(e.bullets) >= 8), "Achievements described", "Describe what you achieved in your jobs"],
      [S.fresher || exp.some(e => /\d/.test(e.bullets)), "Numbers in your achievements", "Add numbers (%, ₹, team size) to at least one point"],
      [S.skills.length >= 6, "6 or more skills listed", "List a few more skills"],
      [!!(S.certifications.trim() || S.projects.trim()), "Certifications or projects", "Add a certification or project (great for freshers)"],
    ];
    return h("div", {}, h("h2", {}, "Check everything looks right"), h("p", { class: "sub" }, "Edit anything, then hit Analyze."),
      h("div", { class: "rev" },
        rc("Your goal", 0, ln((prof ? prof.name : "—") + " · " + (lvl ? lvl.label : "—")), T.title ? ln("Title: " + T.title) : null, ln(T.jd.trim() ? "Job posting added" : "No job posting (optional)")),
        rc("About you", 1, ln(P.name + " · " + P.email), ln([P.phone, P.city, P.linkedin, P.github].filter(Boolean).join(" · ") || "No other contact details"), P.summary ? ln(words(P.summary) + "-word summary") : none("No summary")),
        rc("Education", 2, ...(edu.length ? edu.map(e => ln([e.degree + (e.field ? " in " + e.field : ""), e.institution, e.year].filter(Boolean).join(", "))) : [none("None added")])),
        rc("Experience", 3, ...(S.fresher ? [ln("Fresher, no work experience yet")] : exp.length ? exp.map(e => ln(`${e.title}, ${e.company} (${e.start || "?"} to ${e.current ? "now" : (e.end || "?")})`)) : [none("None added")])),
        rc("Skills and extras", 4, S.skills.length ? h("div", { class: "chips" }, S.skills.map(s => h("span", { class: "chip b0" }, s))) : none("No skills yet"),
          S.certifications.trim() ? ln(S.certifications.trim().split("\n").length + " certification(s)") : null, S.projects.trim() ? ln(S.projects.trim().split("\n").length + " project(s)") : null)),
      h("div", { class: "ready" }, h("b", { style: "font-size:.85rem;color:var(--mute);text-transform:uppercase;letter-spacing:.07em" }, "Before you analyze"),
        checks.map(([ok, good, bad]) => h("div", { class: ok ? "ok" : "" }, h("i", {}, ok ? "✓" : "!"), ok ? good : bad))));
  }

  /* ------------------------------------------------------------ validation */
  const RENDER = [stepGoal, stepAbout, stepEdu, stepExp, stepSkills, stepReview];
  function validate(i) {
    const T = S.target, P = S.person;
    if (i === 0) { if (!T.profession) return "Please choose the profession you're aiming for."; if (!T.level) return "Please choose the level you're applying for."; if (T.jd.trim() && words(T.jd) < 10) return "The job posting looks too short. Paste the full text or clear the box."; }
    if (i === 1) {
      if (!P.name.trim()) return "Please enter your full name.";
      if (!/^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$/.test(P.email.trim())) return "That email address doesn't look right. It should look like name@example.com.";
      if (P.phone.trim() && P.phone.replace(/\D/g, "").length < 10) return "The phone number seems too short. Include at least 10 digits, or leave it blank.";
    }
    if (i === 2) { const ok = S.education.some(e => e.degree.trim() && e.institution.trim()); if (!ok) return "Add at least one qualification with the degree and the school or college."; const y = S.education.find(e => e.year && (+e.year < 1980 || +e.year > 2035)); if (y) return "Please check the year of passing (" + y.year + ")."; }
    if (i === 3 && !S.fresher) {
      const done = S.experience.filter(e => e.title.trim() && e.company.trim() && e.start);
      if (!done.length) return "Add at least one job with a title, company and start date, or tick “I'm a fresher”.";
      const bad = S.experience.find(e => e.start && e.end && !e.current && e.end < e.start);
      if (bad) return `The end date of “${bad.title || "a job"}” is before its start date.`;
      const half = S.experience.find(e => (e.title.trim() || e.company.trim()) && !(e.title.trim() && e.company.trim() && e.start));
      if (half) return "One of your jobs is missing its title, company or start date. Complete it or remove it.";
    }
    if (i === 4 && S.skills.length < 3) return "Add at least 3 skills, ideally 5 or more.";
    return "";
  }

  /* ------------------------------------------------------------ rendering */
  function draw() {
    const root = $("#wizard"); if (!root) return;
    const stepper = h("ol", { class: "steps" }, STEPS.map((t, i) => {
      const cls = i === S.step ? "on" : i < S.step || i < S.max ? "done" : "lock";
      const btn = h("button", { type: "button", "aria-current": i === S.step ? "step" : null }, h("span", { class: "c" }, i < S.step ? "✓" : String(i + 1)), t);
      btn.addEventListener("click", () => { if (i <= S.max) go(i); });
      return h("li", { class: cls }, btn);
    }));
    const err = h("div", { class: "err" + (stepErr ? " on" : ""), role: "alert" }, stepErr);
    const last = S.step === STEPS.length - 1;
    const next = h("button", { class: "btn" + (last ? " teal" : ""), type: "button" }, last ? "Analyze my profile →" : "Continue →");
    next.addEventListener("click", () => last ? submit(next) : advance());
    const back = S.step > 0 ? h("button", { class: "btn alt sm", type: "button", onclick: () => go(S.step - 1) }, "← Back") : h("span", {});
    const reset = h("button", { class: "linkbtn", type: "button", onclick: () => { if (confirm("Clear everything you've entered?")) { S = blank(); save(); stepErr = ""; draw(); } } }, "Start over");
    root.replaceChildren(h("div", { class: "card" }, stepper,
      h("div", { class: "wbody" }, RENDER[S.step]()), err,
      h("div", { class: "wnav" }, back, h("span", { class: "draft" }, "Saved on this device only"), next)),
      h("div", { style: "text-align:right" }, reset));
  }
  function go(i) { S.step = i; S.max = Math.max(S.max, i); stepErr = ""; save(); draw(); $("#view-build").scrollIntoView({ behavior: "smooth" }); }
  function advance() { const m = validate(S.step); if (m) { stepErr = m; draw(); $(".err", $("#wizard")).scrollIntoView({ block: "center", behavior: "smooth" }); return; } go(S.step + 1); }

  /* ------------------------------------------------------------ submit + results */
  async function submit(btn) {
    for (let i = 0; i < 5; i++) { const m = validate(i); if (m) { S.step = i; stepErr = m; draw(); return; } }
    const payload = {
      target: S.target, person: S.person, education: S.education,
      experience: S.fresher ? [] : S.experience, skills: S.skills, certifications: S.certifications, projects: S.projects,
    };
    btn.disabled = true; btn.replaceChildren(h("span", { class: "spin" }), "Analyzing…");
    try {
      const r = await fetch("/api/build", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
      let d; try { d = await r.json(); } catch { d = { error: "The server sent back something unreadable." }; }
      if (!r.ok) throw new Error(d.error || "Something went wrong.");
      showResults(d);
    } catch (ex) {
      stepErr = ex.message === "Failed to fetch" ? "Couldn't reach the app. Is the terminal window running `python app/app.py` still open?" : ex.message;
      draw();
    }
  }
  function showResults(d) {
    $("#wizard").classList.add("hidden");
    const s = d.suitability;
    renderAnalysis(d, { mount: "#bResults", extras: s ? [suitCard(d)] : null, target: s ? [s.title, s.profession, s.level_label].filter(Boolean).join(" · ") : "", onEdit: edit });
    $("#bResults").prepend(h("button", { class: "btn alt sm", type: "button", style: "justify-self:start", onclick: edit }, "← Edit my details"));
    $("#bResults").scrollIntoView({ behavior: "smooth" });
  }
  function edit() { $("#bResults").replaceChildren(); $("#wizard").classList.remove("hidden"); S.step = STEPS.length - 1; draw(); $("#view-build").scrollIntoView({ behavior: "smooth" }); }

  function suitCard(d) {
    const s = d.suitability, col = tone(s.suitability);
    const bar = (label, hint, v) => { const i = h("i"); i.style.background = tone(v); requestAnimationFrame(() => requestAnimationFrame(() => i.style.width = Math.max(3, v * 100) + "%")); return h("div", { class: "bar2" }, h("div", { class: "l" }, h("span", {}, label, h("small", {}, hint)), h("span", {}, pct(v))), h("div", { class: "t" }, i)); };
    const expTxt = s.years_gap > 0 ? `You have about ${s.years} years of experience. This level usually needs ${s.years_needed}+, so you're roughly ${s.years_gap} years short.` : `Your ${s.years} years of experience meets what this level usually needs (${s.years_needed}+ years).`;
    const maxShare = Math.max(...s.ranking.map(r => r.share));
    const sum = `${s.verdict}. Among the ${s.n_professions} professions the model knows, your profile ranks #${s.rank} for ${s.profession}. ${expTxt}`;
    return card(h("h3", { class: "h3" }, "How suitable are you for " + s.profession + "?"),
      h("div", { class: "suit", style: "margin-top:14px" },
        ring(Math.round(s.suitability * 100), 100),
        h("div", {}, h("span", { class: "grade", style: `background:${col};color:#fff` }, s.verdict), h("p", { style: "margin:6px 0 14px;font-weight:600" }, sum),
          h("div", { class: "tiles", style: "margin-top:0" }, tile("t2", "Estimated level", s.est_level), tile("t1", "Aiming for", s.level), tile("t3", "Field rank", "#" + s.rank + " of " + s.n_professions)))),
      h("div", { class: "bars", style: "margin-top:22px" },
        bar("Looks like this profession", "How strongly the wording matches resumes in this field", s.model_fit),
        bar("Uses the field's vocabulary", `Compared with typical ${s.profession} resumes of this length`, s.vocab_fit),
        bar("Experience for this level", s.years_gap > 0 ? `${s.years} yrs vs ${s.years_needed}+ needed` : "Meets the typical requirement", s.exp_fit)),
      h("div", { class: "bk", style: "margin-top:22px" }, "Which fields does your profile resemble most?"),
      s.ranking.map(r => h("div", { class: "rankrow" + (r.is_target ? " me" : "") }, h("span", {}, r.name + (r.is_target ? " ★" : "")), h("div", { class: "t" }, h("i", { style: `width:${Math.round(r.share / maxShare * 100)}%` })), h("span", {}, pct(r.share)))),
      s.vocab_missing.length ? h("div", {}, h("div", { class: "bk", style: "margin-top:20px" }, "Words common in " + s.profession + " resumes that yours doesn't use yet"),
        h("div", { class: "chips" }, s.vocab_missing.map(w => h("span", { class: "chip miss" }, w))), h("p", { class: "note", style: "margin:8px 0 0" }, "Only add the ones that honestly describe your work.")) : null,
      s.vocab_present.length ? h("div", {}, h("div", { class: "bk" }, "Already in your profile"), h("div", { class: "chips" }, s.vocab_present.map(w => h("span", { class: "chip ok" }, w)))) : null,
      h("p", { class: "note", style: "margin:18px 0 0" }, "This is an estimate based on patterns in 2,400+ real resumes. It's guidance for improving your profile, not a hiring verdict."));
  }

  /* ------------------------------------------------------------ entry point */
  window.wizardOpen = async function () {
    if (built) return; built = true;
    draw();
    try { META = await (await fetch("/api/professions")).json(); } catch { META = null; stepErr = "Couldn't load the profession list. Is the app still running?"; }
    draw();
  };
  // app.js runs its router before this file loads, so start here if we were opened directly on #build
  if (location.hash === "#build") window.wizardOpen();
})();
