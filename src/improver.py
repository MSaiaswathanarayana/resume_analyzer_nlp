"""
improver.py
-----------
Rewrites a resume into a clean, standard, ATS-friendly layout WITHOUT inventing facts.

What it does (all rule-based, every change is listed back to the user):
  * puts the content under standard headings in the best order
  * tidies the contact line, dates, bullets and capitalisation
  * rewrites passive phrasing ("Responsible for managing X" -> "Managed X")
  * removes filler ("hard-working team player", "references available")
  * builds the Skills section from skills the resume really mentions
  * drafts a summary from the person's own title / years / skills if none exists

What it will NOT do: make up numbers, employers, dates, skills or achievements.
Anything only the person can supply is returned in `needs_input` so they can add it.
"""

from __future__ import annotations

import io
import re
from typing import Dict, List

try:
    from .parser import SECTION_HEADERS, parse_resume
    from .preprocessing import extract_contact
    from .scorer import score_resume, RE_QUANT
    from .skills_db import ALIAS_TO_CANON, CANON_TO_BUCKET, extract_skills
except ImportError:
    from parser import SECTION_HEADERS, parse_resume
    from preprocessing import extract_contact
    from scorer import score_resume, RE_QUANT
    from skills_db import ALIAS_TO_CANON, CANON_TO_BUCKET, extract_skills

# --------------------------------------------------------------------- constants
HEADER_LOOKUP = {f.lower(): canon for canon, forms in SECTION_HEADERS.items() for f in forms}
TITLES = {"summary": "Summary", "highlights": "Highlights", "skills": "Skills", "experience": "Experience",
          "education": "Education", "accomplishments": "Accomplishments", "certifications": "Certifications",
          "affiliations": "Affiliations", "publications": "Publications", "languages": "Languages",
          "interests": "Interests"}
EXTRA_ORDER = ["highlights", "certifications", "accomplishments", "publications", "languages", "affiliations", "interests"]
BUCKET_NAMES = {"data_ml": "Data & ML", "cloud_devops": "Cloud & DevOps", "programming": "Programming",
                "tools": "Tools", "web": "Web", "databases": "Databases", "soft_skills": "Professional skills"}

_MON = r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_DATE = rf"(?:{_MON}\s+\d{{4}}|\d{{1,2}}/\d{{4}}|\b(?:19|20)\d{{2}}\b)"
_END = rf"(?:Present|Current|Now|Till\s+date|Date|{_DATE})"
RE_RANGE = re.compile(rf"{_DATE}\s*(?:to|-|until|till)\s*{_END}", re.IGNORECASE)
RE_BULLET_LEAD = re.compile(r"^[\s\u2022\u25cf\u25aa\u00b7\*\-–—>]+")
RE_SPLIT_SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z])")
RE_DEGREE = re.compile(r"\b(b\.?\s?tech|b\.?\s?e\.?|b\.?\s?sc|b\.?\s?com|bba|bca|b\.?a\.?|m\.?\s?tech|m\.?\s?sc|mba|mca|m\.?a\.?|ph\.?d|"
                       r"bachelor|master|diploma|associate|high school|12th|10th|certificate)\b", re.IGNORECASE)

GERUNDS = {
    "managing": "Managed", "handling": "Handled", "developing": "Developed", "leading": "Led", "maintaining": "Maintained",
    "preparing": "Prepared", "coordinating": "Coordinated", "ensuring": "Ensured", "supervising": "Supervised",
    "creating": "Created", "analyzing": "Analyzed", "analysing": "Analysed", "performing": "Performed",
    "processing": "Processed", "monitoring": "Monitored", "training": "Trained", "designing": "Designed",
    "implementing": "Implemented", "building": "Built", "testing": "Tested", "supporting": "Supported",
    "planning": "Planned", "organizing": "Organized", "organising": "Organised", "providing": "Provided",
    "conducting": "Conducted", "reviewing": "Reviewed", "resolving": "Resolved", "delivering": "Delivered",
    "establishing": "Established", "improving": "Improved", "reducing": "Reduced", "increasing": "Increased",
    "generating": "Generated", "negotiating": "Negotiated", "auditing": "Audited", "reconciling": "Reconciled",
    "overseeing": "Oversaw", "writing": "Wrote", "serving": "Served", "assisting": "Assisted", "operating": "Operated",
    "recruiting": "Recruited", "teaching": "Taught", "preparing ": "Prepared", "executing": "Executed",
    "administering": "Administered", "installing": "Installed", "troubleshooting": "Troubleshot", "selling": "Sold",
    "cooking": "Cooked", "driving": "Drove", "documenting": "Documented", "tracking": "Tracked",
}
PASSIVE = [  # (regex, fallback verb used when the next word is not a gerund)
    (r"^(?:(?:was|were)\s+)?(?:primarily\s+|mainly\s+)?responsible\s+for\s+(.+)$", "Managed"),
    (r"^duties\s+(?:included|include)\s*:?\s*(.+)$", "Handled"),
    (r"^tasked\s+with\s+(.+)$", "Handled"),
    (r"^in\s+charge\s+of\s+(.+)$", "Managed"),
    (r"^involved\s+in\s+(.+)$", "Participated in"),
    (r"^worked\s+on\s+(.+)$", "Contributed to"),
    (r"^(?:helped|assisted)\s+with\s+(.+)$", "Supported"),
]
FLUFF = [
    r"^i\s+am\s+(?:a|an)\s+.*(?:hard[\s-]?working|team\s+player|fast\s+learner|quick\s+learner|self[\s-]?motivated|dedicated|passionate|enthusiastic)",
    r"^references\s+(?:are\s+)?(?:available|furnished)", r"^(?:hard[\s-]?working|team\s+player|fast\s+learner)\b.{0,40}$",
    r"(?:seeking|looking\s+for)\s+a\s+(?:challenging|dynamic|rewarding)", r"^to\s+obtain\s+a\s+(?:challenging|position)",
    r"^i\s+(?:have|possess)\s+good\s+(?:communication|interpersonal)", r"^(?:curriculum\s+vitae|resume|cv)$",
]


# --------------------------------------------------------------------- small helpers
def _tidy(line: str) -> str:
    line = line.replace("–", "-").replace("—", "-").replace("\u00a0", " ")
    line = RE_BULLET_LEAD.sub("", line)
    return re.sub(r"\s+", " ", line).strip()


def _is_fluff(s: str) -> bool:
    return any(re.search(p, s.strip(), re.IGNORECASE) for p in FLUFF)


def strengthen(bullet: str) -> tuple[str, bool]:
    """Return (rewritten, changed). Only rewrites phrasing, never adds facts."""
    b = bullet.strip().rstrip(".;").strip()
    low = b.lower()
    new = b
    for pat, fallback in PASSIVE:
        m = re.match(pat, b, re.IGNORECASE)
        if m:
            rest = m.group(1).strip()
            first = rest.split()[0].lower() if rest.split() else ""
            new = (GERUNDS[first] + rest[len(first):]) if first in GERUNDS else f"{fallback} {rest}"
            break
    else:
        first = low.split()[0] if low.split() else ""
        if first in GERUNDS:
            new = GERUNDS[first] + b[len(first):]
    new = new[:1].upper() + new[1:] if new else new
    return new, new != b


def _gerund_ok(s: str) -> bool:
    return bool(s)


def _explode_inline(text: str) -> str:
    """Pasted single-line text: put each recognised heading on its own line."""
    forms = sorted(HEADER_LOOKUP, key=len, reverse=True)
    alt = "|".join(re.escape(f) for f in forms)
    return re.sub(rf"(?:(?<=\s)|^)((?:{alt}))(?=\s*[:\s])\s*:?\s", lambda m: f"\n{m.group(1)}\n", text, flags=re.IGNORECASE)


_dropped: List[str] = []


def _sectionize(text: str):
    lines = [l.rstrip() for l in text.replace("\r", "").split("\n")]
    if len([l for l in lines if l.strip()]) <= 3 and len(text) > 150:
        lines = _explode_inline(text).split("\n")
    header: List[str] = []
    sections: Dict[str, List[str]] = {}
    cur = None
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if _is_fluff(_tidy(s)) and "@" not in s:      # "References available...", "I am a hard-working..."
            _dropped.append(s)
            continue
        key = s.rstrip(":").strip().lower()
        if key in HEADER_LOOKUP and len(s.split()) <= 5:
            cur = HEADER_LOOKUP[key]; sections.setdefault(cur, []); continue
        m = re.match(r"^([A-Za-z &]{3,30}?)\s*:\s+(.+)$", s)
        if m and m.group(1).strip().lower() in HEADER_LOOKUP and m.group(1).strip().lower() != "profile":
            cur = HEADER_LOOKUP[m.group(1).strip().lower()]; sections.setdefault(cur, []).append(m.group(2)); continue
        (sections.setdefault(cur, []) if cur else header).append(s)
    return header, sections


def _strip_contact(t: str) -> str:
    t = re.sub(r"\S+@\S+", " ", t)
    t = re.sub(r"(?:https?://|www\.)\S+|\b\w+\.(?:com|in|org|net)\S*", " ", t, flags=re.I)
    t = re.sub(r"\+?\d[\d\s().\-]{6,}\d", " ", t)
    return _tidy(t)


def _find_name(header: List[str]) -> str:
    for l in header[:4]:
        t = _strip_contact(_tidy(l))
        if "@" in t or re.search(r"\d{4,}", t) or "http" in t.lower() or "|" in t:
            continue
        if 2 <= len(t.split()) <= 4 and re.fullmatch(r"[A-Za-z][A-Za-z .'\-]+", t) and not _is_fluff(t):
            return t.title() if (t.isupper() or t.islower()) else t
    return ""


def _find_city(header: List[str], name: str) -> str:
    for l in header[:5]:
        for seg in re.split(r"\s*[|•·]\s*", l):
            seg = _tidy(seg)
            if not seg or seg == name or "@" in seg or re.search(r"\d{5,}", seg) or re.search(r"https?://|\.com|\.in|www\.", seg, re.I):
                continue
            if re.fullmatch(r"[A-Za-z .]+(?:,\s*[A-Za-z .]+){0,2}", seg) and len(seg.split()) <= 5 and seg.lower() != name.lower():
                if len(seg.split()) >= 2 and "," not in seg and seg.istitle() is False:
                    continue
                return seg
    return ""


# --------------------------------------------------------------------- experience
def _parse_jobs(lines: List[str]):
    """lines -> list of {head, bullets}. A dated line starts a job."""
    jobs, cur = [], None
    pending_title = ""
    rewritten = 0
    items = [_tidy(l) for l in lines if _tidy(l)]
    for i, t in enumerate(items):
        dated = bool(RE_RANGE.search(t))
        nxt_dated = i + 1 < len(items) and bool(RE_RANGE.search(items[i + 1]))
        if dated:
            m = RE_RANGE.search(t)
            after = t[m.end():].strip(" ,-:")
            if len(after.split()) >= 4:                    # description glued to the heading line
                t, tail = t[:m.end()], after
            else:
                tail = ""
            head = (pending_title + ", " if pending_title else "") + t
            cur = {"head": head, "bullets": []}; jobs.append(cur); pending_title = ""
            if tail:
                for p_ in [x.strip() for x in RE_SPLIT_SENT.split(tail) if len(x.split()) >= 3]:
                    if not _is_fluff(p_):
                        new_, ch = strengthen(p_); rewritten += ch; cur["bullets"].append(new_)
        elif nxt_dated and len(t.split()) <= 9 and not t.endswith("."):
            pending_title = t
        else:
            if cur is None:
                cur = {"head": "", "bullets": []}; jobs.append(cur)
            parts = [p.strip() for p in RE_SPLIT_SENT.split(t) if len(p.split()) >= 3] or [t]
            for p in parts:
                if _is_fluff(p):
                    continue
                new, ch = strengthen(p); rewritten += ch
                cur["bullets"].append(new)
    return [j for j in jobs if j["head"] or j["bullets"]], rewritten


def _jobs_to_text(jobs) -> str:
    blocks = []
    for j in jobs:
        lines = ([j["head"]] if j["head"] else []) + ["- " + b for b in j["bullets"]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# --------------------------------------------------------------------- skills
def _skill_tokens(lines: List[str]) -> List[str]:
    out = []
    for l in lines:
        l = re.sub(r"^[A-Za-z &/]{3,25}:\s*", "", _tidy(l))
        for tok in re.split(r"[,;|•·]|\s{2,}", l):
            tok = tok.strip(" .-")
            if 1 < len(tok) <= 40 and len(tok.split()) <= 4 and not re.search(r"\b(?:and|with|the|using)\b.*\b(?:and|with|the|using)\b", tok):
                out.append(tok)
    return out


def _merge_skills(listed: List[str], text: str) -> List[str]:
    seen, out = set(), []
    def add(s: str):
        canon = ALIAS_TO_CANON.get(s.lower(), s)
        k = canon.lower()
        if k not in seen:
            seen.add(k); out.append(canon)
    for s in listed:
        add(s)
    for s in extract_skills(text):
        low = s.lower()
        dup = any(low in k or k in low or ALIAS_TO_CANON.get(k.split()[-1]) == s for k in seen)
        if not dup:
            add(s)
    return out[:40]


def _group_skills(skills: List[str]) -> str:
    if len(skills) < 8:
        return ", ".join(skills)
    groups: Dict[str, List[str]] = {}
    for s in skills:
        groups.setdefault(CANON_TO_BUCKET.get(s, "other"), []).append(s)
    if len(groups) == 1:
        return ", ".join(skills)
    lines = []
    for b, items in sorted(groups.items(), key=lambda kv: (kv[0] == "other", -len(kv[1]))):
        lines.append(f"{BUCKET_NAMES.get(b, 'Other' if b == 'other' else b.replace('_', ' ').title())}: {', '.join(items)}")
    return "\n".join(lines)


# --------------------------------------------------------------------- main API
def improve(raw_text: str) -> dict:
    """Return {'draft', 'changes', 'needs_input', 'summary_generated'} for the editor."""
    text = raw_text.replace("\r", "")
    _dropped.clear()
    header, secs = _sectionize(text)
    changes: List[str] = []
    needs: List[str] = []

    # fallback for text with no headings at all
    if not secs:
        items = [_tidy(l) for l in text.split("\n") if _tidy(l)]
        exp_lines, edu_lines, other = [], [], []
        seen_job = False
        for t in items[len(header):] if header else items:
            if RE_RANGE.search(t):
                seen_job = True; exp_lines.append(t)
            elif RE_DEGREE.search(t) and len(t.split()) <= 20 and not seen_job:
                edu_lines.append(t)
            elif seen_job:
                exp_lines.append(t)
            else:
                other.append(t)
        if exp_lines: secs["experience"] = exp_lines
        if edu_lines: secs["education"] = edu_lines
        if other: secs["summary"] = other
        changes.append("Found no section headings, so details were sorted into Summary, Experience and Education by their content.")
    elif "education" not in secs:
        edu = [l for l in (secs.get("experience", []) + header) if RE_DEGREE.search(l) and not RE_RANGE.search(l) and len(l.split()) <= 20]
        if edu:
            secs["education"] = edu

    # ---- contact
    c = extract_contact(text)
    name = _find_name(header) or _find_name(text.split("\n")[:3])
    city = _find_city(header, name)
    email = (c["emails"] or [""])[0]
    phone = (c["phones"] or [""])[0]
    linkedin = (c["linkedin"] or [""])[0] if isinstance(c["linkedin"], list) else (c["linkedin"] or "")
    github = (c["github"] or [""])[0] if isinstance(c["github"], list) else (c["github"] or "")
    if not name: needs.append("Add your full name at the top.")
    if not email: needs.append("Add a professional email address. Without it recruiters can't reach you.")
    if not phone: needs.append("Add a phone number.")
    if not (linkedin or github): needs.append("Add a LinkedIn (or GitHub / portfolio) link.")

    # ---- experience
    jobs, rewritten = _parse_jobs(secs.get("experience", []))
    if rewritten:
        changes.append(f"Rewrote {rewritten} passive or weak line(s) with stronger action verbs (for example “Responsible for managing…” became “Managed…”). Please read them to make sure they're still accurate.")
    undated = [j["head"] or "an unnamed role" for j in jobs if j["head"] and not RE_RANGE.search(j["head"])]
    if jobs and any(not j["head"] for j in jobs):
        needs.append("Some experience lines have no job title, company or dates above them. Add a heading like “Data Analyst, Infosys, Jan 2021 - Present”.")
    for u in undated[:2]:
        needs.append(f"Add start and end dates for: {u}.")
    flat = [b for j in jobs for b in j["bullets"]]
    no_num = [b for b in flat if not re.search(r"\d", b)]
    if flat and len(no_num) >= max(1, len(flat) // 2):
        needs.append("Add a number (percent, amount, team size, how many or how often) to your achievements. Lines without numbers:")
        needs.extend("   • " + b for b in no_num[:6])

    # ---- education / extras
    edu_lines = []
    for l in secs.get("education", []):
        t = _tidy(l)
        if t and t not in edu_lines:
            edu_lines.append(t)
    if not edu_lines:
        needs.append("Add your education (degree, institution, year).")

    extras = []
    for k in EXTRA_ORDER:
        lines = [_tidy(l) for l in secs.get(k, []) if _tidy(l)]
        lines = [l for l in lines if not _is_fluff(l)]
        if lines:
            extras.append(TITLES[k] + "\n" + "\n".join("- " + l for l in lines))
    extras_text = "\n\n".join(extras)

    # ---- skills
    listed = _skill_tokens(secs.get("skills", []))
    skills = _merge_skills(listed, text)
    added = len(skills) - len(listed)
    if skills and added > 0 and listed:
        changes.append(f"Built a dedicated Skills section and added {added} skill(s) your resume already mentions in other places.")
    elif skills and not listed:
        changes.append(f"Created a Skills section from {len(skills)} skill(s) mentioned in your resume text.")
    if len(skills) < 8:
        needs.append(f"Only {len(skills)} skill(s) were found. Add the tools, software and strengths you really use (aim for 8 or more).")

    # ---- summary
    summary_raw = " ".join(_tidy(l) for l in secs.get("summary", []))
    sents = [s.strip() for s in RE_SPLIT_SENT.split(summary_raw) if s.strip()]
    kept = [s for s in sents if not _is_fluff(s)]
    if len(kept) < len(sents) or _dropped:
        changes.append("Removed filler statements (for example “hard-working team player” or “references available”).")
    summary = " ".join(kept)
    generated = False
    if len(summary.split()) < 12:
        parsed = parse_resume(text)
        yrs = float(parsed["experience"].get("years_experience") or 0)
        title = ""
        if jobs and jobs[0]["head"]:
            h = RE_RANGE.sub("", jobs[0]["head"]).strip(" ,-")
            first = h.split(",")[0].strip()
            if 0 < len(first.split()) <= 5 and not re.search(r"\d", first):
                title = first
        top = skills[:4]
        skill_txt = (", ".join(top[:-1]) + " and " + top[-1]) if len(top) > 1 else (top[0] if top else "")
        degree = parsed["education"].get("highest_degree") if isinstance(parsed.get("education"), dict) else ""
        if yrs >= 1:
            summary = f"{title or 'Professional'} with {round(yrs)} year{'s' if round(yrs) != 1 else ''} of experience" + (f". Skilled in {skill_txt}." if skill_txt else ".")
        else:
            summary = f"{title or 'Early-career professional'}" + (f" with a {degree}" if degree and degree.lower() != "none" else "") + (f", skilled in {skill_txt}." if skill_txt else ".")
        generated = True
        changes.append("Wrote a short summary from your own title, years of experience and skills. Edit it so it sounds like you.")
    else:
        summary = _tidy(summary)

    draft = {"name": name, "email": email, "phone": phone, "city": city, "linkedin": linkedin, "github": github,
             "summary": summary, "skills": skills, "experience": _jobs_to_text(jobs),
             "education": "\n".join(edu_lines), "extras": extras_text}

    if len(compose(draft).split()) < 250:
        needs.append("The resume is quite short. Add a line or two about what you actually did in each role, or add projects or certifications.")
    changes.insert(0, "Put everything under standard headings in a recruiter-friendly order: Summary, Skills, Experience, Education, then extras.")
    changes.append("Cleaned up the contact line, dashes, bullet symbols and capital letters.")
    return {"draft": draft, "changes": changes, "needs_input": needs, "summary_generated": generated}


def compose(d: dict) -> str:
    """Draft fields -> plain-text resume (also what gets scored)."""
    g = lambda k: (d.get(k) or "").strip() if isinstance(d.get(k), str) else d.get(k)
    out = [g("name") or "Your Name"]
    contact = [g(k) for k in ("email", "phone", "city", "linkedin", "github") if g(k)]
    if contact:
        out.append(" | ".join(contact))
    if g("summary"):
        out += ["", "Summary", g("summary")]
    skills = d.get("skills") or []
    if isinstance(skills, str):
        skills = [s.strip() for s in re.split(r"[,\n]", skills) if s.strip()]
    if skills:
        out += ["", "Skills", _group_skills(list(skills))]
    if g("experience"):
        out += ["", "Experience", _normalise_block(g("experience"))]
    if g("education"):
        out += ["", "Education", _normalise_block(g("education"), bullets=False)]
    if g("extras"):
        out += ["", _normalise_block(g("extras"))]
    return "\n".join(out).strip() + "\n"


def _normalise_block(block: str, bullets: bool = True) -> str:
    lines = []
    for raw in block.replace("\r", "").split("\n"):
        t = raw.strip()
        if not t:
            lines.append(""); continue
        is_b = t[:1] in "-•*·"
        t = _tidy(t)
        if not t:
            continue
        key = t.rstrip(":").lower()
        if key in HEADER_LOOKUP or RE_RANGE.search(t) or not bullets:
            lines.append(t)
        else:
            lines.append(("- " + t) if (is_b or bullets) else t)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def rescore(draft: dict) -> dict:
    text = compose(draft)
    s = score_resume(text, skip_contact=False).to_dict()
    return {"resume_text": text, "score": s}


# --------------------------------------------------------------------- DOCX
def to_docx(d: dict) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor, Inches

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.8)
    sec.top_margin = sec.bottom_margin = Inches(0.7)
    base = doc.styles["Normal"]
    base.font.name = "Calibri"; base.font.size = Pt(10.5)
    base.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    base.paragraph_format.space_after = Pt(2)

    def heading(txt):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(3)
        r = p.add_run(txt.upper()); r.bold = True; r.font.size = Pt(11); r.font.color.rgb = RGBColor(0x1d, 0x23, 0x40)
        pPr = p._p.get_or_add_pPr(); b = OxmlElement("w:pBdr"); bt = OxmlElement("w:bottom")
        for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "1"), ("w:color", "FF6B4A")):
            bt.set(qn(k), v)
        b.append(bt); pPr.append(b)

    def bullet(txt):
        p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(1)
        p.add_run(txt)

    name = (d.get("name") or "Your Name").strip()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(name); r.bold = True; r.font.size = Pt(20); r.font.color.rgb = RGBColor(0x1d, 0x23, 0x40)
    contact = [(d.get(k) or "").strip() for k in ("email", "phone", "city", "linkedin", "github")]
    contact = [c for c in contact if c]
    if contact:
        p = doc.add_paragraph(" | ".join(contact)); p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if (d.get("summary") or "").strip():
        heading("Summary"); doc.add_paragraph(d["summary"].strip())
    skills = d.get("skills") or []
    if isinstance(skills, str):
        skills = [s.strip() for s in re.split(r"[,\n]", skills) if s.strip()]
    if skills:
        heading("Skills")
        for line in _group_skills(list(skills)).split("\n"):
            if ":" in line:
                lab, rest = line.split(":", 1); p = doc.add_paragraph(); p.add_run(lab + ": ").bold = True; p.add_run(rest.strip())
            else:
                doc.add_paragraph(line)
    if (d.get("experience") or "").strip():
        heading("Experience")
        for line in _normalise_block(d["experience"]).split("\n"):
            if not line.strip():
                continue
            if line.startswith("- "):
                bullet(line[2:])
            else:
                p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(5); p.add_run(line).bold = True
    if (d.get("education") or "").strip():
        heading("Education")
        for line in _normalise_block(d["education"], bullets=False).split("\n"):
            if line.strip():
                doc.add_paragraph(line)
    if (d.get("extras") or "").strip():
        for line in _normalise_block(d["extras"]).split("\n"):
            if not line.strip():
                continue
            if line.rstrip(":").lower() in HEADER_LOOKUP:
                heading(line.rstrip(":"))
            elif line.startswith("- "):
                bullet(line[2:])
            else:
                doc.add_paragraph(line)
    buf = io.BytesIO(); doc.save(buf)
    return buf.getvalue()
