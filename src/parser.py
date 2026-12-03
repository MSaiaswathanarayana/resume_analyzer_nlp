"""
parser.py
---------
Turns an unstructured resume string into a structured record.

Extracted fields:
  * sections        -> {Summary, Experience, Education, Skills, ...}
  * education       -> highest degree + all degree mentions + institutions
  * experience      -> employment date ranges -> total years (union of spans)
  * job_titles      -> titles seen in the experience section
  * contact         -> delegated to preprocessing.extract_contact

Everything here is rule-based and works on the *normalised* (cased) text.
The corpus (LiveCareer export) uses a consistent set of section headers,
which is what makes header-splitting viable; the patterns below were
chosen after counting header frequencies across the corpus.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List, Tuple

try:
    from .preprocessing import normalise, extract_contact
    from .skills_db import extract_skills, group_by_bucket
except ImportError:
    from preprocessing import normalise, extract_contact
    from skills_db import extract_skills, group_by_bucket


# ----------------------------------------------------------------------
# 1. Section segmentation
# ----------------------------------------------------------------------
# canonical section -> header surface forms (order matters: longest first)
SECTION_HEADERS: Dict[str, List[str]] = {
    "summary": ["Professional Summary", "Career Overview", "Executive Profile",
                "Professional Profile", "Summary of Qualifications", "Summary",
                "Objective", "Profile"],
    "highlights": ["Skill Highlights", "Core Competencies", "Core Qualifications",
                   "Areas of Expertise", "Highlights", "Qualifications"],
    "skills": ["Technical Skills", "Computer Skills", "Additional Skills", "Skills"],
    "experience": ["Professional Experience", "Work Experience", "Work History",
                   "Employment History", "Experience History", "Experience"],
    "education": ["Education and Training", "Education & Training",
                  "Academic Background", "Education", "Training"],
    "accomplishments": ["Accomplishments", "Achievements", "Awards", "Honors"],
    "certifications": ["Certifications", "Certification", "Licenses",
                       "Professional Certifications"],
    "affiliations": ["Affiliations", "Professional Affiliations", "Memberships"],
    "publications": ["Publications", "Presentations", "Research"],
    "languages": ["Languages", "Language Skills"],
    "interests": ["Interests", "Hobbies", "Activities"],
}

_HEADER_LOOKUP = {}
for _canon, _forms in SECTION_HEADERS.items():
    for _f in _forms:
        _HEADER_LOOKUP[_f.lower()] = _canon

_ALL_HEADER_FORMS = sorted(_HEADER_LOOKUP, key=len, reverse=True)
_HEADER_ALT = "|".join(re.escape(h) for h in _ALL_HEADER_FORMS)

# STRICT: the header must be isolated by a whitespace gap (2+ spaces, a
# newline, or the start of the document). In this corpus the exporter lays
# resumes out as "...customer service.         Highlights         Focused on..."
# -- the gap is the layout signal that the word is a heading rather than
# prose. Without it, "Training and development" (a skill phrase) fires the
# Education header and swallows the rest of the resume into the wrong bucket.
_HEADER_RE_STRICT = re.compile(
    rf"(?:^|\n|\s{{2,}})(?:{_HEADER_ALT})\s*:?(?=\s{{2,}}|\n|$)",
    re.IGNORECASE,
)

# LOOSE fallback: bare keyword match, used only when the strict pass finds
# nothing (e.g. a plain-text resume with single-spaced headings).
_HEADER_RE_LOOSE = re.compile(
    rf"(?<![A-Za-z])(?:{_HEADER_ALT})(?![A-Za-z])", re.IGNORECASE
)


def _canon_of(raw_header: str) -> str | None:
    return _HEADER_LOOKUP.get(raw_header.strip().strip(":").lower())


def split_sections(text: str) -> Dict[str, str]:
    """
    Split a resume into canonical sections.

    IMPORTANT: this runs on the RAW text, not the normalised text, because
    the multi-space gaps that mark headings are exactly what `normalise`
    collapses. Section bodies are normalised individually on the way out.

    Returns section -> body. Text before the first header (usually the
    candidate's name and headline) is stored under `_header`. Repeated
    sections are concatenated.
    """
    if not isinstance(text, str) or not text.strip():
        return {}

    matches = list(_HEADER_RE_STRICT.finditer(text))
    if not matches:
        matches = list(_HEADER_RE_LOOSE.finditer(text))
    if not matches:
        return {"_header": "", "_body": normalise(text)}

    sections: Dict[str, str] = {}

    pre = normalise(text[: matches[0].start()])
    if pre:
        sections["_header"] = pre

    for i, m in enumerate(matches):
        canon = _canon_of(m.group(0))
        if canon is None:
            continue
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = normalise(text[start:end]).strip(" :-\u2013\u2014")
        if len(body) < 3:          # header present but empty
            continue
        sections[canon] = (sections.get(canon, "") + " " + body).strip()

    return sections


# ----------------------------------------------------------------------
# 2. Education
# ----------------------------------------------------------------------
# Degree detection is split into two pattern sets, because matching short
# abbreviations case-insensitively is catastrophic:
#     "I want to be a leader"  -> \bb\.?e\.?\b  fired Bachelor
#     "Based in MD"            -> \bm\.?d\.?\b  fired Doctorate
#     "MS Office"              -> \bm\.?s\.?\b  fired Master
# Full words ("bachelor", "doctorate") are safe case-insensitively. Bare
# 2-letter abbreviations are only trusted when they are UPPERCASE *and*
# either dotted (B.S.) or followed by degree context ("BS in Finance").
#
# Ordered low -> high so we can take max().
_CTX = r"(?=\s*(?:in|of|degree|,|;|\-|\u2013)\b)"

DEGREE_LEVELS: List[Tuple[str, int, List[str], List[str]]] = [
    ("High School", 1,
     [r"high school", r"secondary school", r"\bg\.?e\.?d\.?\b"],
     []),
    ("Certificate", 2,
     [r"\bcertificate\b", r"\bcertification\b",
      # "High School Diploma" must not outrank High School.
      r"(?<!high school )(?<!secondary school )\bdiploma\b"],
     []),
    ("Associate", 3,
     [r"\bassociate(?:'?s)?\s+(?:degree|of|in)\b", r"\bassociate(?:'?s)?\s+d\b"],
     [r"\bA\.A\.?S?\.", rf"\bAAS?\b{_CTX}"]),
    ("Bachelor", 4,
     [r"\bbachelor(?:'?s)?\b", r"\bundergraduate degree\b", r"\bb\.?tech\b",
      r"\bbsc\b", r"\bb\.sc\b"],
     [r"\bB\.\s?[ASE]\.", r"\bB\.Tech\b", rf"\bB[ASE]\b{_CTX}"]),
    ("Master", 5,
     [r"\bmaster(?:'?s)?\b", r"\bmba\b", r"\bm\.?b\.?a\.?\b",
      r"\bgraduate degree\b", r"\bm\.?tech\b", r"\bmsc\b", r"\bm\.sc\b"],
     [r"\bM\.\s?[ASE]\.", r"\bM\.Ed\.", r"\bM\.Tech\b", rf"\bM[ASE]\b{_CTX}"]),
    ("Doctorate", 6,
     [r"\bph\.?\s?d\b", r"\bdoctorate\b", r"\bdoctoral\b", r"\bpost.?doc"],
     [r"\bPh\.?\s?D\b", r"\bM\.D\.", r"\bJ\.D\.", r"\bEd\.D\.",
      rf"\bJD\b{_CTX}"]),
]

_DEGREE_RES = [
    (name, rank,
     re.compile("|".join(ci), re.IGNORECASE) if ci else None,
     re.compile("|".join(cs)) if cs else None)      # case-SENSITIVE
    for name, rank, ci, cs in DEGREE_LEVELS
]

RE_INSTITUTION = re.compile(
    r"\b([A-Z][A-Za-z&.\-']+(?:\s+[A-Z][A-Za-z&.\-']+){0,4}\s+"
    r"(?:University|College|Institute|Academy|School|Polytechnic))\b"
)

RE_GRAD_YEAR = re.compile(r"\b(19[7-9]\d|20[0-4]\d)\b")


def extract_education(text: str, sections: Dict[str, str] | None = None) -> dict:
    """Identify degrees, the highest one, institutions and graduation years."""
    scope = (sections or {}).get("education") or text
    scope = normalise(scope)

    found = []
    for name, rank, ci_rx, cs_rx in _DEGREE_RES:
        if (ci_rx and ci_rx.search(scope)) or (cs_rx and cs_rx.search(scope)):
            found.append((name, rank))

    highest = max(found, key=lambda x: x[1])[0] if found else None
    highest_rank = max((r for _, r in found), default=0)

    institutions = sorted(set(RE_INSTITUTION.findall(scope)))[:5]
    years = sorted({int(y) for y in RE_GRAD_YEAR.findall(scope)})

    return {
        "degrees": [n for n, _ in sorted(found, key=lambda x: -x[1])],
        "highest_degree": highest,
        "highest_degree_rank": highest_rank,
        "institutions": institutions,
        "years": years,
    }


# ----------------------------------------------------------------------
# 3. Experience duration
# ----------------------------------------------------------------------
MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}
MONTHS.update({m[:3].lower(): i for m, i in list(MONTHS.items())})

_CURRENT = r"(?:Current|Present|Now|Today|Ongoing)"

# "January 2015 to March 2018" / "Jan 2015 to Current"
RE_RANGE_MONTH = re.compile(
    rf"([A-Z][a-z]{{2,8}})\.?\s+(\d{{4}})\s*(?:to|-|–|—|through|until)\s*"
    rf"(?:([A-Z][a-z]{{2,8}})\.?\s+(\d{{4}})|{_CURRENT})",
    re.IGNORECASE,
)
# "01/2015 to 03/2018"
RE_RANGE_SLASH = re.compile(
    rf"(\d{{1,2}})/(\d{{4}})\s*(?:to|-|–|—)\s*(?:(\d{{1,2}})/(\d{{4}})|{_CURRENT})",
    re.IGNORECASE,
)
# "2015 - 2018"
RE_RANGE_YEAR = re.compile(
    rf"\b(19[7-9]\d|20[0-4]\d)\s*(?:to|-|–|—)\s*(?:(19[7-9]\d|20[0-4]\d)|{_CURRENT})\b",
    re.IGNORECASE,
)
# "7+ years of experience"
RE_STATED_YEARS = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:progressive\s+|relevant\s+)?"
    r"(?:experience|background|expertise)",
    re.IGNORECASE,
)


def _to_month_index(year: int, month: int) -> int:
    """Absolute month number so spans can be compared as integers."""
    return year * 12 + (month - 1)


def _parse_spans(text: str, today: datetime | None = None) -> List[Tuple[int, int]]:
    """Collect every employment date range as (start_month_idx, end_month_idx)."""
    today = today or datetime.now()
    now_idx = _to_month_index(today.year, today.month)
    spans: List[Tuple[int, int]] = []

    for m in RE_RANGE_MONTH.finditer(text):
        smon, syr, emon, eyr = m.groups()
        if smon.lower() not in MONTHS:
            continue
        start = _to_month_index(int(syr), MONTHS[smon.lower()])
        if eyr and emon and emon.lower() in MONTHS:
            end = _to_month_index(int(eyr), MONTHS[emon.lower()])
        else:
            end = now_idx
        if 0 < end - start < 720:      # sanity: under 60 years
            spans.append((start, end))

    for m in RE_RANGE_SLASH.finditer(text):
        smon, syr, emon, eyr = m.groups()
        if not (1 <= int(smon) <= 12):
            continue
        start = _to_month_index(int(syr), int(smon))
        end = (_to_month_index(int(eyr), int(emon))
               if eyr and emon and 1 <= int(emon) <= 12 else now_idx)
        if 0 < end - start < 720:
            spans.append((start, end))

    # Year-only ranges ("2011 - 2014") are the least reliable pattern: they
    # also match degree dates, award dates and project timelines. Use them
    # only when no month-precision range was found anywhere in the scope,
    # otherwise they double-count the same jobs at coarser precision.
    # Mixed resumes ("Jan 2019 - Dec 2020" and "2021 to Current") are common, so a
    # year-only range is also kept when it does NOT overlap the month-precision
    # spans already found (an overlap means it is the same job counted twice).
    month_spans = list(spans)
    for m in RE_RANGE_YEAR.finditer(text):
        syr, eyr = m.groups()
        start = _to_month_index(int(syr), 1)
        end = _to_month_index(int(eyr), 12) if eyr else now_idx
        if not (0 < end - start < 720):
            continue
        if month_spans:
            overlap = sum(max(0, min(end, b) - max(start, a)) for a, b in month_spans)
            if overlap >= 0.3 * (end - start):
                continue
        spans.append((start, end))

    return spans


def _merge_spans(spans: List[Tuple[int, int]]) -> int:
    """
    Total months covered by the UNION of spans.

    This matters: resumes routinely list concurrent roles (a part-time job
    overlapping a full-time one). Naively summing durations double-counts
    those and inflates the estimate. Merging overlapping intervals first
    gives calendar time actually spent working.
    """
    if not spans:
        return 0
    spans = sorted(spans)
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return sum(e - s for s, e in merged)


def extract_experience(
    text: str,
    sections: Dict[str, str] | None = None,
    reference_date: datetime | None = None,
) -> dict:
    """
    Estimate years of professional experience.

    Strategy: prefer the date-range union (objective). Fall back to a
    self-stated "N years of experience" claim only when no dates parse.

    `reference_date` is what "Current"/"Present" resolves to. For rows from
    the archived corpus pass CORPUS_SNAPSHOT_DATE; for a resume uploaded
    today leave it as None (-> datetime.now()). See config.py for why.
    """
    norm = normalise(text)
    scope = (sections or {}).get("experience") or norm

    spans = _parse_spans(scope, reference_date)
    if not spans:                       # dates may sit outside the section
        spans = _parse_spans(norm, reference_date)

    months = _merge_spans(spans)
    years_from_dates = round(months / 12, 1)

    stated = [int(m.group(1)) for m in RE_STATED_YEARS.finditer(norm)]
    years_stated = max(stated) if stated else None

    if years_from_dates > 0:
        years, source = years_from_dates, "date_ranges"
    elif years_stated:
        years, source = float(years_stated), "self_stated"
    else:
        years, source = 0.0, "unknown"

    return {
        "n_positions": len(spans),
        "total_months": months,
        "years_experience": years,
        "years_stated": years_stated,
        "source": source,
        "seniority": _seniority(years),
    }


def _seniority(years: float) -> str:
    if years == 0:
        return "Unknown"
    if years < 2:
        return "Entry Level"
    if years < 5:
        return "Mid Level"
    if years < 10:
        return "Senior"
    return "Expert / Leadership"


# ----------------------------------------------------------------------
# 4. Job titles
# ----------------------------------------------------------------------
TITLE_KEYWORDS = (
    r"Manager|Director|Engineer|Developer|Analyst|Consultant|Specialist|"
    r"Coordinator|Supervisor|Administrator|Assistant|Associate|Officer|"
    r"Technician|Designer|Architect|Accountant|Nurse|Chef|Attorney|"
    r"Representative|Executive|President|Intern|Clerk|Agent|Advisor|Lead"
)
RE_TITLE = re.compile(
    rf"\b((?:[A-Z][A-Za-z]*[\s/\-]){{0,3}}(?:{TITLE_KEYWORDS})(?:\s[IVX]{{1,3}})?)\b"
)


def extract_titles(text: str, sections: Dict[str, str] | None = None) -> List[str]:
    """Pull plausible job titles, most frequent first."""
    scope = (sections or {}).get("experience") or normalise(text)
    raw = [t.strip() for t in RE_TITLE.findall(scope)]
    counts: Dict[str, int] = {}
    for t in raw:
        if 3 < len(t) < 50:
            counts[t] = counts.get(t, 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:10]]


# ----------------------------------------------------------------------
# 5. Full parse
# ----------------------------------------------------------------------
def parse_resume(text: str, reference_date: datetime | None = None) -> dict:
    """
    Run every extractor and return one structured record.

    `reference_date` anchors "Current" in employment dates -- pass
    CORPUS_SNAPSHOT_DATE for archived rows, None for live uploads.
    """
    norm = normalise(text)
    sections = split_sections(text)   # RAW text: needs the whitespace layout
    skills = extract_skills(norm)

    return {
        "n_chars": len(norm),
        "n_words": len(norm.split()),
        "sections_found": [k for k in sections if not k.startswith("_")],
        "sections": sections,
        "contact": extract_contact(norm),
        "education": extract_education(norm, sections),
        "experience": extract_experience(norm, sections, reference_date),
        "job_titles": extract_titles(norm, sections),
        "skills": skills,
        "skills_by_bucket": group_by_bucket(skills),
        "n_skills": len(skills),
    }


if __name__ == "__main__":
    import json
    import pandas as pd
    from config import RAW_CSV

    df = pd.read_csv(RAW_CSV if RAW_CSV.exists() else "/mnt/user-data/uploads/Resume.csv")
    rec = parse_resume(df.Resume_str.iloc[0])
    rec["sections"] = {k: v[:80] + "..." for k, v in rec["sections"].items()}
    print(json.dumps(rec, indent=2, default=str)[:2600])
