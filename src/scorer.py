"""
scorer.py
---------
Rates a resume's QUALITY, independent of any specific job.

This is a different question from matcher.py. The matcher asks "does this
person fit this role?". The scorer asks "is this document doing its job?".
A brilliant engineer with a badly written resume should score high on the
first and low on the second, and the feedback should say so.

Scoring is rubric-based, not learned. There is no ground-truth "resume
quality" label in this dataset, so a supervised model would be inventing a
target. A transparent rubric is also the only defensible option for a tool
that gives people career advice -- every point lost maps to a stated reason
the user can act on.

Rubric (100 points):
    Completeness   25   expected sections present
    Contact        10   reachable: email, phone, profile link
    Skills         20   breadth and diversity of evidenced skills
    Experience     20   parseable dated history, sensible tenure
    Impact         15   quantified achievements and strong action verbs
    Readability    10   length in range, no wall-of-text
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List

try:
    from .preprocessing import normalise, extract_contact
    from .parser import split_sections, extract_education, extract_experience
    from .skills_db import extract_skills, CANON_TO_BUCKET
except ImportError:
    from preprocessing import normalise, extract_contact
    from parser import split_sections, extract_education, extract_experience
    from skills_db import extract_skills, CANON_TO_BUCKET


MAX_POINTS = {
    "completeness": 25, "contact": 10, "skills": 20,
    "experience": 20, "impact": 15, "readability": 10,
}

ESSENTIAL_SECTIONS = ["summary", "experience", "education", "skills"]
BONUS_SECTIONS = ["highlights", "accomplishments", "certifications"]

# Strong action verbs signal ownership; weak openers signal passivity.
STRONG_VERBS = {
    "achieved", "built", "created", "delivered", "designed", "developed",
    "directed", "drove", "engineered", "established", "exceeded", "executed",
    "expanded", "generated", "implemented", "improved", "increased",
    "initiated", "launched", "led", "managed", "negotiated", "optimized",
    "optimised", "orchestrated", "overhauled", "pioneered", "produced",
    "reduced", "redesigned", "resolved", "restructured", "saved", "scaled",
    "spearheaded", "streamlined", "supervised", "transformed", "won",
}
WEAK_PHRASES = [
    "responsible for", "duties included", "worked on", "helped with",
    "assisted with", "tasked with", "involved in", "in charge of",
]

# Quantified impact: percentages, money, multipliers, magnitudes.
RE_QUANT = re.compile(
    r"(\d+(?:\.\d+)?\s*%)"                                              # 40%  12.5 %
    r"|([$\u20b9\u20ac\u00a3]\s?\d[\d,\.]*\s*(?:k|m|b|lakhs?|crores?|million|billion|thousand)?)"  # $5k  \u20b92 lakh
    r"|(\b\d+(?:\.\d+)?x\b)"                                           # 3x
    r"|(\b\d{1,3}(?:,\d{3})+\b)"                                        # 12,000
    r"|(\b\d+(?:\.\d+)?[kmb]\b)"                                       # 2M  10k
    r"|(\b\d+\+?\s+(?:[a-z]+\s+)?(?:users|customers|clients|members|people|employees|engineers|developers|students|patients|"
    r"projects|teams?|systems|applications|apps|services|requests|transactions|orders|accounts|stores|"
    r"hours|days|weeks|months|bugs|issues|tickets|reports|dashboards|pipelines|campaigns|leads|"
    r"sales|calls|cases|products|vendors|locations|countries)\b)"          # 120 bugs  5 teams
    r"|(\bteam of \d+\b)",                                               # team of 5
    re.IGNORECASE,
)

# ----------------------------------------------------------------------
# Redaction detection
# ----------------------------------------------------------------------
# The LiveCareer corpus is published with PII stripped: employer names are
# replaced by the literal "Company Name", locations by "City , State", and
# emails/phones are removed outright. Measured on this dataset, 100% of
# resumes contain the "Company Name" placeholder while only 0.25% retain an
# email address.
#
# Scoring those resumes on the Contact rubric measures the PUBLISHER's
# redaction, not the candidate's document, and it dragged the contact
# component to 2% of available points across the board -- a constant penalty
# that tells the user nothing. When redaction is detected we drop the
# Contact component and renormalise the remaining rubric to 100, so corpus
# scores stay comparable with scores for real uploaded resumes.
REDACTION_MARKERS = [
    "company name", "city , state", "city, state",
    "state ,", "xxxxx", "[redacted]",
]


def looks_redacted(text: str) -> bool:
    low = text.lower()
    return sum(low.count(m) for m in REDACTION_MARKERS) >= 2


@dataclass
class ResumeScore:
    total: float
    grade: str
    breakdown: Dict[str, float] = field(default_factory=dict)
    max_points: Dict[str, int] = field(default_factory=lambda: dict(MAX_POINTS))
    strengths: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _grade(total: float) -> str:
    if total >= 85:
        return "A - Excellent"
    if total >= 70:
        return "B - Good"
    if total >= 55:
        return "C - Needs work"
    if total >= 40:
        return "D - Weak"
    return "F - Major rework needed"


def score_resume(text: str, reference_date=None,
                 skip_contact: bool | None = None,
                 skip_length: bool = False) -> ResumeScore:
    """
    Score a resume 0-100 against the rubric.

    `skip_contact=None` auto-detects PII redaction (see looks_redacted).
    Pass False to force the Contact component on, True to force it off.
    `skip_length=True` leaves word count out of Readability (used for profiles built
    from the step-by-step form, which are compact by design).
    """
    norm = normalise(text)
    redacted = looks_redacted(text) if skip_contact is None else skip_contact
    sections = split_sections(text)
    found = {k for k in sections if not k.startswith("_")}
    contact = extract_contact(norm)
    skills = extract_skills(norm)
    exp = extract_experience(norm, sections, reference_date)
    edu = extract_education(norm, sections)

    words = norm.split()
    n_words = len(words)
    lower = norm.lower()

    breakdown, strengths, issues, suggestions = {}, [], [], []

    # ---------------- 1. Completeness (25) ----------------
    have_essential = [s for s in ESSENTIAL_SECTIONS if s in found]
    missing_essential = [s for s in ESSENTIAL_SECTIONS if s not in found]
    pts = 20 * len(have_essential) / len(ESSENTIAL_SECTIONS)
    pts += min(5, 2.5 * len([s for s in BONUS_SECTIONS if s in found]))
    breakdown["completeness"] = round(pts, 1)

    if not missing_essential:
        strengths.append("All four core sections present (summary, experience, education, skills).")
    else:
        issues.append(f"Missing core section(s): {', '.join(missing_essential)}.")
        suggestions.append(f"Add a clearly-labelled {missing_essential[0].title()} section -- "
                           "automated screeners segment on those headings.")

    # ---------------- 2. Contact (10) ----------------
    if redacted:
        # PII was stripped by the publisher; judging it would be meaningless.
        pass
    else:
        pts = 0
        if contact["emails"]:
            pts += 5
        else:
            issues.append("No email address detected.")
            suggestions.append("Put a professional email in the header. Without it you are unreachable.")
        if contact["phones"]:
            pts += 3
        else:
            issues.append("No phone number detected.")
        if contact["linkedin"] or contact["github"] or contact["urls"]:
            pts += 2
            strengths.append("Includes a professional profile link.")
        else:
            suggestions.append("Add a LinkedIn (or GitHub/portfolio) URL.")
        breakdown["contact"] = float(pts)

    # ---------------- 3. Skills (20) ----------------
    n_skills = len(skills)
    buckets = {CANON_TO_BUCKET.get(s) for s in skills} - {None}
    # 12+ distinct skills saturates breadth; 4+ buckets saturates diversity.
    pts = min(14, 14 * n_skills / 12) + min(6, 6 * len(buckets) / 4)
    breakdown["skills"] = round(pts, 1)

    if n_skills >= 12:
        strengths.append(f"Strong skill coverage: {n_skills} distinct skills across {len(buckets)} areas.")
    elif n_skills < 5:
        issues.append(f"Only {n_skills} recognised skill(s) found.")
        suggestions.append("List concrete tools and technologies by name in a Skills section. "
                           "Vague phrasing like 'various software' is invisible to keyword screeners.")

    # ---------------- 4. Experience (20) ----------------
    pts = 0
    if exp["n_positions"] >= 1:
        pts += 8
        pts += min(6, 2 * exp["n_positions"])
        yrs = exp["years_experience"]
        pts += 6 if yrs >= 3 else (3 if yrs >= 1 else 1)
        strengths.append(f"{exp['n_positions']} dated role(s), ~{yrs:.1f} years total "
                         f"({exp['seniority']}).")
    else:
        issues.append("No parseable employment dates found.")
        suggestions.append("Give every role an explicit start and end date "
                           "(e.g. 'Mar 2019 to Jun 2022'). Undated history cannot be verified.")
    breakdown["experience"] = round(min(20, pts), 1)

    # ---------------- 5. Impact (15) ----------------
    quant_hits = len(RE_QUANT.findall(norm))
    verb_hits = sum(1 for w in words if w.lower().strip(".,;:") in STRONG_VERBS)
    weak_hits = sum(lower.count(p) for p in WEAK_PHRASES)

    pts = min(9, 9 * quant_hits / 8) + min(6, 6 * verb_hits / 10)
    pts -= min(5, 1.5 * weak_hits)          # passive phrasing is a real penalty
    breakdown["impact"] = round(max(0, pts), 1)

    if quant_hits >= 8:
        strengths.append(f"{quant_hits} quantified results -- numbers make claims credible.")
    elif quant_hits < 3:
        issues.append(f"Only {quant_hits} quantified achievement(s).")
        suggestions.append("Convert duties into measurable outcomes: "
                           "'Reduced month-end close from 9 to 4 days' beats 'Handled month-end close'.")
    if weak_hits >= 3:
        issues.append(f"{weak_hits} passive phrases (e.g. 'responsible for').")
        suggestions.append("Replace 'Responsible for X' with a strong verb: 'Led X', 'Delivered X'.")

    # ---------------- 6. Readability (10) ----------------
    pts = 0
    if skip_length:
        pass
    elif 400 <= n_words <= 1200:
        pts += 7
        strengths.append(f"Length is appropriate ({n_words} words).")
    elif 250 <= n_words < 400 or 1200 < n_words <= 1600:
        pts += 4
        issues.append(f"Length is borderline ({n_words} words).")
    else:
        pts += 1
        issues.append(f"Length is off-target ({n_words} words).")
        suggestions.append("Aim for roughly 450-900 words for one to two pages.")
    if len(found) >= 5:
        pts += 3
    elif len(found) >= 3:
        pts += 2
    if skip_length:
        pts = pts * 10 / 3            # clarity of the skills list is the only readability signal left
    breakdown["readability"] = round(min(10, pts), 1)

    # Renormalise to a 0-100 scale over the components actually applied, so a
    # redacted resume is not silently capped at 90.
    applied_max = {k: v for k, v in MAX_POINTS.items() if k in breakdown}
    raw_total = sum(breakdown.values())
    total = round(100 * raw_total / sum(applied_max.values()), 1)

    if redacted:
        issues.append("Contact details appear redacted in this file, so the "
                      "Contact component was excluded and the score renormalised.")

    return ResumeScore(
        total=total,
        grade=_grade(total),
        breakdown=breakdown,
        max_points=applied_max,
        strengths=strengths,
        issues=issues,
        suggestions=suggestions,
        stats={
            "redacted": redacted,
            "n_words": n_words,
            "n_sections": len(found),
            "sections": sorted(found),
            "n_skills": n_skills,
            "skill_areas": sorted(b for b in buckets),
            "years_experience": exp["years_experience"],
            "n_positions": exp["n_positions"],
            "seniority": exp["seniority"],
            "highest_degree": edu["highest_degree"],
            "quantified_results": quant_hits,
            "strong_verbs": verb_hits,
            "weak_phrases": weak_hits,
            "has_email": bool(contact["emails"]),
            "has_phone": bool(contact["phones"]),
        },
    )


if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from config import CLEAN_PARQUET, CORPUS_SNAPSHOT_DATE

    df = pd.read_parquet(CLEAN_PARQUET)
    scores = [score_resume(t, CORPUS_SNAPSHOT_DATE) for t in df.raw_text.head(400)]
    totals = np.array([s.total for s in scores])

    print(f"Scored {len(scores)} resumes")
    print(f"  mean {totals.mean():.1f}  median {np.median(totals):.1f}  "
          f"min {totals.min():.1f}  max {totals.max():.1f}")
    print("\nGrade distribution:")
    import collections
    for g, c in collections.Counter(s.grade for s in scores).most_common():
        print(f"  {g:26s} {c:4d}  ({100*c/len(scores):.1f}%)")

    print("\nMean points per component (of max):")
    for k, mx in MAX_POINTS.items():
        vals = [s.breakdown[k] for s in scores if k in s.breakdown]
        if not vals:
            print(f"  {k:14s}   -- skipped (redacted corpus)")
            continue
        m = np.mean(vals)
        print(f"  {k:14s} {m:5.1f} / {mx:2d}   ({100*m/mx:.0f}%)")

    best = max(scores, key=lambda s: s.total)
    print(f"\n--- Best resume: {best.total} ({best.grade}) ---")
    for s in best.strengths:
        print("  +", s)
    for s in best.issues:
        print("  -", s)
