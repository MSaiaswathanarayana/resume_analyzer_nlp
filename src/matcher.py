"""
matcher.py
----------
Scores how well a resume fits a job description.

The final match score blends three independent signals, because any one of
them alone is gameable or brittle:

  1. SEMANTIC (TF-IDF cosine, weight 0.40)
     Whole-document similarity. Catches domain fit even when exact skill
     words differ. Brittle alone: a resume stuffed with JD keywords scores
     high without any real depth.

  2. SKILL COVERAGE (weight 0.45)
     Fraction of skills required by the JD that appear in the resume, via
     the gazetteer. This is the signal a recruiter actually cares about and
     it is fully explainable ("you are missing Docker, Kubernetes").
     Required skills are weighted higher than nice-to-haves.

  3. EXPERIENCE FIT (weight 0.15)
     Compares parsed years against years demanded by the JD. Capped so that
     being over-qualified is not punished into the ground.

Design note: the vectorizer is the one fitted in train.py. Fitting a fresh
TF-IDF on a single JD + single resume would give a meaningless IDF (every
term appears in 1 of 2 documents), so the corpus-fitted vocabulary matters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .config import VECTORIZER_PATH
    from .preprocessing import clean_text, normalise
    from .skills_db import extract_skills, CANON_TO_BUCKET
    from .parser import extract_experience, split_sections, RE_STATED_YEARS
except ImportError:
    from config import VECTORIZER_PATH
    from preprocessing import clean_text, normalise
    from skills_db import extract_skills, CANON_TO_BUCKET
    from parser import extract_experience, split_sections, RE_STATED_YEARS


WEIGHTS = {"semantic": 0.40, "skills": 0.45, "experience": 0.15}

# JD phrasing that marks a hard requirement vs a preference.
RE_REQUIRED_BLOCK = re.compile(
    r"(required|requirements|must have|minimum qualifications|"
    r"basic qualifications|you must)", re.IGNORECASE)
RE_PREFERRED_BLOCK = re.compile(
    r"(preferred|nice to have|bonus|plus|desired|good to have)", re.IGNORECASE)


@dataclass
class MatchResult:
    overall_score: float
    verdict: str
    semantic_score: float
    semantic_percentile: float = 0.0
    skill_score: float = 0.0
    required_coverage: float = 0.0
    experience_score: float = 0.0
    matched_skills: List[str] = field(default_factory=list)
    missing_required: List[str] = field(default_factory=list)
    missing_preferred: List[str] = field(default_factory=list)
    extra_skills: List[str] = field(default_factory=list)
    jd_years_required: float | None = None
    resume_years: float = 0.0
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def parse_job_description(jd_text: str) -> dict:
    """
    Pull structured requirements out of a free-text JD.

    Splits the JD at the first "preferred / nice to have" marker so skills
    listed after it are treated as soft requirements. Crude, but it matches
    how JDs are actually written and it is transparent to the user.
    """
    norm = normalise(jd_text)

    split_at = None
    m = RE_PREFERRED_BLOCK.search(norm)
    if m:
        split_at = m.start()

    required_part = norm[:split_at] if split_at else norm
    preferred_part = norm[split_at:] if split_at else ""

    req = extract_skills(required_part)
    pref = {s: c for s, c in extract_skills(preferred_part).items() if s not in req}

    years = [int(x.group(1)) for x in RE_STATED_YEARS.finditer(norm)]
    # A JD saying "3+ years" and "5+ years in management" -> take the minimum
    # bar, since that is the screening threshold.
    jd_years = float(min(years)) if years else None

    return {
        "required_skills": list(req),
        "preferred_skills": list(pref),
        "years_required": jd_years,
        "n_words": len(norm.split()),
    }


def _experience_fit(resume_years: float, jd_years: float | None) -> float:
    """
    1.0 if the candidate meets the bar. Below the bar, scale linearly.
    Over-qualification is NOT penalised to zero -- a 15-year candidate for a
    5-year role is still a valid (if expensive) hire, so it caps at 1.0.
    """
    if jd_years is None or jd_years <= 0:
        return 1.0 if resume_years > 0 else 0.5   # unknown bar -> neutral-ish
    if resume_years >= jd_years:
        return 1.0
    return round(max(0.0, resume_years / jd_years), 4)


def _verdict(score: float, required_coverage: float | None = None) -> str:
    """
    Map a blended score to a label, GATED on hard-requirement coverage.

    Without the gate the blend is dishonest: a long-tenured candidate whose
    wording happens to sit in the 99th percentile scores ~0.63 ("Good match")
    while missing 8 of 10 required skills, because semantic (0.40) and
    experience (0.15) together outweigh skill coverage (0.45). No recruiter
    would call that a good match.

    A hard requirement is hard. If fewer than half the required skills are
    evidenced, the verdict is capped at "Partial match" no matter how well
    the other components score; below a quarter, it is capped at "Weak".
    The numeric score is left untouched so ranking within a pool still works
    -- only the human-facing label is constrained.
    """
    if required_coverage is not None:
        if required_coverage < 0.25:
            return "Weak match"
        if required_coverage < 0.50:
            return min("Partial match", _raw_verdict(score), key=_VERDICT_ORDER.index)
    return _raw_verdict(score)


def _raw_verdict(score: float) -> str:
    if score >= 0.75:
        return "Strong match"
    if score >= 0.55:
        return "Good match"
    if score >= 0.35:
        return "Partial match"
    return "Weak match"


_VERDICT_ORDER = ["Weak match", "Partial match", "Good match", "Strong match"]


class ResumeJobMatcher:
    """
    Reusable matcher. Loads the corpus-fitted vectorizer once.

    If a reference corpus is supplied, the semantic component is calibrated
    by PERCENTILE RANK rather than by a fixed divisor. This matters a lot:
    measured on this corpus, TF-IDF cosine between the sample JD and 2481
    real resumes maxes out at 0.211, with p99 = 0.080 and a median of 0.014.
    A short JD and a long resume share little vocabulary by construction, so
    raw cosine is compressed into a tiny range near zero. Dividing by a
    hand-picked constant therefore made even the single best candidate in
    the corpus score ~0.4 on this component, and every candidate read as a
    "weak match".

    Percentile calibration answers the question a recruiter actually has --
    "how does this applicant compare to the field?" -- and is invariant to
    the absolute scale of the similarity metric.
    """

    # Fallback divisor when no reference corpus is available: the p99 of the
    # observed JD-vs-corpus similarity distribution.
    FALLBACK_SCALE = 0.08

    def __init__(self, vectorizer=None, reference_texts: List[str] | None = None):
        self.vec = vectorizer or joblib.load(VECTORIZER_PATH)
        self._ref = None
        if reference_texts:
            self._ref = self.vec.transform([clean_text(t) for t in reference_texts])

    def raw_similarity(self, resume_text: str, jd_text: str) -> float:
        X = self.vec.transform([clean_text(resume_text), clean_text(jd_text)])
        return float(cosine_similarity(X[0], X[1])[0, 0])

    def semantic_similarity(self, resume_text: str, jd_text: str) -> tuple[float, float]:
        """Return (raw_cosine, calibrated_0_to_1)."""
        raw = self.raw_similarity(resume_text, jd_text)
        if self._ref is None:
            return raw, min(1.0, raw / self.FALLBACK_SCALE)
        jd_vec = self.vec.transform([clean_text(jd_text)])
        ref_sims = cosine_similarity(jd_vec, self._ref).ravel()
        pct = float((ref_sims < raw).mean())   # percentile rank in the field
        return raw, pct

    def match(self, resume_text: str, jd_text: str,
              reference_date=None) -> MatchResult:
        jd = parse_job_description(jd_text)
        norm_resume = normalise(resume_text)
        resume_skills = extract_skills(norm_resume)

        req = set(jd["required_skills"])
        pref = set(jd["preferred_skills"])
        have = set(resume_skills)

        matched_req = req & have
        matched_pref = pref & have
        missing_req = sorted(req - have)
        missing_pref = sorted(pref - have)

        # Weighted coverage: a required skill counts ~3x a preferred one.
        w_req, w_pref = 3.0, 1.0
        denom = w_req * len(req) + w_pref * len(pref)
        skill_score = (
            (w_req * len(matched_req) + w_pref * len(matched_pref)) / denom
            if denom else 0.0
        )

        semantic, semantic_scaled = self.semantic_similarity(resume_text, jd_text)

        sections = split_sections(resume_text)
        exp = extract_experience(norm_resume, sections, reference_date)
        exp_fit = _experience_fit(exp["years_experience"], jd["years_required"])

        overall = (WEIGHTS["semantic"] * semantic_scaled
                   + WEIGHTS["skills"] * skill_score
                   + WEIGHTS["experience"] * exp_fit)

        required_coverage = (len(matched_req) / len(req)) if req else 1.0

        result = MatchResult(
            overall_score=round(overall, 4),
            verdict=_verdict(overall, required_coverage),
            semantic_score=round(semantic, 4),
            semantic_percentile=round(semantic_scaled, 4),
            skill_score=round(skill_score, 4),
            required_coverage=round(required_coverage, 4),
            experience_score=round(exp_fit, 4),
            matched_skills=sorted(matched_req | matched_pref),
            missing_required=missing_req,
            missing_preferred=missing_pref,
            extra_skills=sorted(have - req - pref)[:15],
            jd_years_required=jd["years_required"],
            resume_years=exp["years_experience"],
        )
        result.recommendations = self._advise(result)
        return result

    @staticmethod
    def _advise(r: MatchResult) -> List[str]:
        tips = []
        if r.missing_required:
            top = r.missing_required[:5]
            tips.append(
                f"Add evidence for {len(r.missing_required)} required skill(s): "
                f"{', '.join(top)}. If you have used them, name them explicitly "
                f"-- keyword-based screeners cannot infer them.")
        if r.missing_preferred:
            tips.append(f"Optional edge: {', '.join(r.missing_preferred[:4])}.")
        if r.experience_score < 1.0 and r.jd_years_required:
            gap = r.jd_years_required - r.resume_years
            tips.append(
                f"The posting asks for ~{r.jd_years_required:.0f} years; we parsed "
                f"{r.resume_years:.1f}. Close the {gap:.1f}-year gap by listing "
                f"earlier roles with explicit start/end dates.")
        if r.semantic_percentile < 0.50:
            tips.append(
                f"Overall wording sits in the {r.semantic_percentile:.0%} percentile "
                f"against the applicant field. Mirror the job title and the "
                f"language used in the responsibilities section.")
        if not tips:
            tips.append("Strong alignment. Lead the summary with the top 3 "
                        "matched skills so a screener sees them first.")
        return tips

    def rank_candidates(self, resumes: List[str], jd_text: str) -> List[dict]:
        """Score many resumes against one JD. Returns ranked records."""
        out = []
        for i, r in enumerate(resumes):
            m = self.match(r, jd_text)
            out.append({"index": i, "score": m.overall_score,
                        "verdict": m.verdict,
                        "matched": len(m.matched_skills),
                        "missing_required": len(m.missing_required)})
        return sorted(out, key=lambda d: -d["score"])


SAMPLE_JD = """
Senior Data Analyst

We are looking for a Senior Data Analyst with 5+ years of experience.

Requirements:
- Strong SQL and Python
- Experience building ETL pipelines and data warehousing
- Data visualization using Tableau or Power BI
- Solid statistics and A/B testing background
- Excellent communication skills

Preferred:
- Exposure to AWS
- Machine learning familiarity
- Experience with Spark
"""


if __name__ == "__main__":
    import pandas as pd
    from config import CLEAN_PARQUET

    df = pd.read_parquet(CLEAN_PARQUET)
    # Calibrate the semantic component against the full corpus.
    matcher = ResumeJobMatcher(reference_texts=df.raw_text.tolist())

    print("Parsed JD:", parse_job_description(SAMPLE_JD), "\n")

    # Rank a sample of IT + FINANCE resumes against a data-analyst JD.
    pool = df[df.Category.isin(["INFORMATION-TECHNOLOGY", "FINANCE", "CHEF"])]
    pool = pool.groupby("Category").head(15)
    texts = pool.raw_text.tolist()
    cats = pool.Category.tolist()

    ranked = matcher.rank_candidates(texts, SAMPLE_JD)
    print("Top 8 candidates for the Data Analyst JD:")
    for row in ranked[:8]:
        print(f"  {row['score']:.3f}  {row['verdict']:14s} "
              f"[true={cats[row['index']]}] matched={row['matched']}")

    print("\nMean score by true category (sanity check):")
    import collections
    agg = collections.defaultdict(list)
    for row in ranked:
        agg[cats[row["index"]]].append(row["score"])
    for c, v in sorted(agg.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {c:24s} {np.mean(v):.3f}")

    print("\n--- Detailed report for top candidate ---")
    best = matcher.match(texts[ranked[0]["index"]], SAMPLE_JD)
    for k, v in best.to_dict().items():
        print(f"  {k}: {v}")
