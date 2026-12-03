"""
category_analysis.py
--------------------
Field-by-field (job category) analysis.

Profiles are built once from the labelled resume corpus and cached in models/:

    expected    skills that are common in a field AND over-represented there
                (compared with the whole corpus)
    terms       vocabulary that makes a field's resumes distinctive
    quantiles   how close a typical resume of the field sits to the field's
                centroid; used to turn a raw similarity into a percentile
    years       typical parsed experience (quartiles)
    degree      most common highest degree

Analysing one resume against one field gives a 0-100 fit score from three parts:

    Field vocabulary   70 pts   how close the wording is to typical resumes in the field
    Expected skills    20 pts   share of the field's typical skill set the resume shows
    Experience depth   10 pts   parsed years relative to the field's typical years

The same resume is also scored against every other field, so the analysis can
say which fields it fits better and rank the chosen field among all 24.

Changes are prioritised (high / medium / low) and specific to the field, and
every suggestion that asks the user to add a skill says "if it is true for you".
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime

import numpy as np
from sklearn.preprocessing import normalize

try:
    from .config import PROFILE_PATH, CORRECTIONS_LOG, DOMAIN_STOPWORDS
    from .preprocessing import clean_text, normalise
    from .skills_db import extract_skills
    from .parser import split_sections, extract_experience
    from .scorer import RE_QUANT
except ImportError:
    from config import PROFILE_PATH, CORRECTIONS_LOG, DOMAIN_STOPWORDS
    from preprocessing import clean_text, normalise
    from skills_db import extract_skills
    from parser import split_sections, extract_experience
    from scorer import RE_QUANT


ACRONYMS = {"HR", "BPO", "IT"}
EXPECTED_MIN_PREV = 0.15      # a skill must appear on at least 15% of the field's resumes...
EXPECTED_MIN_LIFT = 1.2       # ...and be at least 1.2x more common there than in the corpus
EXPECTED_MAX = 12
N_TERMS = 12
TERM_MIN_FIELD_DF = 0.10      # a distinctive term must appear in >=10% of the field's resumes...
TERM_MIN_LIFT = 1.8           # ...and be at least 1.8x more common there than in the corpus
JUNK_TERMS = {"like", "marry", "status", "use", "used", "using", "good", "great", "able",
              "high", "make", "made", "take", "took", "provide", "provided", "responsible",
              "various", "strong", "excellent", "day", "time", "good", "work"}
# Weights chosen by tuning on a held-out sample of TRAINING resumes (not the test set).
# Vocabulary closeness is the signal that identifies a field; the skill checklist
# stays in because it produces the most actionable changes.
WEIGHTS = {"skills": 20, "language": 70, "experience": 10}
FIT_LABELS = [(70, "Strong fit"), (50, "Good fit"), (30, "Partial fit"), (0, "Weak fit")]
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


# ----------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------
def label(field: str) -> str:
    """'INFORMATION-TECHNOLOGY' -> 'Information Technology', 'HR' -> 'HR'."""
    words = field.replace("-", " ").split()
    return " ".join(w if w in ACRONYMS else w.capitalize() for w in words)


def fit_label(score: float) -> str:
    for threshold, name in FIT_LABELS:
        if score >= threshold:
            return name
    return FIT_LABELS[-1][1]


# ----------------------------------------------------------------------
# Profiles
# ----------------------------------------------------------------------
def build_profiles(df, vec, centroids) -> dict:
    """Build one profile per field from the cleaned corpus DataFrame.

    `df` needs: Category, norm_text, clean_text, years_experience, n_skills,
    highest_degree.  `vec` is the fitted TF-IDF vectoriser and `centroids` the
    per-field mean TF-IDF vectors saved by train.py / retrain.py.
    """
    fields = sorted(centroids)
    n_total = len(df)
    skill_sets = [set(extract_skills(t)) for t in df["norm_text"]]
    corpus_counts = Counter(s for ss in skill_sets for s in ss)
    X = normalize(vec.transform(df["clean_text"].tolist()))
    Xb = (X > 0).astype(np.float32).tocsr()          # term presence per resume
    corpus_df = np.asarray(Xb.mean(axis=0)).ravel() + 1e-9
    names = vec.get_feature_names_out()
    cats = df["Category"].to_numpy()
    years_all = df["years_experience"].to_numpy().astype(float)
    degrees_all = df["highest_degree"].to_numpy()
    skills_all = df["n_skills"].to_numpy().astype(float)
    cen = {f: np.asarray(centroids[f], dtype=float) for f in fields}

    out = {}
    for f in fields:
        idx = np.flatnonzero(cats == f)
        n = len(idx)
        counts = Counter(s for i in idx for s in skill_sets[i])

        cands = []
        for s, c in counts.items():
            p = c / n
            lift = p / (corpus_counts[s] / n_total)
            if p >= EXPECTED_MIN_PREV and lift >= EXPECTED_MIN_LIFT:
                cands.append((s, p))
        if len(cands) < 4:                       # small fields: fall back to the most common
            cands = [(s, c / n) for s, c in counts.most_common(8)]
        cands.sort(key=lambda kv: -kv[1])
        expected = [{"skill": s, "prevalence": round(float(p), 3)} for s, p in cands[:EXPECTED_MAX]]

        others = [cen[g] for g in fields if g != f]
        diff = cen[f] - np.mean(others, axis=0)
        field_df = np.asarray(Xb[idx].mean(axis=0)).ravel()
        terms = []
        for j in np.argsort(-diff):
            t = str(names[j])
            if diff[j] <= 0 or len(t) < 3 or any(ch.isdigit() for ch in t):
                continue
            if field_df[j] < TERM_MIN_FIELD_DF or field_df[j] / corpus_df[j] < TERM_MIN_LIFT:
                continue
            if any(w in DOMAIN_STOPWORDS or w in JUNK_TERMS for w in t.split()):
                continue
            terms.append(t)
            if len(terms) == N_TERMS:
                break

        c_norm = cen[f] / (np.linalg.norm(cen[f]) or 1.0)
        sims = np.asarray(X[idx] @ c_norm).ravel()
        quant = np.quantile(sims, np.linspace(0, 1, 101))

        yrs = years_all[idx]
        years = {"q25": round(float(np.quantile(yrs, .25)), 1),
                 "median": round(float(np.median(yrs)), 1),
                 "q75": round(float(np.quantile(yrs, .75)), 1)}
        deg = Counter(d for d in degrees_all[idx] if d and d != "None")

        out[f] = {
            "n": int(n),
            "expected": expected,
            "terms": terms,
            "quantiles": [round(float(q), 5) for q in quant],
            "years": years,
            "degree": deg.most_common(1)[0][0] if deg else None,
            "median_skills": round(float(np.median(skills_all[idx])), 1),
        }
    return {"version": 1, "order": fields, "vocab": vocab_fingerprint(vec), "fields": out}


def vocab_fingerprint(vec) -> str:
    """Identifies the vectoriser a profile was built with. The vocabulary size is always
    30,000, so a size check would not catch a retrained model; the words themselves do."""
    return hashlib.sha1("|".join(map(str, vec.get_feature_names_out())).encode()).hexdigest()[:16]


def save_profiles(profiles: dict, path=PROFILE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profiles))


def load_profiles(path=PROFILE_PATH, expected_fields=None, vec=None) -> dict | None:
    """Return cached profiles, or None if missing, unreadable, or built for a different
    label set or vectoriser (so the caller rebuilds them)."""
    if not path.exists():
        return None
    try:
        prof = json.loads(path.read_text())
    except Exception:
        return None
    if expected_fields is not None and set(prof.get("order", [])) != {str(f) for f in expected_fields}:
        return None
    if vec is not None and prof.get("vocab") != vocab_fingerprint(vec):
        return None
    return prof


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
class FieldModel:
    """Scores resumes against every field using a loaded profile set."""

    def __init__(self, vec, centroids: dict, profiles: dict):
        self.vec = vec
        self.profiles = profiles
        self.order = profiles["order"]
        self.index = {f: i for i, f in enumerate(self.order)}
        M = np.vstack([np.asarray(centroids[f], dtype=float) for f in self.order])
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        self.M = M / np.where(norms == 0, 1.0, norms)

    def features(self, text: str, reference_date=None) -> dict:
        cleaned = clean_text(text)
        norm = normalise(text)
        sections = split_sections(text)
        x = normalize(self.vec.transform([cleaned]))
        exp = extract_experience(norm, sections, reference_date)
        return {
            "cleaned": cleaned,
            "norm": norm,
            "sections": sections,
            "skills": set(extract_skills(norm)),
            "years": float(exp["years_experience"]),
            "cos": np.asarray(x @ self.M.T).ravel(),
            "quant_hits": len(RE_QUANT.findall(norm)),
        }

    def _score(self, field: str, feat: dict) -> dict:
        prof = self.profiles["fields"][field]
        exp = prof["expected"]
        total = sum(e["prevalence"] for e in exp) or 1.0
        present = [e for e in exp if e["skill"] in feat["skills"]]
        missing = [e for e in exp if e["skill"] not in feat["skills"]]
        cov = sum(e["prevalence"] for e in present) / total

        q = np.asarray(prof["quantiles"], dtype=float)
        lang = float(np.clip(np.interp(feat["cos"][self.index[field]], q,
                                       np.linspace(0, 1, len(q))), 0, 1))

        med = prof["years"]["median"]
        expo = min(1.0, feat["years"] / (0.5 * med)) if med > 0 else 0.5

        points = {"skills": WEIGHTS["skills"] * cov,
                  "language": WEIGHTS["language"] * lang,
                  "experience": WEIGHTS["experience"] * expo}
        return {"score": round(sum(points.values()), 1), "points": points,
                "present": present, "missing": missing, "lang": lang, "expo": expo}

    def analyze(self, text: str, field: str, reference_date=None, source: str = "detected") -> dict:
        if field not in self.index:
            raise KeyError(f"Unknown job category: {field}")
        feat = self.features(text, reference_date)
        scores = {f: self._score(f, feat) for f in self.order}
        mine = scores[field]
        prof = self.profiles["fields"][field]
        lab = label(field)
        ranked = sorted(self.order, key=lambda f: -scores[f]["score"])
        rank = ranked.index(field) + 1

        alternatives = [{"field": f, "label": label(f), "score": scores[f]["score"],
                         "fit": fit_label(scores[f]["score"])}
                        for f in ranked if f != field][:3]

        padded = f" {feat['cleaned']} "
        vocab_present = [t for t in prof["terms"] if f" {t} " in padded]
        vocab_missing = [t for t in prof["terms"] if f" {t} " not in padded]

        years, med = feat["years"], prof["years"]["median"]
        exp_n = len(prof["expected"])
        n_present = len(mine["present"])

        components = [
            {"key": "skills", "label": "Expected skills", "max": WEIGHTS["skills"],
             "points": round(mine["points"]["skills"], 1),
             "detail": f"{n_present} of {exp_n} skills that most {lab} resumes list"},
            {"key": "language", "label": "Field vocabulary", "max": WEIGHTS["language"],
             "points": round(mine["points"]["language"], 1),
             "detail": f"Wording is closer to typical {lab} resumes than {round(mine['lang'] * 100)}% of them"},
            {"key": "experience", "label": "Experience depth", "max": WEIGHTS["experience"],
             "points": round(mine["points"]["experience"], 1),
             "detail": (f"{years:.1f} years parsed vs about {med:.0f} typical in {lab}"
                        if med > 0 else "Not enough data for this field")},
        ]

        changes = _changes(lab, mine, vocab_missing, mine["lang"], years, med,
                           feat, feat["sections"], mine["score"], alternatives)
        strengths = _strengths(lab, mine, exp_n, mine["lang"], years, med, feat["quant_hits"])

        # When the classifier's field is ranked well below the top fit, say so and name the
        # field the wording fits best. The classifier is usually right, so we don't override it.
        note = None
        if source == "detected" and rank > 3 and alternatives:
            top = alternatives[0]
            if top["score"] >= 30 and top["score"] >= mine["score"] + 10:
                note = (f"Your wording fits {top['label']} more closely than {lab} "
                        f"({top['score']:.0f} vs {mine['score']:.0f}/100). The field we detected is a best guess. "
                        f"If {top['label']} is your target, choose it above.")
            elif top["score"] < 30:
                note = (f"None of our 24 job fields matches this resume well (the closest, {top['label']}, "
                        f"scores {top['score']:.0f}/100). Your work may sit in a field we don't cover, or the "
                        f"resume may be too short or use unusual wording.")

        return {
            "field": field,
            "label": lab,
            "source": source,
            "note": note,
            "score": mine["score"],
            "fit_label": fit_label(mine["score"]),
            "summary": (f"{lab} fit: {mine['score']:.0f}/100 ({fit_label(mine['score']).lower()}). "
                        f"Ranked #{rank} of {len(self.order)} fields for this resume."),
            "components": components,
            "rank": rank,
            "of": len(self.order),
            "expected": [{"skill": e["skill"], "prevalence": e["prevalence"],
                          "present": e["skill"] in feat["skills"]} for e in prof["expected"]],
            "vocabulary": {"present": vocab_present[:8], "missing": vocab_missing[:8]},
            "experience": {"yours": round(years, 1), "typical": med,
                           "q25": prof["years"]["q25"], "q75": prof["years"]["q75"]},
            "typical_degree": prof["degree"],
            "field_size": prof["n"],
            "changes": changes,
            "strengths": strengths,
            "alternatives": alternatives,
        }


def _changes(lab, mine, vocab_missing, lang, years, med, feat, sections, fit, alternatives):
    items = []

    for e in mine["missing"][:4]:
        p = e["prevalence"]
        items.append({
            "priority": "high" if p >= 0.45 else "medium", "area": "Skills",
            "action": f"Add {e['skill']}, if it is true for you. It appears on {round(p * 100)}% of {lab} resumes.",
            "why": "Recruiters and keyword screeners for this field look for it. Show it inside a role "
                   "or project, not only in a list."})

    if vocab_missing and lang < 0.5:
        items.append({
            "priority": "medium", "area": "Language",
            "action": f"Use the words {lab} resumes use, where they describe your work: "
                      f"{', '.join(vocab_missing[:3])}.",
            "why": f"Your wording sits below most {lab} resumes, so a screener may read it as another field."})

    if med > 0:
        if years < 0.5 * med:
            items.append({
                "priority": "high", "area": "Experience",
                "action": f"Show depth in {lab}. We parsed {years:.1f} years; a typical {lab} resume "
                          f"shows about {med:.0f}. Add projects, internships, training or certifications "
                          f"that cover the difference.",
                "why": "Experience length is one of the first things a screener checks. If the parsed "
                       "number looks wrong, check that each role has dates such as 'Jan 2016 to Mar 2019'."})
        elif years < 0.8 * med:
            items.append({
                "priority": "medium", "area": "Experience",
                "action": f"Make your {lab} experience easier to see: list dates for every role and "
                          f"lead with the most relevant ones.",
                "why": f"We parsed {years:.1f} years against about {med:.0f} typical in {lab}."})

    if feat["quant_hits"] < 3:
        items.append({
            "priority": "medium", "area": "Impact",
            "action": "Add numbers to at least three bullets: percentages, volumes, time saved or money.",
            "why": "Measured results are easier to trust than a list of duties."})

    if "summary" not in sections and "highlights" not in sections:
        items.append({
            "priority": "medium", "area": "Structure",
            "action": f"Add a 2-3 line summary at the top that names {lab} and your three strongest skills.",
            "why": "Recruiters read the top of a resume first; a summary shows the field at a glance."})

    if alternatives and fit < 60 and alternatives[0]["score"] >= fit + 10:
        alt = alternatives[0]
        items.append({
            "priority": "high", "area": "Positioning",
            "action": f"Your resume reads more like {alt['label']} ({alt['score']:.0f}/100) than {lab}. "
                      f"If you are targeting {lab}, rewrite the summary and top bullets with {lab} terms.",
            "why": "The resume should make the target field obvious before anything else does."})

    items.sort(key=lambda it: PRIORITY_ORDER[it["priority"]])
    return items[:8]


def _strengths(lab, mine, exp_n, lang, years, med, quant_hits):
    out = []
    if mine["present"]:
        names = [e["skill"] for e in mine["present"][:5]]
        out.append(f"You already show {len(mine['present'])} of the {exp_n} skills {lab} resumes "
                   f"most often list: {', '.join(names)}.")
    if lang >= 0.6:
        out.append(f"Your wording is close to typical {lab} resumes.")
    if med > 0 and years >= med:
        out.append(f"Your experience length matches a typical {lab} candidate.")
    if quant_hits >= 8:
        out.append(f"{quant_hits} quantified results make your claims easier to trust.")
    if not out:
        out.append(f"Nothing stands out yet for {lab}. The changes below are the fastest way to improve the fit.")
    return out


# ----------------------------------------------------------------------
# Category explorer and correction log
# ----------------------------------------------------------------------
def overview(profiles: dict) -> list[dict]:
    rows = []
    for f in profiles["order"]:
        p = profiles["fields"][f]
        rows.append({
            "field": f, "label": label(f), "n": p["n"],
            "median_years": p["years"]["median"],
            "median_skills": p["median_skills"],
            "top_skills": [e["skill"] for e in p["expected"][:4]],
            "terms": p["terms"][:6],
        })
    return sorted(rows, key=lambda r: r["label"])


def detail(profiles: dict, field: str) -> dict | None:
    if field not in profiles["fields"]:
        return None
    p = profiles["fields"][field]
    return {"field": field, "label": label(field), "n": p["n"], "expected": p["expected"],
            "terms": p["terms"], "years": p["years"], "degree": p["degree"],
            "median_skills": p["median_skills"]}


def log_correction(detected: str, corrected: str) -> None:
    """Record a field correction. Only the two field names and a timestamp are stored."""
    CORRECTIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), "detected": detected, "corrected": corrected}
    with CORRECTIONS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def correction_summary(top: int = 5) -> dict:
    if not CORRECTIONS_LOG.exists():
        return {"total": 0, "top": []}
    counts, total = Counter(), 0
    for line in CORRECTIONS_LOG.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        total += 1
        counts[(rec["detected"], rec["corrected"])] += 1
    return {"total": total,
            "top": [{"detected": label(a), "corrected": label(b), "count": c}
                    for (a, b), c in counts.most_common(top)]}
