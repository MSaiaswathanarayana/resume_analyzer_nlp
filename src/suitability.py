"""
suitability.py
--------------
"How suitable is this profile for the profession and level the person is aiming at?"

Three transparent signals, blended into one estimate:

  model fit       (50%)  how strongly the trained classifier associates this text with the
                         chosen profession (rank among 24 + raw SVM score)
  vocabulary fit  (30%)  share of the profession's characteristic terms the profile uses,
                         compared with a typical resume of the same length in that profession
  experience fit  (20%)  years of experience vs what the chosen level normally needs

Validated on held-out resumes: the true profession scores higher than a wrong one in
~97% of cases (~92% when the text is cut to 150 words).
It is an ESTIMATE meant to guide edits, not a hiring decision.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, List

import numpy as np

try:
    from .config import CLASSIFIER_PATH, CLEAN_PARQUET
    from .preprocessing import clean_text
except ImportError:
    from config import CLASSIFIER_PATH, CLEAN_PARQUET
    from preprocessing import clean_text

LEVELS: Dict[str, tuple] = {
    "Entry":  (0, "Fresher / Entry level (0–2 yrs)"),
    "Junior": (1, "Junior (1–3 yrs)"),
    "Mid":    (3, "Mid level (3–6 yrs)"),
    "Senior": (6, "Senior (6–10 yrs)"),
    "Lead":   (8, "Lead / Manager (8+ yrs)"),
}
RANK_SCORE = [1.0, 0.85, 0.7, 0.55, 0.45]


def pretty(code: str) -> str:
    small = {"hr": "HR", "bpo": "BPO", "it": "IT"}
    return " ".join(small.get(w, w.capitalize()) for w in code.replace("-", " ").lower().split())


def estimated_level(years: float) -> str:
    return ("Entry" if years < 1 else "Junior" if years < 3 else "Mid" if years < 6
            else "Senior" if years < 10 else "Lead")


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _model_stamp() -> int:
    return int(CLASSIFIER_PATH.stat().st_mtime) if CLASSIFIER_PATH.exists() else 0


_typical_cache: Dict[tuple, float] = {}


def _typical_coverage(analyzer, code: str, top_idx: np.ndarray, weights: np.ndarray, n_tokens: int) -> float:
    """Average vocabulary coverage of real resumes in this category (training split),
    measured on texts cut to the same length as the profile being assessed."""
    bucket = int(min(max(n_tokens, 60), 600) // 40 * 40)
    key = (_model_stamp(), code, bucket)
    if key in _typical_cache:
        return _typical_cache[key]
    val = 0.35
    try:
        split = np.load(CLASSIFIER_PATH.parent / "split.npz", allow_pickle=True)
        ci = list(analyzer.le.classes_).index(code)
        docs = [" ".join(d.split()[:bucket]) for d in split["X_tr"][split["y_tr"] == ci]]
        if len(docs):
            M = analyzer.vec.transform(docs)[:, top_idx]
            cov = ((M > 0).astype(float) @ weights) / weights.sum()
            val = float(np.clip(np.mean(cov), 0.1, 0.9))
    except Exception:
        pass
    _typical_cache[key] = val
    return val


def assess(analyzer, text: str, years: float, profession: str, level: str) -> dict:
    classes = list(analyzer.le.classes_)
    if profession not in classes:
        raise ValueError("Unknown profession")
    level = level if level in LEVELS else "Mid"

    x = analyzer.vec.transform([clean_text(text)])
    if hasattr(analyzer.clf, "decision_function"):
        s = np.asarray(analyzer.clf.decision_function(x))[0]
    else:
        s = np.log(np.asarray(analyzer.clf.predict_proba(x))[0] + 1e-6)

    order = list(np.argsort(-s))
    t = classes.index(profession)
    rank = order.index(t) + 1
    rank_score = RANK_SCORE[rank - 1] if rank <= len(RANK_SCORE) else max(0.1, 0.4 - 0.03 * (rank - 5))
    model_fit = float(np.clip(0.5 * rank_score + 0.5 * _sigmoid(4 * (s[t] + 0.1)), 0, 1))

    top5 = order[:5]
    if t not in top5:
        top5 = top5[:4] + [t]
    ex = np.exp(3 * (s[top5] - s[top5].max()))
    shares = ex / ex.sum()
    ranking = [{"name": pretty(classes[i]), "share": round(float(sh), 3), "is_target": bool(i == t)}
               for i, sh in zip(top5, shares)]

    vocab_present: List[str] = []
    vocab_missing: List[str] = []
    coverage, typical, vocab_fit = 0.0, 0.0, model_fit
    cents = getattr(analyzer, "centroids", None)
    if cents and profession in cents:
        c = np.asarray(cents[profession])
        top_idx = np.argsort(c)[::-1][:60]
        w = c[top_idx]
        names = analyzer.vec.get_feature_names_out()
        have = np.asarray((x[:, top_idx] > 0).todense()).ravel()
        coverage = float((have * w).sum() / w.sum())
        typical = _typical_coverage(analyzer, profession, top_idx, w, len(clean_text(text).split()))
        vocab_fit = float(min(1.0, coverage / typical))
        vocab_present = [names[i] for i, h in zip(top_idx, have) if h and " " not in names[i]][:12]
        vocab_missing = [names[i] for i, h in zip(top_idx, have) if not h and " " not in names[i] and len(names[i]) > 2][:12]

    need = LEVELS[level][0]
    exp_fit = 1.0 if need == 0 or years >= need else float(max(0.0, years / need))
    suit = 0.5 * model_fit + 0.3 * vocab_fit + 0.2 * exp_fit
    verdict = ("Strong fit" if suit >= 0.75 else "Good fit" if suit >= 0.55
               else "Possible fit, with gaps" if suit >= 0.4 else "Weak fit right now")
    return {
        "profession": pretty(profession), "level": level, "level_label": LEVELS[level][1],
        "rank": int(rank), "n_professions": len(classes), "ranking": ranking,
        "model_fit": round(model_fit, 3), "vocab_fit": round(vocab_fit, 3), "exp_fit": round(exp_fit, 3),
        "suitability": round(float(suit), 3), "verdict": verdict,
        "vocab_coverage": round(coverage, 3), "vocab_typical": round(typical, 3),
        "vocab_present": vocab_present, "vocab_missing": vocab_missing,
        "years": round(float(years), 1), "years_needed": need,
        "years_gap": round(max(0.0, need - years), 1), "est_level": estimated_level(years),
    }


@lru_cache(maxsize=64)
def suggested_skills(code: str, n: int = 16) -> tuple:
    """Skills most often listed by resumes of this profession in the dataset."""
    try:
        import pandas as pd
        from collections import Counter
        df = pd.read_parquet(CLEAN_PARQUET, columns=["Category", "top_skills"])
        sub = df[df.Category == code].top_skills.fillna("")
        cnt = Counter(s for row in sub for s in row.split(", ") if s)
        return tuple(s for s, _ in cnt.most_common(n))
    except Exception:
        return ()
