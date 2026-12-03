"""
predict.py
----------
The public API of the project. Everything a caller needs, in one object.

    from predict import ResumeAnalyzer
    az = ResumeAnalyzer()
    az.analyze(resume_text)                  # parse + classify + score
    az.analyze(resume_text, jd_text)         # ... plus JD match
    az.screen([r1, r2, r3], jd_text)         # rank a pool of applicants

Loads model artifacts lazily and once, so a web app can hold a single
instance across requests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

try:
    from .config import (CLASSIFIER_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH,
                         CATEGORY_CENTROIDS_PATH, CLEAN_PARQUET)
    from .preprocessing import clean_text, normalise
    from .parser import parse_resume
    from .scorer import score_resume
    from .matcher import ResumeJobMatcher, parse_job_description
except ImportError:
    from config import (CLASSIFIER_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH,
                        CATEGORY_CENTROIDS_PATH, CLEAN_PARQUET)
    from preprocessing import clean_text, normalise
    from parser import parse_resume
    from scorer import score_resume
    from matcher import ResumeJobMatcher, parse_job_description


class ResumeAnalyzer:
    """One-stop resume intelligence: parse, classify, score, match."""

    def __init__(self, calibrate_matcher: bool = True):
        missing = [p for p in (CLASSIFIER_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH)
                   if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                "Model artifacts not found. Run `python train.py` first.\n"
                f"Missing: {[str(m) for m in missing]}")

        self.clf = joblib.load(CLASSIFIER_PATH)
        self.vec = joblib.load(VECTORIZER_PATH)
        self.le = joblib.load(LABEL_ENCODER_PATH)
        self.centroids = (joblib.load(CATEGORY_CENTROIDS_PATH)
                          if Path(CATEGORY_CENTROIDS_PATH).exists() else None)

        ref = None
        if calibrate_matcher and Path(CLEAN_PARQUET).exists():
            try:
                import pandas as pd
                ref = pd.read_parquet(CLEAN_PARQUET).raw_text.tolist()
            except Exception as exc:   # missing pyarrow etc. -> run uncalibrated
                print(f"[warn] matcher calibration skipped: {exc}")
                ref = None
        self.matcher = ResumeJobMatcher(vectorizer=self.vec, reference_texts=ref)

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    def _scores(self, X):
        if hasattr(self.clf, "predict_proba"):
            return self.clf.predict_proba(X)
        s = self.clf.decision_function(X)
        # Softmax the SVM margins so they read as comparable confidences.
        # NOTE: these are NOT calibrated probabilities -- they rank correctly
        # but should not be quoted as "73% certain" to a user.
        e = np.exp(s - s.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def classify(self, text: str, top_k: int = 3) -> Dict:
        X = self.vec.transform([clean_text(text)])
        probs = self._scores(X)[0]
        order = np.argsort(probs)[::-1][:top_k]
        return {
            "predicted_category": self.le.classes_[order[0]],
            "confidence": round(float(probs[order[0]]), 4),
            "top_k": [
                {"category": self.le.classes_[i], "score": round(float(probs[i]), 4)}
                for i in order
            ],
            "score_type": ("probability" if hasattr(self.clf, "predict_proba")
                           else "softmaxed margin (uncalibrated)"),
        }

    # ------------------------------------------------------------------
    # Full analysis
    # ------------------------------------------------------------------
    def analyze(self, resume_text: str, jd_text: str | None = None,
                reference_date=None, skip_length: bool = False) -> Dict:
        if not resume_text or len(resume_text.split()) < 20:
            return {"error": "Resume text too short to analyse (min 20 words)."}

        parsed = parse_resume(resume_text, reference_date=reference_date)
        parsed.pop("sections", None)          # keep the payload small

        out = {
            "classification": self.classify(resume_text),
            "quality": score_resume(resume_text, reference_date, skip_length=skip_length).to_dict(),
            "parsed": parsed,
        }
        if jd_text:
            out["job_match"] = self.matcher.match(
                resume_text, jd_text, reference_date).to_dict()
            out["job_description"] = parse_job_description(jd_text)
        return out

    # ------------------------------------------------------------------
    # Bulk screening
    # ------------------------------------------------------------------
    def screen(self, resumes: List[str], jd_text: str,
               reference_date=None) -> List[Dict]:
        """Rank a pool of applicants against one posting."""
        rows = []
        for i, r in enumerate(resumes):
            m = self.matcher.match(r, jd_text, reference_date)
            q = score_resume(r, reference_date)
            rows.append({
                "index": i,
                "match_score": m.overall_score,
                "verdict": m.verdict,
                "required_coverage": m.required_coverage,
                "quality_score": q.total,
                "predicted_category": self.classify(r, top_k=1)["predicted_category"],
                "years_experience": m.resume_years,
                "matched_skills": m.matched_skills,
                "missing_required": m.missing_required,
            })
        return sorted(rows, key=lambda d: -d["match_score"])

    def report(self, resume_text: str, jd_text: str | None = None) -> str:
        """Human-readable text report -- what the CLI prints."""
        a = self.analyze(resume_text, jd_text)
        if "error" in a:
            return a["error"]

        c, q, p = a["classification"], a["quality"], a["parsed"]
        L = []
        L.append("=" * 60)
        L.append("RESUME ANALYSIS REPORT")
        L.append("=" * 60)
        L.append(f"\nPredicted role category : {c['predicted_category']} "
                 f"({c['confidence']:.1%})")
        L.append("Alternatives            : " + ", ".join(
            f"{t['category']} ({t['score']:.2f})" for t in c["top_k"][1:]))

        L.append(f"\nQUALITY SCORE : {q['total']}/100  [{q['grade']}]")
        for k, v in q["breakdown"].items():
            mx = q["max_points"][k]
            bar = "#" * int(20 * v / mx)
            L.append(f"  {k:14s} {v:5.1f}/{mx:<3d} |{bar:<20}|")

        e = p["experience"]
        L.append(f"\nPROFILE")
        L.append(f"  Experience : {e['years_experience']} yrs "
                 f"across {e['n_positions']} role(s) -> {e['seniority']}")
        L.append(f"  Education  : {p['education']['highest_degree'] or 'not detected'}")
        L.append(f"  Skills     : {p['n_skills']} detected")
        for bucket, sk in list(p["skills_by_bucket"].items())[:6]:
            L.append(f"    {bucket:14s} {', '.join(sk[:6])}")

        if q["strengths"]:
            L.append("\nSTRENGTHS")
            L += [f"  + {s}" for s in q["strengths"]]
        if q["issues"]:
            L.append("\nISSUES")
            L += [f"  - {s}" for s in q["issues"]]
        if q["suggestions"]:
            L.append("\nSUGGESTIONS")
            L += [f"  > {s}" for s in q["suggestions"]]

        if "job_match" in a:
            m = a["job_match"]
            L.append("\n" + "=" * 60)
            L.append(f"JOB MATCH : {m['overall_score']:.2%}  [{m['verdict']}]")
            L.append("=" * 60)
            L.append(f"  Required-skill coverage : {m['required_coverage']:.0%}")
            L.append(f"  Semantic percentile     : {m['semantic_percentile']:.0%} of field")
            L.append(f"  Experience fit          : {m['experience_score']:.0%} "
                     f"({m['resume_years']} yrs vs {m['jd_years_required']} required)")
            L.append(f"  Matched  : {', '.join(m['matched_skills']) or 'none'}")
            L.append(f"  Missing  : {', '.join(m['missing_required']) or 'none'}")
            L.append("\n  RECOMMENDATIONS")
            L += [f"   > {r}" for r in m["recommendations"]]
        return "\n".join(L)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Analyse a resume.")
    ap.add_argument("--resume", type=str, help="path to a resume .txt file")
    ap.add_argument("--jd", type=str, help="path to a job description .txt file")
    ap.add_argument("--demo", action="store_true", help="run on a corpus sample")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = ap.parse_args()

    az = ResumeAnalyzer()

    if args.demo or not args.resume:
        import pandas as pd
        from matcher import SAMPLE_JD
        from config import CORPUS_SNAPSHOT_DATE
        df = pd.read_parquet(CLEAN_PARQUET)
        row = df[df.Category == "INFORMATION-TECHNOLOGY"].iloc[3]
        print(f"[demo] true category = {row.Category}\n")
        print(az.report(row.raw_text, SAMPLE_JD))
    else:
        resume = Path(args.resume).read_text()
        jd = Path(args.jd).read_text() if args.jd else None
        if args.json:
            print(json.dumps(az.analyze(resume, jd), indent=2, default=str))
        else:
            print(az.report(resume, jd))
