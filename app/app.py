"""
app.py  --  Resume Analyzer website (Flask)

Run:   python app/app.py        then open http://127.0.0.1:5000
"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from flask import Flask, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from extract import ALLOWED_EXT, ExtractionError, extract_many, extract_text, ocr_status  # noqa: E402
from matcher import SAMPLE_JD                                                  # noqa: E402
from preprocessing import clean_text                                          # noqa: E402
from predict import ResumeAnalyzer                                             # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024      # 15 MB per request

import retrain                                                                  # noqa: E402
import suitability                                                              # noqa: E402
from scorer import score_resume                                                 # noqa: E402
import improver                                                                # noqa: E402

_analyzer = None
_load_lock = threading.Lock()

# ---------------------------------------------------------------- training state
_train = {"state": "idle", "pct": 0, "message": "", "error": None, "started": None}
_train_lock = threading.Lock()


def _set(pct, msg):
    _train.update(pct=pct, message=msg)


def _run_training():
    global _analyzer
    try:
        retrain.train_model(_set)
        _analyzer = None                       # reload the fresh model on next use
        _train.update(state="done")
    except Exception as exc:                   # keep the server alive, tell the user
        app.logger.exception("training failed")
        _train.update(state="error", error=f"{type(exc).__name__}: {exc}")


def start_training() -> bool:
    with _train_lock:
        if _train["state"] == "running":
            return False
        _train.update(state="running", pct=1, message="Starting…", error=None, started=time.time())
        threading.Thread(target=_run_training, daemon=True).start()
        return True


def get_analyzer() -> ResumeAnalyzer:
    """Load the models once. If the saved files are unreadable (for example after a
    scikit-learn upgrade) retrain them automatically, then load again."""
    global _analyzer
    with _load_lock:
        if _analyzer is None:
            try:
                _analyzer = ResumeAnalyzer()
            except Exception as first:
                app.logger.warning("saved model unreadable (%s) -> retraining", first)
                retrain.train_model(_set)
                _analyzer = ResumeAnalyzer()
        return _analyzer


def _resume_from_request() -> str:
    """Uploaded file wins; otherwise use pasted text."""
    f = request.files.get("resume_file")
    if f and f.filename:
        return extract_text(f.filename, f.read())
    return (request.form.get("resume_text") or "").strip()


def _confidence(text: str) -> tuple[str, float | None]:
    """How much to trust the role prediction. Measured on the held-out test set,
    resumes whose top SVM score is >= 0.07 were classified correctly ~90% of the time,
    -0.17..0.07 ~72%, and below -0.17 only ~50%."""
    try:
        az = get_analyzer()
        x = az.vec.transform([clean_text(text)])
        top = float(az.clf.decision_function(x).max())
    except Exception:
        return "medium", None
    return ("high" if top >= 0.07 else "medium" if top >= -0.17 else "low"), round(top, 2)


def _tidy_classification(c: dict, text: str) -> dict:
    """SVM margins are not probabilities, so show each category's share of the
    top-3 plus an honest high / medium / low confidence label."""
    total = sum(t["score"] for t in c["top_k"]) or 1
    shares = [{"category": t["category"].replace("-", " ").title(),
               "share": round(t["score"] / total, 3)} for t in c["top_k"]]
    level, margin = _confidence(text)
    return {"best": shares[0]["category"], "top": shares, "confidence": level, "margin": margin}


@app.get("/")
def index():
    return render_template("index.html", sample_jd=SAMPLE_JD,
                           accept=",".join(sorted(ALLOWED_EXT)))


@app.post("/api/analyze")
def api_analyze():
    try:
        text = _resume_from_request()
        if not text:
            return jsonify(error="Please upload a resume or paste its text."), 400
        jd = (request.form.get("jd_text") or "").strip() or None
        res = get_analyzer().analyze(text, jd)
        if "error" in res:
            return jsonify(error=res["error"]), 400
        res["classification"]["display"] = _tidy_classification(res["classification"], text)
        res["extracted_words"] = len(text.split())
        res["calibrated"] = getattr(get_analyzer().matcher, "_ref", None) is not None
        res["resume_text"] = text
        return jsonify(res)
    except ExtractionError as e:
        return jsonify(error=str(e)), 400
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 500
    except Exception as e:                                   # never leak a traceback
        app.logger.exception("analyze failed")
        return jsonify(error="Something went wrong while analysing this resume. "
                             "Try pasting the text instead."), 500


@app.post("/api/screen")
def api_screen():
    try:
        jd = (request.form.get("jd_text") or "").strip()
        if not jd:
            return jsonify(error="Please add the job description to rank against."), 400
        files = request.files.getlist("resume_files")
        resumes, names, skipped = [], [], []
        for f in files:
            if not f.filename:
                continue
            try:
                for i, t in enumerate(extract_many(f.filename, f.read())):
                    resumes.append(t)
                    names.append(f.filename if i == 0 and not f.filename.lower().endswith(".csv")
                                 else f"{f.filename} #{i + 1}")
            except ExtractionError as e:
                skipped.append({"file": f.filename, "reason": str(e)})
        if not resumes:
            return jsonify(error="No readable resumes found.", skipped=skipped), 400
        if len(resumes) > 200:
            return jsonify(error="Please screen 200 resumes or fewer at a time."), 400

        ranked = get_analyzer().screen(resumes, jd)
        for r in ranked:
            r["name"] = names[r["index"]]
            r["predicted_category"] = r["predicted_category"].replace("-", " ").title()
        return jsonify(results=ranked, skipped=skipped)
    except Exception:
        app.logger.exception("screen failed")
        return jsonify(error="Bulk screening failed. Check your files and try again."), 500


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


@app.get("/api/model")
def api_model():
    import sklearn
    res = _read_json(ROOT / "reports" / "test_results.json") or {}
    meta = _read_json(ROOT / "reports" / "metrics.json") or {}
    clf_file = ROOT / "models" / "resume_classifier.joblib"
    compare = []
    try:
        compare = pd.read_csv(ROOT / "reports" / "model_comparison.csv").round(4).to_dict("records")
    except Exception:
        pass
    per_class = sorted(res.get("per_class_f1", {}).items(), key=lambda kv: kv[1])
    trained = meta.get("trained_at") or (
        datetime.fromtimestamp(clf_file.stat().st_mtime).isoformat(timespec="minutes") if clf_file.exists() else None)
    return jsonify(
        ready=clf_file.exists(),
        accuracy=res.get("accuracy"), macro_f1=res.get("macro_f1"),
        top3=(res.get("top_k") or {}).get("3"),
        n_train=meta.get("n_train"), n_test=meta.get("n_test"), n_classes=meta.get("n_classes"),
        trained_at=trained, sklearn=sklearn.__version__,
        comparison=compare,
        weakest=[{"name": k.replace("-", " ").title(), "f1": v} for k, v in per_class[:5]],
        strongest=[{"name": k.replace("-", " ").title(), "f1": v} for k, v in per_class[::-1][:5]],
    )


@app.post("/api/train")
def api_train():
    started = start_training()
    return jsonify(started=started, **{k: v for k, v in _train.items() if k != "started"})


@app.get("/api/train/status")
def api_train_status():
    out = {k: v for k, v in _train.items() if k != "started"}
    if _train["started"] and _train["state"] == "running":
        out["elapsed"] = round(time.time() - _train["started"])
    return jsonify(out)


# =============================================================== structured profile
import re

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")


def _s(v, n=300) -> str:
    """Clean one text field: strip control chars, cap length."""
    return re.sub(r"[\x00-\x08\x0b-\x1f]", "", str(v or "")).strip()[:n]


def _month(v: str) -> str:
    m = re.match(r"^(\d{4})-(\d{2})$", v or "")
    return f"{_MONTHS[int(m.group(2)) - 1]} {m.group(1)}" if m and 1 <= int(m.group(2)) <= 12 else ""


def compose_resume(d: dict) -> str:
    """Turn the form data into a plain-text resume the NLP pipeline understands."""
    p = d.get("person") or {}
    lines = [_s(p.get("name"), 80)]
    contact = [_s(p.get("email"), 80), _s(p.get("phone"), 30), _s(p.get("city"), 60),
               _s(p.get("linkedin"), 120), _s(p.get("github"), 120)]
    lines.append(" | ".join(c for c in contact if c))
    if _s(p.get("summary"), 900):
        lines += ["", "Summary", _s(p.get("summary"), 900)]

    exp = [e for e in (d.get("experience") or [])[:12] if _s(e.get("title")) and _s(e.get("company"))]
    if exp:
        lines += ["", "Experience"]
        for e in exp:
            start = _month(e.get("start")) or ""
            end = "Present" if e.get("current") else (_month(e.get("end")) or "")
            span = f"{start} - {end}" if start and end else start
            lines.append(", ".join(x for x in [_s(e["title"], 80), _s(e["company"], 80), span] if x))
            for b in _s(e.get("bullets"), 1500).splitlines():
                if b.strip():
                    lines.append("- " + b.strip().lstrip("-•* ").strip())

    edu = [e for e in (d.get("education") or [])[:8] if _s(e.get("degree")) or _s(e.get("institution"))]
    if edu:
        lines += ["", "Education"]
        for e in edu:
            deg = _s(e.get("degree"), 60) + (f" in {_s(e.get('field'), 60)}" if _s(e.get("field")) else "")
            lines.append(", ".join(x for x in [deg, _s(e.get("institution"), 100), _s(e.get("year"), 8),
                                               (f"CGPA/Grade {_s(e.get('grade'), 12)}" if _s(e.get("grade")) else "")] if x))

    skills = [x for x in (_s(k, 40) for k in (d.get("skills") or [])[:60]) if x]
    if skills:
        lines += ["", "Skills", ", ".join(skills)]
    certs = [c for c in (_s(x, 120) for x in _s(d.get("certifications"), 1500).splitlines()) if c]
    if certs:
        lines += ["", "Certifications"] + certs[:10]
    projs = [c for c in (_s(x, 250) for x in _s(d.get("projects"), 2500).splitlines()) if c]
    if projs:
        lines += ["", "Projects"] + ["- " + c for c in projs[:8]]
    return "\n".join(lines)


@app.get("/api/professions")
def api_professions():
    az = get_analyzer()
    return jsonify(professions=[{"code": c, "name": suitability.pretty(c)} for c in az.le.classes_],
                   levels=[{"code": k, "label": v[1]} for k, v in suitability.LEVELS.items()])


@app.get("/api/suggest-skills/<code>")
def api_suggest_skills(code):
    return jsonify(skills=list(suitability.suggested_skills(code)))


@app.post("/api/build")
def api_build():
    try:
        d = request.get_json(silent=True) or {}
        t = d.get("target") or {}
        person = d.get("person") or {}
        if not _s(person.get("name")):
            return jsonify(error="Please add your name."), 400
        if not _EMAIL.match(_s(person.get("email"), 80)):
            return jsonify(error="That email address doesn't look right."), 400
        text = compose_resume(d)
        if len(text.split()) < 25:
            return jsonify(error="There isn't enough detail yet. Add your education, experience and skills."), 400

        jd = _s(t.get("jd"), 8000) or None
        az = get_analyzer()
        res = az.analyze(text, jd, skip_length=True)
        if "error" in res:
            return jsonify(error=res["error"]), 400
        res["classification"]["display"] = _tidy_classification(res["classification"], text)
        res["extracted_words"] = len(text.split())
        res["calibrated"] = getattr(az.matcher, "_ref", None) is not None
        prof = _s(t.get("profession"), 60)
        if prof:
            years = float(res["parsed"]["experience"].get("years_experience") or 0)
            res["suitability"] = suitability.assess(az, text, years, prof, _s(t.get("level"), 12))
            res["suitability"]["title"] = _s(t.get("title"), 80)
        return jsonify(res)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception:
        app.logger.exception("build failed")
        return jsonify(error="Something went wrong while analysing your details. Please try again."), 500


# =============================================================== improve my resume
def _clean_draft(d: dict) -> dict:
    d = d or {}
    skills = d.get("skills") or []
    if isinstance(skills, str):
        skills = re.split(r"[,\n]", skills)
    return {
        "name": _s(d.get("name"), 80), "email": _s(d.get("email"), 80), "phone": _s(d.get("phone"), 30),
        "city": _s(d.get("city"), 60), "linkedin": _s(d.get("linkedin"), 120), "github": _s(d.get("github"), 120),
        "summary": _s(d.get("summary"), 1200), "skills": [x for x in (_s(k, 40) for k in skills[:60]) if x],
        "experience": _s(d.get("experience"), 12000), "education": _s(d.get("education"), 3000),
        "extras": _s(d.get("extras"), 5000),
    }


def _score_view(sc: dict) -> dict:
    return {"total": sc["total"], "grade": sc["grade"], "breakdown": sc["breakdown"], "max_points": sc["max_points"],
            "strengths": sc["strengths"], "issues": sc["issues"], "suggestions": sc["suggestions"]}


@app.post("/api/improve")
def api_improve():
    try:
        text = _s((request.get_json(silent=True) or {}).get("text"), 60000)
        if len(text.split()) < 15:
            return jsonify(error="There isn't enough text to improve yet."), 400
        r = improver.improve(text)
        r["before"] = _score_view(score_resume(text).to_dict())
        after = improver.rescore(r["draft"])
        r["after"] = _score_view(after["score"])
        r["resume_text"] = after["resume_text"]
        return jsonify(r)
    except Exception:
        app.logger.exception("improve failed")
        return jsonify(error="Couldn't improve this resume automatically. Try the step-by-step builder instead."), 500


@app.post("/api/improve/rescore")
def api_improve_rescore():
    try:
        d = _clean_draft((request.get_json(silent=True) or {}).get("draft"))
        r = improver.rescore(d)
        return jsonify(after=_score_view(r["score"]), resume_text=r["resume_text"])
    except Exception:
        app.logger.exception("rescore failed")
        return jsonify(error="Couldn't re-score your edits."), 500


@app.post("/api/improve/docx")
def api_improve_docx():
    try:
        d = _clean_draft((request.get_json(silent=True) or {}).get("draft"))
        data = improver.to_docx(d)
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", d.get("name") or "resume").strip("_") or "resume"
        return send_file(io.BytesIO(data), as_attachment=True, download_name=f"{name}_improved.docx",
                         mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    except Exception:
        app.logger.exception("docx failed")
        return jsonify(error="Couldn't create the Word file."), 500


# =============================================================== health + improver
@app.get("/api/health")
def api_health():
    """Lets the page tell the user up front whether photo upload will work."""
    return jsonify(ocr=ocr_status(), model_ready=(ROOT / "models" / "resume_classifier.joblib").exists())


@app.post("/api/extract")
def api_extract():
    """Read an uploaded file (PDF / DOCX / TXT / photo) and return its text, so the
    Improve page can show it for checking and editing before rewriting."""
    try:
        f = request.files.get("resume_file")
        if not f or not f.filename:
            return jsonify(error="Please choose a file."), 400
        text = extract_text(f.filename, f.read())
        return jsonify(text=text, words=len(text.split()))
    except ExtractionError as e:
        return jsonify(error=str(e)), 400
    except Exception:
        app.logger.exception("extract failed")
        return jsonify(error="That file could not be read. Try pasting the text instead."), 500


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="That upload is too large (limit 15 MB)."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
