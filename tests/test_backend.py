"""
test_backend.py
---------------
Regression tests for the analyser, the field analysis, the web endpoints and the
file readers. Plain Python (no pytest needed).

    python tests/test_backend.py          # all tests
    python tests/test_backend.py --fast   # skip the slower validation check

Needs the models in models/ (run `python src/retrain.py` if they are missing).
Corrections are written to a temporary file, so the real log is never touched.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import textwrap
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

import category_analysis as CA   # noqa: E402

_tmp = Path(tempfile.mkdtemp()) / "corrections.jsonl"
CA.CORRECTIONS_LOG = _tmp        # never touch reports/category_corrections.jsonl

from predict import ResumeAnalyzer          # noqa: E402
from matcher import SAMPLE_JD               # noqa: E402
from extract import ExtractionError, extract_text   # noqa: E402

FAST = "--fast" in sys.argv
RESULTS = []


def test(fn):
    RESULTS.append(fn)
    return fn


def _corpus():
    return pd.read_parquet(ROOT / "data" / "resumes_clean.parquet")


_AZ = None
def az():
    global _AZ
    if _AZ is None:
        _AZ = ResumeAnalyzer()
    return _AZ


# ----------------------------------------------------------------------- labels
@test
def labels_are_readable():
    assert CA.label("HR") == "HR"
    assert CA.label("INFORMATION-TECHNOLOGY") == "Information Technology"
    assert CA.label("PUBLIC-RELATIONS") == "Public Relations"
    assert CA.label("BPO") == "BPO"


# --------------------------------------------------------------------- profiles
@test
def profiles_cover_all_fields():
    prof = az().fields.profiles
    assert len(prof["order"]) == 24 and set(prof["order"]) == set(az().categories)
    for f in prof["order"]:
        p = prof["fields"][f]
        assert len(p["quantiles"]) == 101
        assert p["n"] >= 20
        assert 0 < len(p["expected"]) <= 12
        assert p["years"]["q25"] <= p["years"]["median"] <= p["years"]["q75"]
    # every field should have at least a few distinctive words
    assert sum(1 for f in prof["order"] if len(prof["fields"][f]["terms"]) >= 4) >= 20


@test
def profile_cache_is_rejected_for_a_different_vectoriser():
    class OtherVec:                       # same size, different words: a retrained model
        def get_feature_names_out(self):
            return np.array([f"word{i}" for i in range(30000)])
    assert CA.load_profiles(expected_fields=az().categories, vec=az().vec) is not None
    assert CA.load_profiles(expected_fields=az().categories, vec=OtherVec()) is None


@test
def profile_cache_is_rejected_for_wrong_label_set():
    prof = az().fields.profiles
    assert CA.load_profiles(expected_fields=az().categories) is not None
    assert CA.load_profiles(expected_fields=["ONLY-ONE"]) is None


# ----------------------------------------------------------------- field analysis
@test
def field_analysis_structure_and_bounds():
    fa = az().analyze(_corpus().raw_text.iloc[7])["field_analysis"]
    assert 0 <= fa["score"] <= 100
    assert [c["key"] for c in fa["components"]] == ["skills", "language", "experience"]
    assert sum(c["max"] for c in fa["components"]) == 100
    assert all(c["points"] <= c["max"] + 1e-6 for c in fa["components"])
    assert 1 <= fa["rank"] <= 24 and fa["of"] == 24
    assert len(fa["alternatives"]) == 3
    for ch in fa["changes"]:
        assert ch["priority"] in {"high", "medium", "low"}
        assert ch["action"] and ch["why"]
    assert fa["fit_label"] in {"Strong fit", "Good fit", "Partial fit", "Weak fit"}


@test
def chosen_field_is_respected_and_logged():
    row = _corpus()[_corpus().Category == "HR"].iloc[1]
    res = az().analyze(row.raw_text, target_field="FINANCE")
    cls = res["classification"]
    assert res["field_analysis"]["label"] == "Finance"
    assert res["field_analysis"]["source"] == "chosen"
    assert cls["target"] == "FINANCE" and cls["corrected"] is True
    before = CA.correction_summary()["total"]
    az().correct(cls["detected"], "FINANCE")
    summ = CA.correction_summary()
    assert summ["total"] == before + 1
    assert summ["top"][0]["corrected"] == "Finance"


@test
def unknown_field_is_rejected():
    res = az().analyze(_corpus().raw_text.iloc[0], target_field="NOT-A-FIELD")
    assert "error" in res


@test
def detected_field_note_is_honest():
    # A resume the classifier and fit disagree on should get an explanatory note,
    # and a resume with a good fit should not.
    row = _corpus()[_corpus().Category == "FINANCE"].iloc[2]
    fa = az().analyze(row.raw_text)["field_analysis"]
    if fa["rank"] <= 3:
        assert fa["note"] is None, "no note expected when the detected field ranks in the top 3"
    else:
        assert fa["note"], "a note is expected when the detected field ranks below 3rd"


@test
def short_text_is_rejected():
    assert "error" in az().analyze("too short to analyse")


@test
def field_fit_is_useful_on_held_out_resumes():
    if FAST:
        return
    sp = np.load(ROOT / "models" / "split.npz", allow_pickle=True)
    te = set(sp["X_te"].tolist())
    df = _corpus()
    sample = df[df.clean_text.isin(te)].sample(150, random_state=0)
    hits = 0
    for _, row in sample.iterrows():
        feats = az().fields.features(row.raw_text)
        scores = {f: az().fields._score(f, feats)["score"] for f in az().fields.order}
        top3 = sorted(scores, key=lambda f: -scores[f])[:3]
        hits += row.Category in top3
    rate = hits / len(sample)
    # measured ~78% on the full held-out set; guard against regressions with a margin
    assert rate >= 0.65, f"field-fit top-3 agreement fell to {rate:.1%}"


@test
def classifier_meets_documented_accuracy():
    res = json.loads((ROOT / "reports" / "test_results.json").read_text())
    assert res["accuracy"] >= 0.70


# ------------------------------------------------------------------ file readers
@test
def readers_handle_text_docx_and_rejections():
    import docx
    body = textwrap.dedent("""
        Jane Doe. Accountant with eight years of experience in general ledger, month end close,
        reconciliations, audit support and financial reporting for manufacturing clients across Gujarat.
        Skilled in Tally, Excel, SAP and budgeting, delivering reports on time for management reviews.
    """).strip()
    assert "ledger" in extract_text("cv.txt", body.encode())
    d = docx.Document()
    for line in body.splitlines():
        d.add_paragraph(line)
    buf = io.BytesIO(); d.save(buf)
    assert "ledger" in extract_text("cv.docx", buf.getvalue())
    for bad, data in [("notes.exe", b"x"), ("empty.txt", b"")]:
        try:
            extract_text(bad, data)
            raise AssertionError(f"{bad} should be rejected")
        except ExtractionError:
            pass


@test
def pdf_reader_extracts_text_layer():
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8.5, 11))
    lines = textwrap.wrap("Experienced finance analyst building forecasts, budgets and management reports "
                          "for retail clients across western India with strong Excel and SQL skills " * 3, 95)
    y = 0.95
    for line in lines[:30]:
        fig.text(0.05, y, line, fontsize=8); y -= 0.025
    buf = io.BytesIO(); fig.savefig(buf, format="pdf"); plt.close(fig)
    txt = extract_text("resume.pdf", buf.getvalue())
    assert "forecasts" in txt and "budgets" in txt


# ------------------------------------------------------------------- web endpoints
def _client():
    import app as A
    A.app.config["TESTING"] = True
    return A.app.test_client(), A


@test
def endpoints_categories():
    c, _ = _client()
    r = c.get("/api/categories").get_json()
    assert len(r["fields"]) == 24
    d = c.get("/api/categories/hr").get_json()           # case-insensitive
    assert d["field"] == "HR" and d["expected"]
    assert c.get("/api/categories/NOPE").status_code == 404
    assert c.get("/api/nothing-here").status_code == 404


@test
def endpoints_analyze_paths():
    c, _ = _client()
    txt = _corpus().raw_text.iloc[11]
    r = c.post("/api/analyze", data={"resume_text": txt})
    assert r.status_code == 200
    b = r.get_json()
    assert "field_analysis" in b and "display" in b["classification"]
    r = c.post("/api/analyze", data={"resume_text": txt, "target_field": "CHEF", "jd_text": SAMPLE_JD})
    b = r.get_json()
    assert b["field_analysis"]["label"] == "Chef" and "job_match" in b
    assert b["classification"]["display"]["corrected"] in (True, False)
    assert c.post("/api/analyze", data={"resume_text": txt, "target_field": "??"}).status_code == 400
    assert c.post("/api/analyze", data={}).status_code == 400
    assert c.post("/api/analyze", data={"resume_text": "hi there"}).status_code == 400
    csv = io.BytesIO(b"resume\nsome text here\n")
    r = c.post("/api/analyze", data={"resume_file": (csv, "many.csv")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "CSV" in r.get_json()["error"]


@test
def endpoints_screen_with_mixed_files():
    c, _ = _client()
    df = _corpus()
    files = [(io.BytesIO(df.raw_text.iloc[i].encode()), f"r{i}.txt") for i in range(3)]
    files.append((io.BytesIO(b"x"), "bad.exe"))
    r = c.post("/api/screen", data={"jd_text": SAMPLE_JD, "resume_files": files},
               content_type="multipart/form-data")
    b = r.get_json()
    assert r.status_code == 200 and len(b["results"]) == 3 and len(b["skipped"]) == 1
    scores = [x["match_score"] for x in b["results"]]
    assert scores == sorted(scores, reverse=True)
    assert c.post("/api/screen", data={}).status_code == 400


@test
def endpoints_model_and_training_status():
    c, _ = _client()
    m = c.get("/api/model").get_json()
    assert m["ready"] and m["n_classes"] == 24
    assert {"accuracy", "top3", "comparison", "corrections"} <= set(m)
    s = c.get("/api/train/status").get_json()
    assert s["state"] in {"idle", "running", "done", "error"}


# -------------------------------------------------------------------------- run
def main() -> int:
    failed = 0
    for fn in RESULTS:
        name = fn.__name__
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception:
            failed += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(RESULTS) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
