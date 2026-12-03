# Resume Analyzer — NLP Project

An end-to-end NLP system that reads a resume and produces three things a
recruiter or job-seeker actually wants: **what role it's for**, **how good
the document is**, and **how well it fits a specific job posting**. Built
on the [LiveCareer resume corpus](data/Resume.csv) — 2,484 resumes labelled
across 24 job categories.

## What it does

```
from predict import ResumeAnalyzer
az = ResumeAnalyzer()
az.analyze(resume_text)                 # category + quality score + parsed profile
az.analyze(resume_text, jd_text)        # ...plus job-fit score and skill gaps
az.screen([r1, r2, r3, ...], jd_text)   # rank a pool of applicants
```

Or run the web app: `python app/app.py` and open http://127.0.0.1:5000

## Pipeline

```
Resume.csv
   │
   ▼
preprocessing.py   dual-track cleaning: aggressive (lemmatised, for ML)
                    + light (cased, for regex extraction)
   │
   ▼
parser.py          sections · education · experience dates · job titles · contact
skills_db.py        144-skill gazetteer, 413 aliases, 14 domain buckets
   │
   ▼
dataset.py          cached feature table (2,481 resumes x 36 columns)
   │
   ├──▶ eda.py        10 figures: class balance, length, top terms, category
   │                  similarity, skill-bucket profile
   │
   ├──▶ train.py       7-model comparison + grid search → TF-IDF + LinearSVC
   ├──▶ evaluate.py     held-out test metrics, confusion matrix, top-k accuracy
   │
   ├──▶ scorer.py       100-point rubric: completeness, contact, skills,
   │                    experience, impact, readability
   └──▶ matcher.py      resume ↔ job description fit, percentile-calibrated
   │
   ▼
predict.py          unified API tying everything together
app/app.py            Flask website: Analyze / Match / Bulk screen (PDF, DOCX, TXT, photo upload)
```

## Results

**Classification** (TF-IDF + LinearSVC, tuned; held-out test set, n=497):

| Metric | Score |
|---|---|
| Accuracy | 71.2% |
| Macro F1 | 0.678 |
| Top-2 accuracy | 85.3% |
| Top-3 accuracy | 91.0% |
| Top-5 accuracy | 95.4% |

Dummy (stratified-random) baseline: 3.9% macro F1. Model comparison across
7 candidates (5-fold CV on train only) put RandomForest and LinearSVC in a
statistical tie (0.622 vs 0.621 macro-F1, ±0.026 std); LinearSVC was kept
for its 4x faster fit time and interpretable coefficients.

**Why 71%, not higher — and why that's the right number to report:**
Top-1 accuracy plateaus around 71%, but top-3 reaches 91% — an 18-point jump
from k=1 to k=3, visible in [`10_topk_accuracy.png`](reports/figures/10_topk_accuracy.png).
That gap is not noise. The single most-confused pair on the test set is
**FINANCE → ACCOUNTANT** (33% of FINANCE resumes predicted as ACCOUNTANT),
and independently, cosine similarity between their TF-IDF centroids is
0.834 — the highest of any category pair in the corpus
([`06_category_similarity.png`](reports/figures/06_category_similarity.png)).
Two unrelated measurements (test-set confusion, training-set centroid
similarity) point at the same pair. The bottleneck is that many resumes
genuinely belong to more than one category and the dataset forces a single
label — not that the model failed to learn the vocabulary. A screening
product built on this should surface the top 2-3 categories, not force one.

Per-class F1 ranges from 0.91 (DESIGNER) down to 0.33 (BPO, n=22 — the
smallest class) and 0.375 (CONSULTANT, n=115 — *not* a sample-size problem;
"consultant" language overlaps with advocate, sales, and business-development
resumes by design).

## Bugs found by validating, not by reading code

Each of these changed a number materially. Listed because the debugging
process is the actual engineering content of this project.

1. **Regex alternation precedence in the skill matcher.**
   `(?<!x)a|b|c(?!y)` only binds the lookaround to the first and last
   alternatives — alternation has the lowest precedence in regex. "Excel"
   matched inside "Excellent", "c" matched inside "background". Fixed by
   wrapping the alternation in a non-capturing group. Also dropped bare
   1-character canonicals ("C", "R"), since they fire on "Plan C" and "R&D"
   regardless of grouping.

2. **Section splitting on bare keywords ate the wrong content.**
   "Training and development" is a common *skill phrase*; "Training" is
   also a section header for Education. Keyword matching let it hijack
   everything after it. The fix: this exporter separates real headings with
   a 2+ space layout gap in the raw text — a signal `normalise()` was
   destroying before segmentation ran. Segmenting on raw text lifted section
   coverage to 99.4% (experience), 97.2% (education), 95.0% (skills).

3. **Phantom experience from resolving "Current" against today's date.**
   Resumes say "Jan 2016 to Current." Resolving that against `datetime.now()`
   added `(today − scrape_date)` years of tenure to every candidate employed
   at scrape time. Year-mention frequency in the corpus collapses after
   2017, pointing to a ~2019 export date; anchoring "Current" there dropped
   median parsed experience from 18.2 to 12.2 years and raised correlation
   with self-stated experience claims from 0.47 to 0.56. Also switched from
   summing date ranges to merging their union, since concurrent roles were
   double-counted.

4. **Degree false positives from case-insensitive short abbreviations.**
   `\bb\.?e\.?\b` (meant to catch "B.E.") matched "I want to **be** a
   leader" as a Bachelor's. `\bm\.?d\.?\b` matched "Based in **MD**" as a
   Doctorate. `\bm\.?s\.?\b` matched "**MS** Office" as a Master's. Fixed
   by splitting degree patterns into full-word case-insensitive matches and
   abbreviation matches that require exact uppercase plus degree context
   (e.g. `BS in Finance`, `B.S.`).

5. **An unvalidated rescale constant made every job match read "weak".**
   The semantic component divided raw TF-IDF cosine by a guessed 0.5.
   Measured against the actual corpus, JD-vs-resume cosine tops out at
   0.211 (p99 = 0.08) — a short JD and a long resume share little
   vocabulary by construction — so even the single best candidate in the
   corpus scored ~0.42 on that component. Replaced with percentile-rank
   calibration against a reference pool, which answers the question a
   recruiter actually has ("how does this candidate compare to the field?")
   and is invariant to the metric's absolute scale.

## Two findings that changed the design, not just the code

**The corpus is fully redacted.** 100% of resumes contain the literal
placeholder `"Company Name"`; only 0.25% retain an email address. The
quality-scoring rubric originally judged every resume on contact
completeness and scored 2% on that component across the board — measuring
the publisher's anonymisation, not the candidate's document. `scorer.py`
now auto-detects redaction markers and renormalises the rubric to 100 over
the remaining components when it fires, so scores stay comparable between
the corpus and a real uploaded resume.

**A weighted blend can hide a disqualifying gap.** Early on, a candidate
missing 8 of 10 required skills still scored "Good match" (0.63) because
high semantic similarity and long tenure outweighed the 0.45-weighted skill
component. No recruiter would call that a good match. `matcher.py` now
gates the human-facing verdict on required-skill coverage — below 50%
coverage the label is capped at "Partial match" regardless of the blended
score — while leaving the numeric score untouched so ranking within a
candidate pool still works correctly.

## Project layout

```
resume-analyzer/
├── data/
│   ├── Resume.csv                 raw corpus
│   └── resumes_clean.parquet      cached cleaned + engineered features
├── models/                        vectorizer, classifier, label encoder,
│                                  category centroids, train/test split
├── reports/
│   ├── figures/                   10 EDA + evaluation plots
│   ├── model_comparison.csv
│   ├── metrics.json
│   ├── test_results.json
│   └── per_class_report.csv
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── skills_db.py
│   ├── parser.py
│   ├── dataset.py
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py
│   ├── scorer.py
│   ├── matcher.py
│   └── predict.py
├── app/
│   ├── app.py
│   ├── templates/index.html
│   └── static/ (style.css, app.js)
└── requirements.txt
```

## Reproducing

```bash
pip install -r requirements.txt
cd src
python dataset.py --force      # clean + parse + feature-engineer (~1 min)
python eda.py                   # figures -> ../reports/figures/
python src/train.py --tune          # model comparison + grid search -> ../models/
python evaluate.py              # held-out metrics -> ../reports/
python predict.py --demo        # smoke test the full pipeline
python ../app/app.py
```

## Honest limitations

- The skill gazetteer is a curated dictionary (144 skills), not a trained
  NER model — recall is bounded by what's in `skills_db.py`. It was chosen
  over supervised NER specifically because the corpus has no token-level
  skill annotations to train one against.
- Experience-date parsing depends on resumes following a "Month Year to
  Month Year" convention; free-text tenure descriptions ("almost a decade
  in retail") are not parsed and fall back to the self-stated-years regex,
  which only fires if the resume states a number explicitly.
- The quality rubric is hand-designed, not learned, because no ground-truth
  "resume quality" label exists in this data — a learned model would be
  fitting noise. This is a deliberate choice, not a shortcut, but it means
  the rubric's weights reflect my judgement about what makes a resume good,
  which reasonable people could argue with.
- `LinearSVC.decision_function` outputs are softmaxed for display but are
  **not calibrated probabilities**. Don't quote them as "73% certain" to an
  end user without running a calibration step (e.g. `CalibratedClassifierCV`)
  first.


## Quick start (website)

**Easiest:** double-click `run.bat` (Windows) or run `./run.sh` (Mac/Linux). It installs everything and starts the site.

**Or by hand:**
```
pip install -r requirements.txt
pip install -r requirements-ocr.txt      # photo reading (optional)
python app/app.py
```
Open http://127.0.0.1:5000 and keep the terminal open while you use it.

**Pages**
* **Upload resume**: upload a PDF, DOCX, TXT or a **photo / screenshot** (or paste text), optionally add a job posting. You get a score, top fixes, skills found and a job-fit check.
* **Build step by step**: no resume yet? Answer simple questions in six steps (goal, about you, education, experience, skills, review). You get a strength score plus a **suitability estimate** for the profession and level you chose.
* **Improve my resume**: rewrites your resume into a clean recruiter-friendly layout (standard headings, stronger wording, filler removed, every change listed, nothing invented). Edit it, re-score it, and download a Word file.
* **Compare candidates**: rank many resumes (or one CSV) against a job description and download the ranking.
* **The model**: accuracy, model comparison, strongest/weakest categories, and a **Retrain the model** button (about 30 seconds).

There is also the original Streamlit app: `streamlit run app/streamlit_app.py`.

## Reading photos and scanned resumes (OCR)

The site picks the best reader it finds, automatically:

1. **Tesseract** (a separate program). It is found even when the installer did not add it to PATH
   (the usual Windows folders are checked). You can also set `TESSERACT_CMD` to its full path.
   * Windows: https://github.com/UB-Mannheim/tesseract/wiki, or run `install_ocr.bat`
   * macOS: `brew install tesseract`   Ubuntu: `sudo apt install tesseract-ocr`
2. **RapidOCR**, which installs with plain pip and needs no other program:
   `pip install rapidocr-onnxruntime` (included in `requirements-ocr.txt`; needs Python 3.12 or older).

If neither is installed the site shows a short notice on the upload pages and everything else
(PDF, DOCX, TXT, pasted text, the step-by-step form) keeps working. Restart the app after installing.
Tips for photos: use a straight, well-lit, sharp picture; a screenshot or PDF export works best.

**If the saved model can't be loaded** (for example after upgrading scikit-learn) the app retrains it
automatically on first use. You can also run it by hand: `python src/retrain.py`.

## Notebook
`notebooks/analysis.ipynb` is the full NLP study (15 sections, 47 code cells): preprocessing, Zipf/Heaps, POS, information extraction with unit tests, TF-IDF/LSA/embeddings, LDA/NMF/K-Means, 7-model comparison, ablations, explainability, calibration, robustness, retrieval metrics, quality-score validation and keyword-gap analysis. Set `RUN_HEAVY = True` in the first cell to recompute the slow experiments.
