"""
streamlit_app.py
----------------
Web UI for the resume analyzer.

Run:  streamlit run app/streamlit_app.py

Three tabs:
  Analyze  -- paste one resume, get category + quality score + feedback
  Match    -- resume vs job description, with a gap report
  Screen   -- upload many resumes, rank them against one posting
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matcher import SAMPLE_JD            # noqa: E402
from predict import ResumeAnalyzer       # noqa: E402

st.set_page_config(page_title="Resume Analyzer", page_icon="📄", layout="wide")


@st.cache_resource
def load_analyzer():
    """Cached so model artifacts load once per server process, not per rerun."""
    return ResumeAnalyzer()


def read_upload(f) -> str:
    """Accept .txt / .pdf / .docx / .csv uploads and photos (png/jpg) via the shared reader."""
    from extract import ExtractionError, extract_text
    try:
        if f.name.lower().endswith(".csv"):                      # one resume per row -> join them
            from extract import extract_many
            return "\n\n".join(extract_many(f.name, f.read()))
        return extract_text(f.name, f.read())
    except ExtractionError as e:
        st.error(str(e))
        return ""


# ----------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader("Upload resume", type=["txt", "pdf", "docx", "png", "jpg", "jpeg"],
                              key="a_up")
        text = read_upload(up) if up else ""
        text = st.text_area("…or paste resume text", value=text, height=300,
                            key="a_txt")
        go = st.button("Analyze", type="primary", key="a_go")

    if go and text.strip():
        res = az.analyze(text)
        if "error" in res:
            st.error(res["error"])
        else:
            cl, q, p = res["classification"], res["quality"], res["parsed"]

            with c2:
                st.metric("Predicted category", cl["predicted_category"],
                          f"{cl['confidence']:.0%} confidence")
                st.metric("Quality score", f"{q['total']}/100", q["grade"])
                st.caption("Alternative categories")
                for t in cl["top_k"][1:]:
                    st.write(f"· {t['category']} — {t['score']:.2f}")

            st.subheader("Score breakdown")
            cols = st.columns(len(q["breakdown"]))
            for col, (k, v) in zip(cols, q["breakdown"].items()):
                mx = q["max_points"][k]
                col.markdown(f"**{k.title()}**")
                col.progress(v / mx)
                col.caption(f"{v}/{mx}")

            e = p["experience"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Experience", f"{e['years_experience']} yrs")
            m2.metric("Positions", e["n_positions"])
            m3.metric("Seniority", e["seniority"])
            m4.metric("Education", p["education"]["highest_degree"] or "—")

            st.subheader("Skills detected")
            for bucket, sk in p["skills_by_bucket"].items():
                st.write(f"**{bucket.replace('_', ' ').title()}** — {', '.join(sk)}")

            g1, g2 = st.columns(2)
            with g1:
                st.subheader("Strengths")
                for s in q["strengths"]:
                    st.success(s, icon="✅")
            with g2:
                st.subheader("Issues")
                for s in q["issues"]:
                    st.warning(s, icon="⚠️")
            st.subheader("Suggestions")
            for s in q["suggestions"]:
                st.info(s, icon="💡")

# ----------------------------------------------------------------------
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        r_txt = st.text_area("Resume", height=280, key="m_r")
    with c2:
        jd_txt = st.text_area("Job description", value=SAMPLE_JD, height=280,
                              key="m_jd")

    if st.button("Match", type="primary", key="m_go") and r_txt.strip() and jd_txt.strip():
        res = az.analyze(r_txt, jd_txt)
        if "error" in res:
            st.error(res["error"])
        else:
            m = res["job_match"]
            st.markdown(
                f"<h2 style='color:{score_color(m['overall_score'])}'>"
                f"{m['overall_score']:.0%} — {m['verdict']}</h2>",
                unsafe_allow_html=True)

            a, b, c = st.columns(3)
            a.metric("Required skills covered", f"{m['required_coverage']:.0%}")
            b.metric("Semantic percentile", f"{m['semantic_percentile']:.0%}")
            c.metric("Experience fit", f"{m['experience_score']:.0%}",
                     f"{m['resume_years']} yrs vs {m['jd_years_required']} needed")

            g1, g2 = st.columns(2)
            g1.subheader("Matched")
            for s in m["matched_skills"]:
                g1.success(s, icon="✅")
            g2.subheader("Missing (required)")
            for s in m["missing_required"]:
                g2.error(s, icon="❌")
            if m["missing_preferred"]:
                st.caption("Nice to have: " + ", ".join(m["missing_preferred"]))

            st.subheader("How to close the gap")
            for r in m["recommendations"]:
                st.info(r, icon="💡")

# ----------------------------------------------------------------------
with tab3:
    st.write("Upload a CSV of resumes (one per row) and rank them against a posting.")
    up = st.file_uploader("Resume CSV", type=["csv"], key="s_up")
    jd = st.text_area("Job description", value=SAMPLE_JD, height=200, key="s_jd")
    topn = st.slider("Show top N", 5, 50, 15)

    if st.button("Screen", type="primary", key="s_go") and up is not None:
        df = pd.read_csv(up)
        col = next((c for c in df.columns
                    if "resume" in c.lower() or "text" in c.lower()), df.columns[0])
        resumes = df[col].astype(str).tolist()

        with st.spinner(f"Screening {len(resumes)} resumes…"):
            ranked = az.screen(resumes, jd)

        out = pd.DataFrame(ranked).head(topn)
        out["matched_skills"] = out["matched_skills"].apply(lambda x: ", ".join(x[:6]))
        out["missing_required"] = out["missing_required"].apply(lambda x: ", ".join(x[:6]))
        st.dataframe(out, use_container_width=True)
        st.download_button("Download full ranking (CSV)",
                           pd.DataFrame(ranked).to_csv(index=False),
                           "screening_results.csv", "text/csv")

st.divider()
st.caption("Scores are decision support, not decisions. Keyword-based screening "
           "can miss qualified people who describe their work differently.")
