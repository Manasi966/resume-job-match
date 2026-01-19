import streamlit as st
import pandas as pd
import datetime
import pdfplumber
import plotly.graph_objects as go

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Resume–Job Match Analytics",
    layout="wide"
)

# -------------------------------------------------
# DARK GLASSMORPHIC CSS
# -------------------------------------------------
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
    background: radial-gradient(circle at top, #0f172a, #020617);
    color: #e5e7eb;
}
.header {
    padding: 28px;
    border-radius: 22px;
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.12);
    margin-bottom: 35px;
}
.header-title {
    font-size: 38px;
    font-weight: 700;
}
.header-sub {
    color: #9ca3af;
    font-size: 15px;
}
.glass {
    background: rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 26px;
    border: 1px solid rgba(255,255,255,0.12);
    backdrop-filter: blur(16px);
    margin-bottom: 24px;
}
.pill {
    display: inline-block;
    padding: 8px 16px;
    margin: 6px 6px 0 0;
    border-radius: 999px;
    background: rgba(255,255,255,0.12);
    font-size: 13px;
}
.footer {
    text-align: center;
    font-size: 13px;
    color: #94a3b8;
    margin-top: 50px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
@st.cache_data
def load_data():
    return (
        pd.read_csv("data/resumes.csv"),
        pd.read_csv("data/jobs.csv")
    )

resumes_df, jobs_df = load_data()

# -------------------------------------------------
# UTILS
# -------------------------------------------------
def clean_text(text):
    return text.lower().replace(",", " ")

def similarity(a, b):
    v = TfidfVectorizer()
    t = v.fit_transform([a, b])
    return round(cosine_similarity(t[0], t[1])[0][0] * 100, 2)

def normalize(text):
    return set(s.strip().lower() for s in text.split(","))

def extract_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text()
    return text.lower()

def keyword_set(text):
    return {w for w in text.split() if len(w) > 3}

# -------------------------------------------------
# ATS GAUGE
# -------------------------------------------------
def ats_gauge(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={'suffix': "%"},
        title={'text': "ATS Match Score"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#38bdf8"},
            'steps': [
                {'range': [0, 40], 'color': "#ef4444"},
                {'range': [40, 70], 'color': "#facc15"},
                {'range': [70, 100], 'color': "#22c55e"},
            ]
        }
    ))
    fig.update_layout(height=300, margin=dict(t=40, b=0))
    return fig

# -------------------------------------------------
# SYSTEM HEALTH CHECK (from check.py)
# -------------------------------------------------
def system_check():
    libs = {}
    for lib in ["pandas", "sklearn", "pdfplumber", "plotly"]:
        try:
            __import__(lib)
            libs[lib] = True
        except:
            libs[lib] = False
    return libs

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown("""
<div class="header">
    <div class="header-title">Resume–Job Match Analytics Engine</div>
    <div class="header-sub">
        AI-powered job recommendation, resume intelligence, and ATS scoring
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("Modules")
module = st.sidebar.radio(
    "Select View",
    [
        "Job Recommendation",
        "Skill Analysis",
        "PDF Resume Matching",
        "Project Summary"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader(" System Status")
health = system_check()
for lib, ok in health.items():
    st.sidebar.write(f"{lib}: {'OK' if ok else ' Missing'}")

st.sidebar.caption(
    f"Checked at {datetime.datetime.now().strftime('%H:%M:%S')}"
)

# =================================================
# JOB RECOMMENDATION
# =================================================
if module == "Job Recommendation":

    st.markdown('<div class="glass">', unsafe_allow_html=True)

    resume_id = st.selectbox("Select Resume", resumes_df["resume_id"])
    resume = resumes_df[resumes_df["resume_id"] == resume_id].iloc[0]

    text = clean_text(resume["skills"] + " " + resume["projects"])

    rows = []
    for _, job in jobs_df.iterrows():
        score = similarity(text, clean_text(job["required_skills"]))
        rows.append((job["job_title"], score))

    df = pd.DataFrame(rows, columns=["Job Role", "Match Score (%)"]) \
            .sort_values(by="Match Score (%)", ascending=False).head(5)

    st.subheader("Top Job Recommendations")
    st.dataframe(df, width="stretch")

    st.plotly_chart(
        ats_gauge(df.iloc[0]["Match Score (%)"]),
        width="stretch"
    )

    st.markdown('</div>', unsafe_allow_html=True)

# =================================================
# SKILL ANALYSIS
# =================================================
elif module == "Skill Analysis":

    st.markdown('<div class="glass">', unsafe_allow_html=True)

    r_id = st.selectbox("Resume", resumes_df["resume_id"])
    j_id = st.selectbox("Job", jobs_df["job_id"])

    r = resumes_df[resumes_df["resume_id"] == r_id].iloc[0]
    j = jobs_df[jobs_df["job_id"] == j_id].iloc[0]

    resume_words = keyword_set(r["skills"] + " " + r["projects"])
    job_words = keyword_set(j["required_skills"])

    st.subheader("Matched Skills")
    for s in sorted(resume_words & job_words):
        st.markdown(f"<span class='pill'>{s}</span>", unsafe_allow_html=True)

    st.subheader(" Missing Skills")
    for s in sorted(job_words - resume_words):
        st.markdown(f"<span class='pill'>{s}</span>", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# =================================================
# PDF RESUME MATCHING
# =================================================
elif module == "PDF Resume Matching":

    st.markdown('<div class="glass">', unsafe_allow_html=True)

    pdfs = st.file_uploader(
        "Upload Resume PDF(s)",
        type=["pdf"],
        accept_multiple_files=True
    )

    if pdfs:
        ranking = []

        for pdf in pdfs:
            text = extract_pdf(pdf)

            with st.expander(f" Resume Preview: {pdf.name}"):
                st.text_area("Extracted Text", text[:4000], height=250)

            for _, job in jobs_df.iterrows():
                ranking.append({
                    "Resume": pdf.name,
                    "Job Role": job["job_title"],
                    "ATS Score (%)": similarity(text, clean_text(job["required_skills"]))
                })

        rank_df = pd.DataFrame(ranking) \
                    .sort_values("ATS Score (%)", ascending=False)

        st.subheader("🏆 Resume Ranking")
        st.dataframe(rank_df.head(10), width="stretch")

        st.plotly_chart(
            ats_gauge(rank_df.iloc[0]["ATS Score (%)"]),
            width="stretch"
        )

    st.markdown('</div>', unsafe_allow_html=True)

# =================================================
# PROJECT SUMMARY
# =================================================
else:

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("""
**Resume–Job Match Analytics Engine** is an ATS-style system that evaluates
resume relevance against job descriptions using NLP similarity.

### Features
- ATS score gauge
- Skill gap detection
- PDF resume parsing & preview
- Multi-resume ranking
- Enterprise Streamlit UI
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("""
<div class="footer">
Modern SaaS UI · Glassmorphic Design · ATS-Ready Resume Project
</div>
""", unsafe_allow_html=True)
