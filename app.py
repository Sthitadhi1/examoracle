"""
ExamOracle - Step 4: Web app

Run:  streamlit run app.py
Then open the link it prints (usually http://localhost:8501).
"""

import os
import runpy
from pathlib import Path

import anthropic
import chromadb
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from pdf_text import SUPPORTED_TYPES, list_files
from step1 import DB_DIR, DOCS_DIR, build_index
from step2 import (MAX_DISTANCE, build_prompt, clean_question, detect_marks, generate,
                   retrieve)
from step3 import (PAPERS_DIR, build_question_index, get_question_index,
                   group_topics, past_frequency)

FILE_TYPES = [t.lstrip(".") for t in SUPPORTED_TYPES]  # pdf, png, jpg, jpeg

st.set_page_config(page_title="ExamOracle", page_icon="📚", layout="wide")


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


def notes_collection():
    db = chromadb.PersistentClient(path=str(DB_DIR))
    names = [c.name for c in db.list_collections()]
    return db.get_collection("notes") if "notes" in names else None


def question_index(embedder):
    if "qindex" not in st.session_state:
        st.session_state.qindex = (get_question_index(embedder)
                                   if list_files(PAPERS_DIR) else None)
    return st.session_state.qindex


@st.cache_resource(show_spinner="First launch: creating sample notes and papers...")
def ensure_sample_data():
    """On a fresh install (e.g. the deployed demo) there are no PDFs yet,
    so create the sample DBMS notes and papers and index them."""
    here = Path(__file__).parent
    if not list_files(DOCS_DIR):
        runpy.run_path(str(here / "make_sample_pdf.py"))
    if not list_files(PAPERS_DIR):
        runpy.run_path(str(here / "make_sample_papers.py"))
    if notes_collection() is None:
        build_index(load_embedder())
    return True


def clear_uploads(embedder):
    """Go back to the sample data. Files are moved to a _cleared folder, not deleted,
    so nothing is lost when this runs on your own computer."""
    here = Path(__file__).parent
    for folder in (DOCS_DIR, PAPERS_DIR):
        cleared = folder / "_cleared"
        cleared.mkdir(parents=True, exist_ok=True)
        for f in list_files(folder):
            f.replace(cleared / f.name)
    runpy.run_path(str(here / "make_sample_pdf.py"))
    runpy.run_path(str(here / "make_sample_papers.py"))
    build_index(embedder)
    st.session_state.qindex = build_question_index(embedder)


embedder = load_embedder()
ensure_sample_data()


# ---------- sidebar: files + settings ----------
with st.sidebar:
    st.header("📂 Your material")

    notes = st.file_uploader("Notes / textbook (PDF, scans or photos)", type=FILE_TYPES,
                             accept_multiple_files=True)
    papers = st.file_uploader("Past question papers (year in the file name, e.g. dbms_2021.pdf)",
                              type=FILE_TYPES, accept_multiple_files=True)
    st.caption("Scanned pages and photos are read with OCR, which takes a few seconds per page.")

    if st.button("Save & rebuild index", type="primary", use_container_width=True):
        for files, folder in ((notes, DOCS_DIR), (papers, PAPERS_DIR)):
            folder.mkdir(exist_ok=True)
            for f in files or []:
                (folder / os.path.basename(f.name)).write_bytes(f.getbuffer())
        with st.spinner("Reading (OCR for scanned pages), chunking and embedding..."):
            if list_files(DOCS_DIR):
                build_index(embedder)
            if list_files(PAPERS_DIR):
                st.session_state.qindex = build_question_index(embedder)
        st.success("Index rebuilt")

    st.caption("**Notes:** " + (", ".join(p.name for p in list_files(DOCS_DIR)) or "none"))
    st.caption("**Papers:** " + (", ".join(p.name for p in list_files(PAPERS_DIR)) or "none"))

    with st.popover("🗑️ Clear uploaded files"):
        st.write("Removes every uploaded note and paper and goes back to the sample DBMS data. "
                 "On the live app this affects everyone using it.")
        if st.button("Yes, clear everything", type="primary"):
            with st.spinner("Clearing and rebuilding with the sample data..."):
                clear_uploads(embedder)
            st.rerun()

    st.divider()
    st.header("🔑 AI answers")
    key = st.text_input("Anthropic API key", type="password",
                        value=os.environ.get("ANTHROPIC_API_KEY", ""),
                        help="Kept only in this browser session, never saved. Without a key you "
                             "still get sources and past-paper priority.").strip()


# ---------- main ----------
st.title("📚 ExamOracle")
st.caption("Ask exam questions answered from **your** notes, with page citations "
           "and how often each topic appeared in past papers.")

ask_tab, topics_tab = st.tabs(["✍️ Ask a question", "🔥 Most-asked topics"])

with ask_tab:
    with st.form("ask"):
        question = st.text_input("Exam question",
                                 placeholder="e.g. Explain normalization with example - 10 marks")
        c1, c2 = st.columns([1, 3])
        marks = c1.selectbox("Marks", [2, 5, 10], index=1,
                             help="Detected automatically if your question says '10 marks'.")
        submitted = c2.form_submit_button("Get answer", type="primary")

    if submitted and question.strip():
        col = notes_collection()
        if col is None:
            st.warning("Upload at least one notes PDF in the sidebar, then click **Save & rebuild index**.")
            st.stop()

        if "mark" in question.lower():
            marks = detect_marks(question)
        topic = clean_question(question)

        qindex = question_index(embedder)
        if qindex:
            line, matches = past_frequency(qindex[0], embedder, topic, *qindex[1:])
            level = "HIGH" if "HIGH" in line else "MEDIUM" if "MEDIUM" in line else "LOW"
            {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.info}[level](f"**Past papers:** {line}")
            if matches:
                with st.expander("Matching past questions"):
                    for year, q, how in matches:
                        st.write(f"**{year}** · {q} _({how})_")

        hits = retrieve(col, embedder, topic)
        if hits[0][2] > MAX_DISTANCE:
            st.warning("**Not in your notes.** Nothing in your uploaded notes is about this, "
                       "so ExamOracle won't guess. Upload the right notes and rebuild.")
            st.stop()
        hits = [h for h in hits if h[2] <= MAX_DISTANCE]

        st.subheader(f"Answer ({marks} marks)")
        if not key:
            st.info("Add an Anthropic API key in the sidebar to get a written answer. "
                    "Meanwhile, here are the most relevant parts of your notes.")
        else:
            with st.spinner("Writing your answer..."):
                try:
                    text = generate(anthropic.Anthropic(api_key=key),
                                    build_prompt(question, hits, marks))
                    st.markdown(text)
                except anthropic.AuthenticationError:
                    st.error("Anthropic rejected this API key. Check that it starts with `sk-ant-`, "
                             "was copied completely, and is still active on the API Keys page "
                             "at console.anthropic.com.")
                except anthropic.APIConnectionError:
                    st.error("Network error - check your internet connection.")
                except anthropic.APIStatusError as e:
                    st.error(f"API error {e.status_code}: {e.message}")

        st.subheader("📖 Sources from your notes")
        for doc, meta, dist in hits:
            match = "strong" if dist < 0.5 else "good" if dist < 0.7 else "weak"
            with st.expander(f"{meta['file']} · page {meta['page']} · {match} match (distance {dist:.2f})"):
                st.write(doc)

with topics_tab:
    qindex = question_index(embedder)
    if not qindex:
        st.info("Upload past question papers in the sidebar to see which topics repeat.")
    else:
        _, rows, embeddings, years = qindex
        groups = group_topics(embeddings)
        table = []
        for g in groups:
            g_years = {rows[i]["year"] for i in g["members"]}
            rep = max(g["members"], key=lambda i: float(embeddings[i] @ g["centroid"]
                                                         / (embeddings[i] ** 2).sum() ** 0.5))
            row = {"Topic": rows[rep]["question"], "Years asked": len(g_years)}
            row.update({str(y): "✓" if y in g_years else "" for y in years})
            table.append(row)
        df = pd.DataFrame(table).sort_values("Years asked", ascending=False, kind="stable")

        st.caption(f"{len(rows)} questions from {len(years)} exam years ({years[0]}–{years[-1]}). "
                   "Similar questions are grouped into one topic.")
        st.dataframe(
            df, hide_index=True, use_container_width=True,
            column_config={
                "Topic": st.column_config.TextColumn(width="large"),
                "Years asked": st.column_config.ProgressColumn(
                    format="%d", min_value=0, max_value=len(years)),
            },
        )
