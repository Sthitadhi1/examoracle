"""
ExamOracle - Step 3: Past-paper intelligence

What this script does:
  1. EXTRACT  every question (and sub-part like (a), (b)) from the PDFs in papers/
  2. EMBED    each question and store it with its year in a second collection
  3. MATCH    a new question against past questions BY MEANING
              ("Explain 3NF and BCNF" ~ "Normalize a table up to 3NF")
  4. RANK     topics by how many years they appeared in -> exam priority

Name paper files with the year in them, e.g. dbms_2021.pdf.
Scanned PDFs and photos (dbms_2021.jpg) are read with OCR.

Run:
  python step3.py                              -> topic report: most-asked topics first
  python step3.py "Explain ACID properties"    -> how often was this asked?
"""

import re
import sys
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

from pdf_text import list_files, page_texts
from step1 import DB_DIR

PAPERS_DIR = Path(__file__).parent / "papers"

SAME_QUESTION_DISTANCE = 0.40   # cosine distance below this = "the same question, reworded"
TOPIC_SIMILARITY = 0.55         # cosine similarity needed to join a topic group in the report

# A new question starts a line:  Q1.  Q.2)  3:  27.  28.a.i.   (but not 2.5)
QUESTION_START = re.compile(r"^(?:Q\s*\.?\s*)?\d{1,2}\s*[\.\):](?!\d)\s*", re.I)
# A sub-part starts a line:  a.i.  b.  ii.   (also after the question number: "27. a.i. ...")
SUB_LINE = re.compile(r"^(?:[a-h]\s*\.\s*(?:(?:i{1,3}|iv|vi{0,3})\s*\.\s*)?|(?:i{1,3}|iv|vi{0,3})\s*\.)\s+")
# A sub-part inside a line:  (a) (b) (ii)
SUB_PART = re.compile(r"\((?:[a-h]|i{1,3}|iv|v)\)\s")
# Lines that are layout, not question text
NOISE_LINE = re.compile(
    r"^(?:part\s*[-–−]|answer\s+(?:all|any)|marks\s+bl|\(?or\)?$|[*\s]+$|page\s+\d+\s+of"
    r"|reg\.?\s*no|[\dε\s]+$|\w*\d\w*$)", re.I)
MCQ_OPTIONS = re.compile(r"\(A\).*\(B\)", re.S)   # objective questions: skipped, they are not written answers


def extract_questions(text: str):
    """Split an exam paper's text into individual written questions and their sub-parts.

    Works line by line. Text before the first question on a page (headers, instructions)
    is ignored; PAGE_BREAK ("\\f") starts a new page.
    """
    parts, current = [], None
    for page in text.split("\f"):
        current = None                                   # header text on a new page is skipped
        for line in page.splitlines():
            line = line.strip()
            if not line or NOISE_LINE.match(line):
                continue
            if QUESTION_START.match(line):
                line = SUB_LINE.sub("", QUESTION_START.sub("", line))
                current = [line]
                parts.append(current)
            elif current is not None and SUB_LINE.match(line):
                current = [SUB_LINE.sub("", line)]
                parts.append(current)
            elif current is not None:
                current.append(line)

    questions = []
    for part in parts:
        text = " ".join(" ".join(part).split())
        if MCQ_OPTIONS.search(text):
            continue
        for piece in SUB_PART.split(text):
            piece = piece.strip(" .;")
            if len(piece.split()) >= 3:                  # skip fragments like "OR"
                questions.append(piece)
    return questions


def load_papers():
    rows = []
    for pdf in list_files(PAPERS_DIR):
        year = re.search(r"(19|20)\d{2}", pdf.stem)
        if not year:
            print(f"Skipping {pdf.name}: put the year in the file name, e.g. dbms_2021.pdf")
            continue
        text = "\f".join(page_texts(pdf))
        for q in extract_questions(text):
            rows.append({"question": q, "year": int(year.group()), "file": pdf.name})
    return rows


def build_question_index(embedder):
    rows = load_papers()
    if not rows:
        sys.exit(f"No questions found. Put past papers (PDF, year in the name) in: {PAPERS_DIR}")
    years = sorted({r["year"] for r in rows})
    print(f"Extracted {len(rows)} questions from {len({r['file'] for r in rows})} papers, "
          f"{len(years)} exam years ({years[0]}-{years[-1]})")

    embeddings = embedder.encode([r["question"] for r in rows])
    db = chromadb.PersistentClient(path=str(DB_DIR))
    if "questions" in [c.name for c in db.list_collections()]:
        db.delete_collection("questions")
    col = db.create_collection("questions", metadata={"hnsw:space": "cosine"})
    col.add(ids=[str(i) for i in range(len(rows))],
            documents=[r["question"] for r in rows],
            embeddings=embeddings.tolist(),
            metadatas=[{"year": r["year"], "file": r["file"]} for r in rows])
    return col, rows, embeddings, years


def get_question_index(embedder):
    """Reuse the past-paper index if it exists; otherwise build it.
    Returns (collection, rows, embeddings, years)."""
    db = chromadb.PersistentClient(path=str(DB_DIR))
    if "questions" not in [c.name for c in db.list_collections()]:
        return build_question_index(embedder)
    col = db.get_collection("questions")
    data = col.get(include=["documents", "metadatas", "embeddings"])
    order = sorted(range(len(data["ids"])), key=lambda i: int(data["ids"][i]))
    rows = [{"question": data["documents"][i], **data["metadatas"][i]} for i in order]
    embeddings = np.array([data["embeddings"][i] for i in order])
    years = sorted({r["year"] for r in rows})
    return col, rows, embeddings, years


def past_frequency(col, embedder, question: str, rows, embeddings, years):
    """How often was this question asked? Returns (summary line, matching past questions).

    Two stages, because embeddings alone miss some rewordings
    (the model doesn't know "atomicity, consistency..." = "ACID"):
      1. DIRECT: past questions whose meaning is very close to this one
      2. EXPAND: everything in the same topic group as those direct matches
    """
    n = min(15, col.count())
    res = col.query(query_embeddings=embedder.encode([question]).tolist(), n_results=n)
    direct = {int(i) for i, dist in zip(res["ids"][0], res["distances"][0])
              if dist <= SAME_QUESTION_DISTANCE}
    if not direct:
        return "Not asked in the past papers you added - LOW priority", []

    matched = set(direct)
    for group in group_topics(embeddings):
        if direct & set(group["members"]):
            matched |= set(group["members"])

    matches = sorted((rows[i]["year"], rows[i]["question"], "direct" if i in direct else "same topic")
                     for i in matched)
    asked = sorted({y for y, _, _ in matches})
    share = len(asked) / len(years)
    level = "HIGH" if share >= 0.6 else "MEDIUM" if share >= 0.3 else "LOW"
    line = (f"Asked in {', '.join(map(str, asked))} "
            f"({len(asked)} of {len(years)} years) - {level} priority")
    return line, matches


def group_topics(embeddings):
    """Greedy clustering: each question joins the most similar existing topic
    (if similar enough), otherwise starts a new topic."""
    vecs = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    groups = []   # each group: {"members": [row indexes], "centroid": vector}
    for i, v in enumerate(vecs):
        best, best_sim = None, TOPIC_SIMILARITY
        for g in groups:
            sim = float(v @ g["centroid"])
            if sim >= best_sim:
                best, best_sim = g, sim
        if best is None:
            groups.append({"members": [i], "centroid": v})
        else:
            best["members"].append(i)
            c = vecs[best["members"]].mean(axis=0)
            best["centroid"] = c / np.linalg.norm(c)
    return groups


def topic_report(rows, embeddings, years):
    """Rank topics by how many years they appeared in."""
    vecs = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    groups = group_topics(embeddings)
    ranked = sorted(groups, key=lambda g: (-len({rows[i]["year"] for i in g["members"]}),
                                           -len(g["members"])))
    print(f"\nMOST-ASKED TOPICS ({len(years)} exam years: {years[0]}-{years[-1]})\n" + "=" * 70)
    for rank, g in enumerate(ranked, start=1):
        g_years = sorted({rows[i]["year"] for i in g["members"]})
        bar = "#" * len(g_years) + "." * (len(years) - len(g_years))
        # the question closest to the group's centre is the best "name" for the topic
        rep = max(g["members"], key=lambda i: float(vecs[i] @ g["centroid"]))
        print(f"\n{rank:>2}. [{bar}] {len(g_years)}/{len(years)} years  "
              f"({', '.join(map(str, g_years))})")
        print(f"    Topic: {rows[rep]['question']}")
        for i in g["members"]:
            if i != rep:
                print(f"      - {rows[i]['year']}: {rows[i]['question']}")


def main():
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    if len(sys.argv) > 1:
        col, rows, embeddings, years = get_question_index(embedder)
        question = " ".join(sys.argv[1:])
        line, matches = past_frequency(col, embedder, question, rows, embeddings, years)
        print(f"\nQ: {question}\n{line}")
        for year, q, how in matches:
            print(f"   {year}: {q}   ({how})")
        return

    _, rows, embeddings, years = build_question_index(embedder)
    topic_report(rows, embeddings, years)


if __name__ == "__main__":
    main()
