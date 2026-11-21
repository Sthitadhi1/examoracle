"""
ExamOracle - Step 1: Retrieval (the "R" in RAG)

What this script does:
  1. LOAD     every PDF in docs/ and read it page by page
  2. CHUNK    each page into ~150-word pieces (with overlap)
  3. EMBED    each chunk into a vector (numbers that capture meaning)
  4. STORE    the vectors in a local vector database (ChromaDB)
  5. RETRIEVE the most relevant chunks for your question

Run:
  python step1.py                       -> build the index, then ask questions interactively
  python step1.py "What is 3NF?"        -> build the index and answer one question
"""

import sys
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path(__file__).parent / "docs"
DB_DIR = Path(__file__).parent / "vectordb"

CHUNK_WORDS = 150   # size of each chunk
OVERLAP_WORDS = 30  # words shared between neighbouring chunks, so ideas aren't cut in half
TOP_K = 3           # how many chunks to retrieve per question


def load_and_chunk(docs_dir: Path):
    """Read every PDF page and split it into overlapping word chunks."""
    chunks, metas = [], []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for pdf in sorted(docs_dir.glob("*.pdf")):
        for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
            words = (page.extract_text() or "").split()
            for i in range(0, len(words), step):
                piece = " ".join(words[i:i + CHUNK_WORDS])
                if len(piece) > 50:  # skip tiny fragments (page numbers, headers)
                    chunks.append(piece)
                    metas.append({"file": pdf.name, "page": page_no})
    return chunks, metas


def build_index(model):
    chunks, metas = load_and_chunk(DOCS_DIR)
    if not chunks:
        sys.exit(f"No text found. Put at least one PDF in: {DOCS_DIR}")
    print(f"Loaded {len({m['file'] for m in metas})} PDF(s) -> {len(chunks)} chunks")

    embeddings = model.encode(chunks, show_progress_bar=True).tolist()

    db = chromadb.PersistentClient(path=str(DB_DIR))
    # Start fresh each run so deleted/changed PDFs don't leave old chunks behind
    if "notes" in [c.name for c in db.list_collections()]:
        db.delete_collection("notes")
    col = db.create_collection("notes", metadata={"hnsw:space": "cosine"})
    col.add(ids=[str(i) for i in range(len(chunks))],
            documents=chunks, embeddings=embeddings, metadatas=metas)
    return col


def search(col, model, question: str):
    res = col.query(query_embeddings=model.encode([question]).tolist(), n_results=TOP_K)
    print(f"\nQuestion: {question}")
    for rank, (doc, meta, dist) in enumerate(
            zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), start=1):
        # cosine distance: 0 = identical meaning, 1 = unrelated
        print(f"\n#{rank}  {meta['file']}  page {meta['page']}   (distance {dist:.2f})")
        print("   " + doc[:300] + ("..." if len(doc) > 300 else ""))


def main():
    print("Loading embedding model (first run downloads ~90 MB)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    col = build_index(model)

    if len(sys.argv) > 1:
        search(col, model, " ".join(sys.argv[1:]))
        return

    while True:
        q = input("\nAsk a question (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            search(col, model, q)


if __name__ == "__main__":
    main()
