"""
ExamOracle - Step 2: Generation (the "G" in RAG)

Flow for every question:
  1. RETRIEVE  the most relevant chunks from your notes (Step 1's vector DB)
  2. GUARD     if nothing is close enough, say "not in your notes" (no LLM call, no hallucination)
  3. AUGMENT   build a prompt = rules + retrieved chunks + question
  4. GENERATE  Claude writes an exam-format answer, citing pages like [notes.pdf p.3]

Run:
  python step2.py                                   -> ask questions interactively
  python step2.py "Explain normalization 10 marks"  -> answer one question
  python step2.py --dry-run "What is 3NF?"          -> show the prompt only (no API key needed)

Needs an API key for real answers:  $env:ANTHROPIC_API_KEY = "sk-ant-..."
"""

import os
import re
import sys

import anthropic
import chromadb
from sentence_transformers import SentenceTransformer

from pdf_text import list_files
from step1 import DB_DIR, build_index
from step3 import PAPERS_DIR, get_question_index, past_frequency

MODEL = "claude-opus-5-5"
TOP_K = 4                  # chunks given to the LLM
MAX_DISTANCE = 0.80        # above this, the best chunk is "not about the question" (see Step 1 results)
DEFAULT_MARKS = 5

SYSTEM_PROMPT = """You are ExamOracle, an exam-preparation tutor for a university student.

Rules:
- Answer ONLY from the numbered context passages from the student's notes. Do not add facts that are not in them.
- After each point taken from a passage, cite it like [file p.N] using that passage's file and page.
- If the passages only partly answer the question, answer that part and then say clearly what is missing from the notes.
- Write the way a student should write in a university exam: clear headings, short points, simple language.
- Fit the length to the marks:
  * 2 marks: a 2-3 line definition.
  * 5 marks: definition, 3-4 key points, and one short example.
  * 10 marks: introduction, explained sub-headings, an example (a small table if useful), and a 2-line conclusion."""


def get_collection(model):
    """Reuse the Step 1 vector DB if it exists; otherwise build it."""
    db = chromadb.PersistentClient(path=str(DB_DIR))
    if "notes" in [c.name for c in db.list_collections()]:
        return db.get_collection("notes")
    print("No index found - building it from docs/ ...")
    return build_index(model)


MARKS_PATTERN = re.compile(r"[\s\-–(\[]*(\d+)\s*-?\s*marks?[)\]]?", re.IGNORECASE)


def detect_marks(question: str) -> int:
    m = MARKS_PATTERN.search(question)
    return int(m.group(1)) if m else DEFAULT_MARKS


def clean_question(question: str) -> str:
    """Remove '- 10 marks' before searching: it's an instruction, not part of the topic,
    and it makes retrieval worse."""
    return MARKS_PATTERN.sub("", question).strip() or question


def retrieve(col, embedder, question: str):
    res = col.query(query_embeddings=embedder.encode([question]).tolist(), n_results=TOP_K)
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


def build_prompt(question: str, hits, marks: int) -> str:
    passages = "\n\n".join(
        f"[{i}] (file: {meta['file']}, page {meta['page']})\n{doc}"
        for i, (doc, meta, _) in enumerate(hits, start=1)
    )
    return (f"Context passages from my notes:\n\n{passages}\n\n"
            f"Exam question ({marks} marks): {question}")


def generate(client, prompt: str) -> str:
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        output_config={"effort": "low"},          # simple Q&A: low effort is fast and cheap
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                       # if a safety check declines, another model answers
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "The model declined to answer this question."
    text = "".join(b.text for b in response.content if b.type == "text")
    usage = response.usage
    return f"{text}\n\n(tokens: {usage.input_tokens} in / {usage.output_tokens} out)"


def answer(question: str, col, embedder, client, dry_run: bool, qindex=None):
    marks = detect_marks(question)
    topic = clean_question(question)
    hits = retrieve(col, embedder, topic)
    best = hits[0][2]

    print(f"\n{'=' * 70}\nQ: {question}   [{marks} marks]   best distance: {best:.2f}")
    if qindex:   # Step 3: how often was this asked in past papers?
        print("Past papers: " + past_frequency(qindex[0], embedder, topic, *qindex[1:])[0])
    print("Retrieved: " + ", ".join(f"{m['file']} p.{m['page']} ({d:.2f})" for _, m, d in hits))

    # GUARD: don't let the LLM guess when the notes don't cover the question
    if best > MAX_DISTANCE:
        print("\nNot in your notes. I couldn't find anything about this in docs/, "
              "so I won't guess. Add the right notes PDF and run step1.py again.")
        return

    # Send only relevant passages: unrelated chunks distract the LLM and cost tokens
    hits = [h for h in hits if h[2] <= MAX_DISTANCE]
    prompt = build_prompt(question, hits, marks)
    if dry_run or client is None:
        print("\n--- PROMPT THAT WOULD BE SENT TO CLAUDE ---\n" + prompt)
        if client is None and not dry_run:
            print("\n(No ANTHROPIC_API_KEY set, so only the prompt is shown.)")
        return

    print("\nWriting answer...\n")
    try:
        print(generate(client, prompt))
    except anthropic.AuthenticationError:
        print("Your API key is invalid. Check ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        print("Rate limited - wait a minute and try again.")
    except anthropic.APIConnectionError:
        print("Network error - check your internet connection.")
    except anthropic.APIStatusError as e:
        print(f"API error {e.status_code}: {e.message}")


def main():
    args = sys.argv[1:]
    dry_run = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]

    client = anthropic.Anthropic() if os.environ.get("ANTHROPIC_API_KEY") else None

    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    col = get_collection(embedder)
    qindex = get_question_index(embedder) if list_files(PAPERS_DIR) else None

    if args:
        answer(" ".join(args), col, embedder, client, dry_run, qindex)
        return
    while True:
        q = input("\nAsk an exam question (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            answer(q, col, embedder, client, dry_run, qindex)


if __name__ == "__main__":
    main()
