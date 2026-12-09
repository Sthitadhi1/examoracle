# 📚 ExamOracle

**🚀 Live demo: [examoracle-ai.streamlit.app](https://examoracle-ai.streamlit.app)** (the first load can take about a minute while the app wakes up)

**A RAG-based exam assistant that answers questions from *your own* notes, cites the page it used, and tells you how often each topic appeared in past university papers.**

Students study from scattered notes and guess which topics matter. ExamOracle reads your notes and your university's previous question papers, then:

- answers an exam question **only from your notes**, in the format the marks call for (2 / 5 / 10 marks), with page citations;
- says **"Not in your notes"** instead of guessing when your notes don't cover a topic;
- shows **how often the question was asked** in past papers (for example *"Asked in 2020, 2022, 2024 – HIGH priority"*);
- ranks the **most-asked topics** across all papers;
- reads **scanned PDFs and phone photos** of papers and notes with OCR.

## How it works

```
Notes PDFs ──► text (OCR if scanned) ──► chunk (150 words, 30 overlap) ──► embed (MiniLM) ──► ChromaDB "notes"
Past papers ─► text (OCR if scanned) ─► extract questions & sub-parts ──► embed ──► ChromaDB "questions"

Question ─► strip "- 10 marks" ─► retrieve top chunks ─► distance > 0.80? ─► "Not in your notes"
                                       │
                                       ├─► drop weak chunks ─► prompt with rules + passages
                                       │                         └─► Claude writes an exam answer with [file p.N] citations
                                       └─► match past questions ─► expand through topic clusters ─► priority
```

| Part | Technique |
|---|---|
| Reading | pypdf for typed PDFs; RapidOCR on pages with no text layer (scans, photos) |
| Retrieval | Sentence embeddings (`all-MiniLM-L6-v2`) + cosine search in ChromaDB |
| Hallucination control | Distance threshold, answer-only-from-context prompt, page citations |
| Generation | Claude API, answer length adapted to the marks |
| Past-paper matching | Nearest-neighbour search **plus** greedy clustering of questions into topics |
| App | Streamlit |

## Problems found and fixed

- **Rewordings that embeddings missed.** Searching "ACID properties" did not match the 2024 question *"Explain atomicity, consistency, isolation and durability"*: the small embedding model doesn't know the expansion of the acronym, and its distance (0.66) was worse than an unrelated question (0.64), so no threshold could fix it. **Fix:** find direct matches first, then expand to every question in the same topic cluster. Normalization, ACID and keys questions now correctly show 3 of 5 years.
- **Marks text hurt retrieval.** "- 10 marks" was searched as if it were part of the topic. It is now stripped before searching and used only to set answer length.
- **OCR dropped whole lines.** The first OCR library tried (`rapidocr_onnxruntime` 1.2) detected every line but returned nothing for some of the longest ones, and which lines it lost changed with image size. Switching to the current `rapidocr` 3.x fixed it. On scanned and photographed copies of the 5 sample papers, all 25 extracted questions are identical to the typed versions, and 99–100% of the words on each page of the sample notes are recovered.
- **Irrelevant chunks in the prompt.** Chunks above the distance threshold are dropped before generation, so they don't distract the model or cost tokens.

## Run it

Requires Python 3.10+.

```bash
pip install -r requirements.txt

# sample data (invented DBMS notes + 5 sample papers)
python make_sample_pdf.py
python make_sample_papers.py

# web app
streamlit run app.py
```

For AI-written answers, paste an Anthropic API key in the app's sidebar, or set `ANTHROPIC_API_KEY`. Without a key the app still shows past-paper priority and the source passages.

Command-line versions of each stage:

```bash
python step1.py "What is 3NF?"                     # retrieval only
python step2.py "Explain normalization - 10 marks" # full RAG answer (--dry-run shows the prompt)
python step3.py                                    # most-asked topics report
python step3.py "Explain ACID properties"          # how often was this asked?
```

Use your own material by putting notes in `docs/` and papers in `papers/` with the year in the file name (e.g. `dbms_2021.pdf` or `dbms_2021.jpg`). PDFs, PNG and JPG are accepted; scanned pages are read with OCR, which takes a few seconds per page. Both folders are git-ignored.

## Limitations and next steps

- Tested so far on **sample** notes and **invented** sample papers; real university papers may need changes to question extraction.
- Topic grouping is approximate (e.g. "3NF and BCNF" was not grouped with other normalization questions).
- OCR has been tested on simulated scans (tilted, blurred, noisy copies of the sample papers), not yet on real phone photos; handwriting is not supported.
- Next: hybrid keyword + vector search, reranking, and an evaluation set of real exam questions.

## Project files

| File | Purpose |
|---|---|
| `step1.py` | Load, chunk, embed and store notes; retrieval |
| `step2.py` | Guard, prompt building and answer generation |
| `pdf_text.py` | Text extraction; OCR for scanned pages and photos |
| `step3.py` | Past-paper question extraction, matching and topic ranking |
| `app.py` | Streamlit web app |
| `make_sample_pdf.py`, `make_sample_papers.py` | Generate sample data |
