# CV RAG

A small project where I built a RAG pipeline from scratch around a very specific kind of document: CVs. You upload up to five PDFs, ask a question in plain English, and get an answer that points back to the CV, the file and the page it came from.

I wanted to see how far I could get without treating the document as one big blob of text. A CV has sections, projects, hidden links and a lot of short lines, and a generic text splitter handles all of that badly.

Demo video: https://drive.google.com/file/d/16B-F3wvaXwB3vKf7F8uhDbKCSErLgYu1/view?usp=drive_link

> **Where it stands:** the pipeline runs end to end (upload, chunking, hybrid search, Gemini answer, sources, tracing), but it is still a learning project. I measured retrieval on one English CV only. Several things are missing: persistent storage, login, follow-up questions and a ranking of candidates. See the end of this file.

## What it does

- Takes PDF CVs through an API or a Streamlit page (the API accepts them in a batch, I limit it to 5 files of 5 MB each in the UI settings).
- Checks that every file is really a PDF, not empty, not too big and not password protected.
- Gives every CV an id built from the SHA-256 hash of the file, so the same file always gets the same id.
- Notices duplicates: the same file, or the same text exported again as a different file.
- Splits each CV by section and by project instead of by character count, and keeps the page number of every chunk.
- Reads the links hidden behind icons (GitHub, Kaggle, certificates) and attaches them to the project they belong to.
- Searches with embeddings and with keywords, then merges both rankings.
- Sends the best chunks to Gemini, grouped by CV name, and asks it to answer only from them.
- Returns the sources with every answer: CV, file, page, section and chunk id.
- Records retrieval and generation in Langfuse.

## How it works

```
PDF -> text + links -> chunks per section/project (cv_id, file, page, hash)
    -> embeddings -> FAISS index (one per CV)  +  BM25 (one per CV)

question -> search each selected CV -> best chunks grouped by CV -> Gemini -> answer + sources
```

Every CV has its own index, so a chunk from one CV can't show up in the results of another one. Each chunk also carries a hash built from its CV id, its id and its text, so a chunk that was moved or edited can be detected.

## Project layout

```
src/
  main.py                    starts the API
  pipeline.py                RAGPipeline: add a CV, retrieve, answer, trace
  api/app.py                 FastAPI endpoints
  core/config.py             paths, limits, model names
  ingestion/
    hashing.py               SHA-256 helpers, cv_id, duplicate registry
    document_loader.py       PDF text and hidden links (pypdf)
    chunker.py               section and project aware chunking
  indexing/
    embeddings.py            embedding model
    vector_store.py          FAISS
  retrieval/retriever.py     dense + BM25 + Reciprocal Rank Fusion
  generation/generator.py    Gemini prompt
  observability/monitoring.py  Langfuse connection check
streamlit_app.py             chat page
evaluation/eval_retrieval.py retrieval metrics
tests/                       small scripts for each part
```

## Choices I made (and why)

**Chunking by section and project.** My first version used a plain recursive splitter. It cut the skills list in half and split projects in the middle of their bullet points. Now the chunker looks for section titles and project titles, and the loader keeps the page number of every line.

**Embeddings plus BM25.** Embeddings are good with meaning, but names like `CCNA` or `FastAPI` are easier to find by keyword. I merge the two rankings with Reciprocal Rank Fusion.

**A small English embedding model.** I use `sentence-transformers/all-MiniLM-L6-v2` on CPU, which is enough for a few short CVs. It is English only, which is why Arabic questions don't work yet.

**No reranker.** I tried a cross-encoder reranker. It didn't improve the metrics below, and it costs time and memory, so it is off.

**The CV id comes from the file hash.** It makes duplicate detection simple and keeps ids stable after a restart. The downside is that two people uploading the same file get the same id, so once there are user accounts the id has to include the user.

## How I checked retrieval

`evaluation/eval_retrieval.py` asks 20 questions about one CV and checks where the correct chunk shows up.

| Metric | Result |
|---|---|
| Hit@1 | 0.90 |
| Hit@3 | 1.00 |
| MRR | 0.95 |

It is one CV and a small set of questions, so it tells me the approach works, not that it works on every CV. `tests/test_hashing.py` checks the hashing, the duplicate detection, the chunk metadata and that two CVs don't get mixed.

## Running it

Python 3.11.

```bash
pip install -r requirements.txt
cp .env.example .env     # then fill in your keys
python -m src.main       # API on http://127.0.0.1:8000
streamlit run streamlit_app.py
```

The `.env` file holds `GEMINI_API_KEY`, `GEMINI_MODEL` and the three Langfuse variables (see `.env.example`). Paths, limits, the embedding model and the device are in `src/core/config.py`.

Or use the API directly:

```bash
curl -F "files=@data/cv1.pdf" -F "files=@data/cv2.pdf" http://127.0.0.1:8000/upload

curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"cv_ids": ["cv_..."], "question": "Which projects use FastAPI?"}'
```

`/upload` returns one result per file: `added`, `duplicate` or `rejected`, with the reason. `/ask` takes up to 5 `cv_ids` and returns the answer and its sources.

## Limitations

- CVs and their indexes live in memory. They are gone when the server restarts (the PDFs stay in `data/uploads`).
- No login and no rate limiting. It should only run on `127.0.0.1`.
- The chunker expects common English section titles and bullets. Scanned PDFs and two-column layouts will be split worse.
- Every question is answered on its own, so "which one uses FastAPI?" after "what are her projects?" isn't understood.
- The sources are the chunks that were sent to Gemini, not necessarily the ones it used.
- CV text is untrusted input. The prompt tells the model to ignore instructions inside it, which helps but doesn't make it safe.

## Privacy

CV text can contain names, emails and phone numbers. It is sent to Google when an answer is generated, and the prompts are recorded in Langfuse. Don't upload other people's CVs without their permission, and be careful with what ends up in the traces.

## License
MIT