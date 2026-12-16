import sys
from pathlib import Path

from src.pipeline import RAGPipeline, langfuse

# python -m tests.test_rag data/cv1.pdf data/cv2.pdf
paths = [Path(p) for p in sys.argv[1:]] or [Path("data/Mariam_Ahmed_AI.pdf")]

rag = RAGPipeline()
cv_ids = []

for path in paths[:5]:
    try:
        result = rag.add_cv(path.name, path.read_bytes())
    except Exception as error:
        print("failed:", path.name, "-", error)
        continue

    print(result["status"], "-", path.name, "-", result.get("cv_id"))
    if result["status"] in ("added", "duplicate"):
        cv_ids.append(result["cv_id"])

cv_ids = list(dict.fromkeys(cv_ids))
if not cv_ids:
    raise SystemExit("No CV was loaded.")

try:
    while True:
        query = input("\nAsk me (or exit): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        answer, sources = rag.ask(cv_ids, query)
        print("\nAnswer:", answer)
        print("\nSources:")
        for s in sources:
            print(f"- {s['cv_name']} | page {s['page']} | {s['section']} | {s['chunk_id']}")
finally:
    langfuse.flush()