from src.pipeline import RAGPipeline, langfuse

rag = RAGPipeline("data/Mariam_Ahmed_AI.pdf")

try:
    while True:
        query = input("\nAsk me (or exit): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        answer, sources = rag.ask(query)
        print("\nAnswer:", answer)
        print("Sources:", ", ".join(sources))
finally:
    langfuse.flush()