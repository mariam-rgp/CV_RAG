
from src.core.config import DATA_DIR
from src.pipeline import RAGPipeline, langfuse


def main():
    pdf_path = DATA_DIR / "Mariam_Ahmed_AI.pdf"
    rag = RAGPipeline(pdf_path)

    try:
        while True:
            query = input("\nAsk me (or exit): ").strip()
            if query.lower() == "exit":
                break
            if not query:
                continue

            try:
                answer, sources = rag.ask(query)
            except Exception as error:
                print("Error:", error)
                continue

            print("\nAnswer:", answer)
            print("Sources:", ", ".join(sources))
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()
