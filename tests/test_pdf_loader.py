from src.ingestion.document_loader import load_pdf

pdf_path = "/home/mariam/Projects/CV_RAG/data/Mariam_Ahmed_AI.pdf"

documents = load_pdf(pdf_path)
for doc in documents:
    print("Page", doc["metadata"]["page"], doc["links"])

print(f"Number of documents: {len(documents)}")

print(documents[0])