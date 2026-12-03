
from src.ingestion.document_loader import load_pdf
from src.core.config import DATA_DIR, UPLOAD_DIR


def main():

    pdf_path = DATA_DIR / "Mariam_Ahmed_AI.pdf"

   
    documents = load_pdf(pdf_path)

    print(f"Number of documents: {len(documents)}")

    if documents:
        print(documents[0])


if __name__ == "__main__":
    main()
