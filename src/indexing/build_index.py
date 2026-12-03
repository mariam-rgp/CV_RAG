from src.ingestion.document_loader import load_pdf
from src.core.config import DATA_DIR

from src.ingestion.chunker import chunk_documents
from src.indexing.embeddings import load_embedding_model
from src.indexing.vector_store import create_vector_store


def build_index():

    print("Loading PDF documents...")

    pdf_path = DATA_DIR / "Mariam_Ahmed_AI.pdf"
    documents = load_pdf(pdf_path)

    print(f"Number of documents: {len(documents)}")

    print("Creating chunks...")

    chunks = chunk_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("Loading embedding model...")

    embeddings = load_embedding_model()

    print("Building FAISS vector store...")

    vector_store = create_vector_store(chunks, embeddings)

    print("Index built successfully!")

    return vector_store


if __name__ == "__main__":
    build_index()