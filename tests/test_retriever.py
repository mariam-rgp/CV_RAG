from src.ingestion.document_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.indexing.embeddings import load_embedding_model
from src.indexing.vector_store import create_vector_store
from src.retrieval.retriever import Retriever

chunks = chunk_documents(load_pdf("data/Mariam_Ahmed_AI.pdf"))
vector_store = create_vector_store(chunks, load_embedding_model())
retriever = Retriever(vector_store, chunks)

def detect_section(query):
    q = query.lower()
    if "project" in q or "مشروع" in q or "مشاريع" in q:
        return "projects"
    return None

while True:
    query = input("Hi,Askme: ").strip()
    if query.lower() == "exit":
        break
    if not query:
        continue

    results = retriever.search(query, k=10)

    for rank, (chunk, score) in enumerate(results, 1):
        meta = chunk.metadata
        print(f"\n{rank}. [{meta['section']}] score={score:.4f}")
        print(f"source: {meta['source']} | chunk_id: {meta['chunk_id']}")
        print(chunk.page_content)