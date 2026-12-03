
from src.ingestion.document_loader import load_pdf
from src.ingestion.chunker import chunk_documents

# PDF path
pdf_path = "data/Mariam_Ahmed_AI.pdf"

# Load PDF
documents = load_pdf(pdf_path)

# Create chunks
chunks = chunk_documents(documents)

# Display results
print("Number of documents:", len(documents))
print("Number of chunks:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\n{'=' * 20} Chunk {i} {'=' * 20}")
    print(chunk.page_content)
    print("Metadata:", chunk.metadata)
