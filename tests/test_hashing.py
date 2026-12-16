
from pathlib import Path

from src.ingestion.chunker import chunk_documents
from src.ingestion.document_loader import load_pdf
from src.ingestion.hashing import (
    HashRegistry, make_cv_id, sha256_bytes, sha256_file, text_hash, verify_chunk,
)

PDF = Path("data/Mariam_Ahmed_AI.pdf")
data = PDF.read_bytes()
file_hash = sha256_file(PDF)

# Hashing and CV ID
assert sha256_bytes(data) == file_hash
assert sha256_bytes(data + b" ") != file_hash
assert make_cv_id(file_hash) == make_cv_id(file_hash)
assert make_cv_id(file_hash, "user1") != make_cv_id(file_hash, "user2")
print("1) hashing OK, cv_id =", make_cv_id(file_hash))

#  Duplicate detection
cv_id = make_cv_id(file_hash)
docs = load_pdf(PDF)
assert docs[0]["metadata"]["cv_id"] == cv_id
content = text_hash("\n".join(d["text"] for d in docs))

registry = HashRegistry()
assert registry.find(file_hash, content) is None
registry.register(cv_id, file_hash, content)
assert registry.find(file_hash) == (cv_id, "same_file")
assert registry.find("another-file-hash", content) == (cv_id, "same_text")
print("2) duplicate detection OK")

# Metadata and hashes
chunks = chunk_documents(docs)
for c in chunks:
    for key in ("cv_id", "source", "page", "chunk_id", "chunk_hash", "section"):
        assert key in c.metadata, key
    assert c.metadata["chunk_id"].startswith(cv_id + ":")
    assert verify_chunk(c)
    print(" ", c.metadata["chunk_id"], c.metadata["section"], "page", c.metadata["page"])
print("3) metadata + chunk hashes OK, chunks:", len(chunks))

# Any text modification must be detected
first, original = chunks[0], chunks[0].page_content
first.page_content += " tampered"
assert not verify_chunk(first)
first.page_content = original
print("4) tampering detected")

# Two CVs must remain isolated without mixing
docs_a = load_pdf(PDF, cv_id="cv_a", filename="a.pdf")
docs_b = load_pdf(PDF, cv_id="cv_b", filename="b.pdf")
mixed = chunk_documents(docs_a + docs_b)
a = [c for c in mixed if c.metadata["cv_id"] == "cv_a"]
b = [c for c in mixed if c.metadata["cv_id"] == "cv_b"]
assert len(a) == len(b) == len(mixed) // 2
assert not {c.metadata["chunk_id"] for c in a} & {c.metadata["chunk_id"] for c in b}
assert not {c.metadata["chunk_hash"] for c in a} & {c.metadata["chunk_hash"] for c in b}
assert all(c.metadata["source"] == "a.pdf" for c in a)
print("5) no mixing between CVs OK")
