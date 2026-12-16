
import re
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor

from src.core.config import UPLOAD_DIR
from src.ingestion.document_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.ingestion.hashing import HashRegistry, make_cv_id, sha256_bytes, text_hash
from src.indexing.embeddings import load_embedding_model
from src.indexing.vector_store import create_vector_store
from src.retrieval.retriever import Retriever
from src.generation.generator import generate_answer

langfuse = get_client()
GoogleGenAIInstrumentor().instrument()


def clean_name(name):
    # The name is included in the prompt, so remove unusual characters and limit its length.
    name = re.sub(r"[^\w .\-]", "", name or "").strip()
    return name[:60] or "CV"


class RAGPipeline:
    def __init__(self):
        self.embeddings = load_embedding_model()
        self.cvs = {}  # cv_id -> CV data and its retriever
        self.registry = HashRegistry()

    def _unique_name(self, name):
        taken = {cv["name"] for cv in self.cvs.values()}
        base, n = name, 2
        while name in taken:
            name = f"{base} ({n})"
            n += 1
        return name

    def _duplicate(self, filename, cv_id, kind):
        reasons = {
            "same_file": "This exact file was already uploaded.",
            "same_text": "A file with the same text content was already uploaded.",
        }
        return {
            "filename": filename,
            "status": "duplicate",
            "cv_id": cv_id,
            "name": self.cvs[cv_id]["name"],
            "detail": reasons[kind],
        }

    def add_cv(self, filename, data):
        # 1) Exact file duplicate: do not save or process anything.
        file_hash = sha256_bytes(data)
        found = self.registry.find(file_hash)
        if found:
            return self._duplicate(filename, *found)

        cv_id = make_cv_id(file_hash)
        path = UPLOAD_DIR / f"{cv_id}.pdf"  # Use our own filename, not the uploaded filename.
        path.write_bytes(data)

        try:
            documents = load_pdf(path, cv_id=cv_id, filename=filename)
            if not documents:
                raise ValueError("No text found in this PDF.")

            # 2) Same text duplicate: a file that was exported again.
            content_hash = text_hash("\n".join(d["text"] for d in documents))
            found = self.registry.find(file_hash, content_hash)
            if found:
                path.unlink(missing_ok=True)
                return self._duplicate(filename, *found)

            chunks = chunk_documents(documents)
            name = self._unique_name(clean_name(Path(filename).stem))
            for chunk in chunks:
                chunk.metadata["cv_name"] = name

            vector_store = create_vector_store(chunks, self.embeddings, save=False)
            retriever = Retriever(vector_store, chunks)
        except Exception:
            path.unlink(missing_ok=True)
            raise

        pages = max(d["metadata"]["page"] for d in documents)
        self.cvs[cv_id] = {
            "name": name,
            "filename": filename,
            "file_hash": file_hash,
            "size_bytes": len(data),
            "pages": pages,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "retriever": retriever,
        }
        self.registry.register(cv_id, file_hash, content_hash)

        return {
            "filename": filename,
            "status": "added",
            "cv_id": cv_id,
            "name": name,
            "pages": pages,
            "chunks": len(chunks),
        }

    def missing(self, cv_ids):
        return [i for i in cv_ids if i not in self.cvs]

    def _retrieve(self, cv_ids, query):
        q = query.lower()
        # "Graduation project" is listed under the education section.
        section = "projects" if "project" in q and "graduation" not in q else None

        # Distribute the retrieval budget across CVs to keep the prompt size manageable.
        per_cv_k = max(3, (20 if section else 8) // len(cv_ids))

        results = []
        with langfuse.start_as_current_observation(
            name="retrieval", as_type="retriever"
        ) as span:
            span.update(input={"query": query, "section": section,
                               "cv_count": len(cv_ids)})

            for cv_id in cv_ids:
                retriever = self.cvs[cv_id]["retriever"]
                found = retriever.search(query, k=per_cv_k, section=section)
                if not found:
                    # If this CV does not contain the requested section, search without a section filter.
                    found = retriever.search(query, k=per_cv_k)
                results.extend(found)

            span.update(output=[
                {"chunk_id": c.metadata["chunk_id"], "score": float(s)}
                for c, s in results
            ])
        return results

    @observe(name="cv_rag", capture_input=False, capture_output=False)
    def ask(self, cv_ids, query):
        results = self._retrieve(cv_ids, query)
        answer = generate_answer(query, results)

        sources = [
            {
                "cv_id": c.metadata["cv_id"],
                "cv_name": c.metadata["cv_name"],
                "file": c.metadata["source"],
                "page": c.metadata["page"],
                "chunk_id": c.metadata["chunk_id"],
                "section": c.metadata["section"],
            }
            for c, _ in results
        ]

        langfuse.update_current_span(
            input=query,
            output={"answer": answer, "sources": [s["chunk_id"] for s in sources]},
        )
        return answer, sources
