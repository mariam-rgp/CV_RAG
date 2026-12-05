from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor

from src.ingestion.document_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.indexing.embeddings import load_embedding_model
from src.indexing.vector_store import create_vector_store
from src.retrieval.retriever import Retriever
from src.generation.generator import generate_answer

langfuse = get_client()
GoogleGenAIInstrumentor().instrument()


class RAGPipeline:
    def __init__(self, pdf_path):
        chunks = chunk_documents(load_pdf(pdf_path))
        vector_store = create_vector_store(chunks, load_embedding_model())
        self.retriever = Retriever(vector_store, chunks)

    def _retrieve(self, query):
        q = query.lower()
        section = "projects" if "project" in q and "graduation" not in q else None

        with langfuse.start_as_current_observation(
            name="retrieval", as_type="retriever"
        ) as span:
            span.update(input={"query": query, "section": section})
            results = self.retriever.search(
                query, k=10 if section else 5, section=section
            )
            span.update(output=[
                {"chunk_id": c.metadata["chunk_id"], "score": float(s)}
                for c, s in results
            ])
        return results

    @observe(name="cv_rag", capture_input=False, capture_output=False)
    def ask(self, query):
        results = self._retrieve(query)
        answer = generate_answer(query, results)
        sources = [c.metadata["chunk_id"] for c, _ in results]

        langfuse.update_current_span(
            input=query, output={"answer": answer, "sources": sources}
        )
        return answer, sources