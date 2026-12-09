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
from src.generation.generator import generate_answer

langfuse = get_client()
GoogleGenAIInstrumentor().instrument()



class RAGPipeline:
    def __init__(self):
        self.embeddings = load_embedding_model()
        self.cvs = {}  # cv_id -> Retriever

    def add_cv(self, cv_id, pdf_path):
        documents = load_pdf(pdf_path)
        if not documents:
            raise ValueError("No text found in this PDF.")

        for doc in documents:
            doc["metadata"]["source"] = cv_id

        chunks = chunk_documents(documents)
        
        vector_store = create_vector_store(chunks, self.embeddings)
        self.cvs[cv_id] = Retriever(vector_store, chunks)

    def has_cv(self, cv_id):
        return cv_id in self.cvs

    def _retrieve(self, cv_id, query):
        q = query.lower()
        section = "projects" if "project" in q and "graduation" not in q else None

        with langfuse.start_as_current_observation(
            name="retrieval", as_type="retriever"
        ) as span:
            span.update(input={"query": query, "section": section})
            results = self.cvs[cv_id].search(
                query, k=10 if section else 5, section=section
            )
            span.update(output=[
                {"chunk_id": c.metadata["chunk_id"], "score": float(s)}
                for c, s in results
            ])
        return results

    @observe(name="cv_rag", capture_input=False, capture_output=False)
    def ask(self, cv_id, query):
        results = self._retrieve(cv_id, query)
        answer = generate_answer(query, results)
        sources = [c.metadata["chunk_id"] for c, _ in results]

        langfuse.update_current_span(
            input=query, output={"answer": answer, "sources": sources}
        )
        return answer, sources