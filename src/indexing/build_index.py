from src.core.config import VECTORSTORE_DIR
from langchain_community.vectorstores import FAISS


def create_vector_store(chunks, embeddings):
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTORSTORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(str(VECTORSTORE_DIR))

    return vector_store


def load_vector_store(embeddings):
    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            f"Vector store not found: {VECTORSTORE_DIR}"
        )

    vector_store = FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store