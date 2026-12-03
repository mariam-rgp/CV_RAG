from pathlib import Path

from langchain_community.vectorstores import FAISS


VECTORSTORE_PATH = Path("data/vectorstore")


def create_vector_store(chunks, embeddings):
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTORSTORE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(str(VECTORSTORE_PATH))

    return vector_store