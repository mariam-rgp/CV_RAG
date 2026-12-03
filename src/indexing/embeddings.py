from langchain_huggingface import HuggingFaceEmbeddings
from src.core.config import EMBEDDING_MODEL, DEVICE


def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True}
    )
