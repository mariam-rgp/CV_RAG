
from src.core.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LANGFUSE_PUBLIC_KEY,
    LANGFUSE_SECRET_KEY,
    LANGFUSE_BASE_URL
)

print("Gemini API Key:", bool(GEMINI_API_KEY))
print("Gemini Model:", GEMINI_MODEL)
print("Langfuse Public Key:", bool(LANGFUSE_PUBLIC_KEY))
print("Langfuse Secret Key:", bool(LANGFUSE_SECRET_KEY))
print("Langfuse Base URL:", LANGFUSE_BASE_URL)
