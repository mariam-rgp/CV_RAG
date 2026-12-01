
from google import genai

from src.core.config import GEMINI_API_KEY, GEMINI_MODEL
from src.observability.monitoring import langfuse

# Initialize Gemini
client = genai.Client(api_key=GEMINI_API_KEY)

try:
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents="Explain what a RAG system is in two sentences."
    )

    print("\nGemini Response:")
    print(response.text)

finally:
    # Send pending traces to Langfuse
    langfuse.flush()
