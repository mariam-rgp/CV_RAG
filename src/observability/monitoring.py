
from langfuse import get_client
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor

# Initialize Langfuse
langfuse = get_client()

# Verify Langfuse connection
if not langfuse.auth_check():
    raise RuntimeError("Langfuse authentication failed!")

# Instrument Google Gemini SDK
GoogleGenAIInstrumentor().instrument()

print("Langfuse connected successfully!")
print("Gemini instrumentation enabled!")
