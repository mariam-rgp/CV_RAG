from fastapi.openapi.utils import get_openapi

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.pipeline import RAGPipeline, langfuse

from src.core.config import (
    MAX_CVS_PER_QUESTION,
    MAX_FILES_PER_UPLOAD,
    MAX_UPLOAD_MB,
    UPLOAD_DIR,
)
LIMIT = MAX_UPLOAD_MB * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    app.state.rag = RAGPipeline()
    yield
    langfuse.flush()


app = FastAPI(title="CV RAG", lifespan=lifespan)
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
    )

    files_schema = (
        schema["components"]["schemas"]
        ["Body_upload_cvs_upload_post"]["properties"]["files"]
    )

    files_schema["items"] = {
        "type": "string",
        "format": "binary",
    }

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi


class Question(BaseModel):
    cv_ids: list[str] = Field(min_length=1, max_length=MAX_CVS_PER_QUESTION)
    question: str = Field(min_length=1, max_length=500)


def validate_pdf(filename, data):
    if not filename.lower().endswith(".pdf"):
        return "Only PDF files are accepted"
    if not data:
        return "The file is empty"
    if len(data) > LIMIT:
        return f"File is larger than {MAX_UPLOAD_MB} MB"
    if not data.startswith(b"%PDF"):
        return "The file content is not a PDF"
    return None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_cvs(files: list[UploadFile] = File(...)):

    results = []

    for file in files:
        filename = Path(file.filename or "CV.pdf").name
        data = file.file.read(LIMIT + 1)

        error = validate_pdf(filename, data)
        if error:
            results.append({"filename": filename, "status": "rejected", "detail": error})
            continue

        try:
            results.append(app.state.rag.add_cv(filename, data))
        except ValueError as error:
            results.append({"filename": filename, "status": "rejected",
                            "detail": str(error)})
        except Exception as error:
            print("Upload error:", error)
            results.append({"filename": filename, "status": "rejected",
                            "detail": "Could not process this PDF"})

    return {"results": results}


@app.post("/ask")
def ask(body: Question):
    cv_ids = list(dict.fromkeys(body.cv_ids))

    if app.state.rag.missing(cv_ids):
        raise HTTPException(404, "Unknown cv_id")

    try:
        answer, sources = app.state.rag.ask(cv_ids, body.question)
    except Exception as error:
        print("Error:", error)
        raise HTTPException(502, "Failed to generate answer")

    return {"answer": answer, "sources": sources}