import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.core.config import MAX_UPLOAD_MB, UPLOAD_DIR
from src.pipeline import RAGPipeline, langfuse


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    app.state.rag = RAGPipeline()  
    yield
    langfuse.flush()


app = FastAPI(title="CV RAG", lifespan=lifespan)


class Question(BaseModel):
    cv_id: str
    question: str = Field(min_length=1, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload_cv(file: UploadFile = File(...)):
    limit = MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)

    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "Only PDF files are accepted")

    cv_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{cv_id}.pdf"  
    path.write_bytes(data)

    try:
        app.state.rag.add_cv(cv_id, path)
    except ValueError as error:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(error))
    except Exception as error:
        path.unlink(missing_ok=True)
        print("Upload error:", error)
        raise HTTPException(500, "Could not process this PDF")

    return {"cv_id": cv_id}


@app.post("/ask")
def ask(body: Question):
    if not app.state.rag.has_cv(body.cv_id):
        raise HTTPException(404, "Unknown cv_id")

    try:
        answer, sources = app.state.rag.ask(body.cv_id, body.question)
    except Exception as error:
        print("Error:", error)
        raise HTTPException(502, "Failed to generate answer")

    return {"answer": answer, "sources": sources}