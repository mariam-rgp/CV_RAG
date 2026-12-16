from pathlib import Path

from pypdf import PdfReader

from src.ingestion.hashing import make_cv_id, sha256_file


def extract_links(page):
    links = []

    for ref in page.get("/Annots") or []:
        annot = ref.get_object()

        if annot.get("/Subtype") != "/Link" or "/A" not in annot:
            continue

        uri = annot["/A"].get_object().get("/URI")
        if uri and str(uri) not in links:
            links.append(str(uri))

    return links


def load_pdf(pdf_path, cv_id=None, filename=None):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The file must be a PDF.")

    cv_id = cv_id or make_cv_id(sha256_file(pdf_path))
    source = filename or pdf_path.name

    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        raise ValueError("The PDF is password protected.")

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").replace("\xa0", " ").strip()
        links = extract_links(page)

        
        if text or links:
            documents.append(
                {
                    "text": text,
                    "links": links,
                    "metadata": {
                        "cv_id": cv_id,
                        "source": source,
                        "page": page_number,
                    },
                }
            )

    return documents


def load_pdfs(files):
    """files: قايمة من {"path": ..., "cv_id": ..., "filename": ...}"""
    documents, failed = [], []

    for item in files:
        try:
            documents.extend(
                load_pdf(item["path"], item.get("cv_id"), item.get("filename"))
            )
        except Exception as error:
            failed.append({
                "filename": item.get("filename") or str(item["path"]),
                "detail": str(error),
            })

    return documents, failed