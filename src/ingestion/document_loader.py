from pathlib import Path
from pypdf import PdfReader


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


def load_pdf(pdf_path: str):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("The file must be a PDF.")

    reader = PdfReader(str(pdf_path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        links = extract_links(page)

        # نحتفظ بالصفحة لو فيها نص أو لينكات
        if text or links:
            documents.append(
                {
                    "text": text,
                    "links": links,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number,
                    },
                }
            )

    return documents