import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.hashing import chunk_hash

SECTIONS = {
    "summary": r"(professional |career )?(summary|profile|objective)|about me|الملخص|نبذة عني",
    "education": r"education(al background)?|academic background|التعليم|المؤهلات( الدراسية)?",
    "experience": r"((work|professional) )?experience|employment history|internships?|الخبرات( العملية)?",
    "skills": r"((technical|core|soft) )?skills|competencies|المهارات",
    "projects": r"((academic|personal|selected|key) )?projects|المشاريع",
    "certifications": r"certifications?|certificates|courses|training|الشهادات|الدورات",
    "languages": r"languages|اللغات",
}
BULLETS = ("•", "-", "–", "*", "▪", "●", "◦")
SUBHEADINGS = ("tools", "technologies", "modeling details", "key features", "results")


def find_section(line):
    clean = line.strip(" :|-–").lower()
    for name, pattern in SECTIONS.items():
        if re.fullmatch(pattern, clean):
            return name
    return None


def is_title(line):
    return (
        not line.startswith(BULLETS)
        and len(line) <= 70
        and not line[0].islower()
        and not line.endswith((".", ",", ":", ";"))
        and "," not in line
        and not line.lower().startswith(SUBHEADINGS)
    )


def split_items(lines):
    """lines: A list of (page_number, text) tuples."""
    items, current, has_body = [], [], False

    for page, text in lines:

        # A new heading after the current project has become more detailed.
        if has_body and is_title(text):
            items.append(current)
            current, has_body = [], False
        current.append((page, text))
        if text.startswith(BULLETS) or len(text) > 70:
            has_body = True

    if current:
        items.append(current)
    return items


def _title_of(chunk):
    lines = chunk.page_content.split("\n")
    return lines[1].lower() if len(lines) > 1 else ""


def _chunk_one_cv(cv_id, source, docs, splitter):
    docs = sorted(docs, key=lambda d: d["metadata"]["page"])
    links = list(dict.fromkeys(link for d in docs for link in d.get("links", [])))

    # Split the text into sections, with each line accompanied by its page number.

    section, sections = "profile", {}
    for doc in docs:
        page = doc["metadata"]["page"]
        for line in map(str.strip, doc["text"].splitlines()):
            if not line:
                continue
            found = find_section(line)
            if found:
                section = found
            else:
                sections.setdefault(section, []).append((page, line))

    chunks = []
    for name, lines in sections.items():
        blocks = split_items(lines) if name in ("projects", "experience") else [lines]

        for block in blocks:
            pages = [p for p, _ in block]
            body = "\n".join(text for _, text in block)

            for part in splitter.split_text(body):
                chunks.append(Document(
                    page_content=f"{name.upper()}\n{part}",
                    metadata={
                        "cv_id": cv_id,
                        "source": source,
                        "section": name,
                        "page": min(pages),
                        "page_end": max(pages),
                    },
                ))

    # Linking URLs to projects and certifications.
    projects = [c for c in chunks if c.metadata["section"] == "projects"]
    certs = [c for c in chunks if c.metadata["section"] == "certifications"]

    for link in links:
        if not link.startswith("http"):
            continue

        if "certificate" in link.lower():
            if certs:
                certs[0].page_content += f"\nCertificate link: {link}"
            continue

        slug = link.rstrip("/").split("/")[-1].lower()
        words = {w for w in re.split(r"[-_]", slug) if len(w) > 3}
        scored = [(sum(w in _title_of(c) for w in words), c) for c in projects]
        if scored:
            score, best = max(scored, key=lambda s: s[0])
            if score > 0:
                best.page_content += f"\nLink: {link}"

    if links:
        chunks.append(Document(
            page_content="LINKS\n" + "\n".join(links),
            metadata={
                "cv_id": cv_id,
                "source": source,
                "section": "links",
                "page": None,
                "page_end": None,
            },
        ))

    return chunks


def chunk_documents(documents):
    by_cv = {}
    for doc in documents:
        by_cv.setdefault(doc["metadata"]["cv_id"], []).append(doc)

    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=150)
    chunks = []

    for cv_id, docs in by_cv.items():
        source = docs[0]["metadata"]["source"]
        cv_chunks = _chunk_one_cv(cv_id, source, docs, splitter)

        # Generate IDs and hashes after the text is finalized.
        for n, chunk in enumerate(cv_chunks):
            chunk.metadata["chunk_id"] = f"{cv_id}:{n}"
            chunk.metadata["chunk_hash"] = chunk_hash(
                cv_id, chunk.metadata["chunk_id"], chunk.page_content
            )

        chunks.extend(cv_chunks)

    return chunks