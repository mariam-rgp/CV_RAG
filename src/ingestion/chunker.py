import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SECTIONS = {
    "summary": r"(professional |career )?(summary|profile|objective)|about me|الملخص|نبذة عني",
    "education": r"education(al background)?|academic background|المؤهلات( الدراسية)?",
    "experience": r"((work|professional) )?experience|employment history|internships?|الخبرات( العملية)?",
    "skills": r"((technical|core|soft) )?skills|competencies|المهارات",
    "projects": r"((academic|personal|selected|key) )?projects|المشاريع",
    "certifications": r"certifications?|certificates|courses|training|الشهادات|الدورات",
    "languages": r"languages|اللغات",
}
BULLETS = ("•", "-", "–", "*", "▪", "●", "◦")


def find_section(line):
    clean = line.strip(" :|-–").lower()
    for name, pattern in SECTIONS.items():
        if re.fullmatch(pattern, clean):
            return name
    return None


SUBHEADINGS = ("tools", "technologies", "modeling details", "key features", "results")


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
    items, current, has_body = [], [], False
    for line in lines:
        # عنوان جديد بعد ما المشروع الحالي بقى فيه تفاصيل
        if has_body and is_title(line):
            items.append(current)
            current, has_body = [], False
        current.append(line)
        # التفاصيل: bullet أو سطر طويل
        if line.startswith(BULLETS) or len(line) > 70:
            has_body = True
    if current:
        items.append(current)
    return items


def chunk_documents(documents):
    files = {}
    for doc in documents:
        source = doc["metadata"]["source"]
        files[source] = files.get(source, "") + "\n" + doc["text"]

    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
    chunks = []

    for source, text in files.items():
        section, sections = "profile", {}
        for line in map(str.strip, text.splitlines()):
            if not line:
                continue
            found = find_section(line)
            if found:
                section = found
            else:
                sections.setdefault(section, []).append(line)

        for name, lines in sections.items():
            grouped = name in ("projects", "experience")
            for block in split_items(lines) if grouped else [lines]:
                for part in splitter.split_text("\n".join(block)):
                    chunks.append(Document(
                        page_content=f"{name.upper()}\n{part}",
                        metadata={"source": source, "section": name,
                                  "chunk_id": len(chunks)},
                    ))





    all_links = {}
    for doc in documents:
        source = doc["metadata"]["source"]
        all_links.setdefault(source, []).extend(doc.get("links", []))

    for source, links in all_links.items():
        links = list(dict.fromkeys(links))
        if not links:
            continue

        own = [c for c in chunks if c.metadata["source"] == source]
        projects = [c for c in own if c.metadata["section"] == "projects"]
        certs = [c for c in own if c.metadata["section"] == "certifications"]

        for link in links:
            if not link.startswith("http"):
                continue

            if "certificate" in link.lower():
                if certs:
                    certs[0].page_content += f"\nCertificate link: {link}"
                continue

            slug = link.rstrip("/").split("/")[-1].lower()
            words = {w for w in re.split(r"[-_]", slug) if len(w) > 3}
            scores = [
                (sum(w in c.page_content.split("\n")[1].lower() for w in words), c)
                for c in projects
            ]
            if scores:
                score, best = max(scores, key=lambda s: s[0])
                if score > 0:
                    best.page_content += f"\nLink: {link}"

        chunks.append(Document(
            page_content="LINKS\n" + "\n".join(links),
            metadata={"source": source, "section": "links"},
        ))

    # chunk_id فريد لكل ملف
    counts = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        n = counts.get(source, 0)
        chunk.metadata["chunk_id"] = f"{source}:{n}"
        counts[source] = n + 1

    return chunks