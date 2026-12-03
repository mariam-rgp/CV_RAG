from src.ingestion.document_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.indexing.embeddings import load_embedding_model
from src.indexing.vector_store import create_vector_store
from src.retrieval.retriever import Retriever


TESTS = [
    ("What programming languages does she know?", "skills", "Python"),
    ("Which data visualization tools does she use?", "skills", "Seaborn"),
    ("Which deployment tools does she know?", "skills", "MLflow"),
    ("Where did she study?", "education", "EELU"),
    ("What is her GPA?", "education", "GPA"),
    ("What was her graduation project?", "education", "plantcare"),
    ("Which project recommends research papers?", "projects", "Recommendation"),
    ("Which project uses MLflow?", "projects", "MLflow"),
    ("Which project classifies X-ray images?", "projects", "COVID"),
    ("Which project handles class imbalance?", "projects", "imbalance"),
    ("Which project predicts employees leaving?", "projects", "Attrition"),
    ("Which project forecasts booking destinations?", "projects", "Airbnb"),
    ("Which project predicts social media engagement?", "projects", "Instagram"),
    ("Which project uses KNN?", "projects", "KNN"),
    ("Does she have a CCNA?", "certifications", "CCNA"),
    ("Did she do any summer training?", "certifications", "ITI"),
    ("Did she take a data science course?", "certifications", "e-youth"),
    ("What is her email address?", "profile", "@gmail"),
    ("Which city does she live in?", "profile", "Cairo"),
    ("What is her GitHub link?", "profile", "github.com"),
]

chunks = chunk_documents(load_pdf("data/Mariam_Ahmed_AI.pdf"))
vector_store = create_vector_store(chunks, load_embedding_model())

for use_reranker in (False, True):
    retriever = Retriever(vector_store, chunks, use_reranker)
    print(f"\n=== reranker={use_reranker} ===")
    ranks = []

    for query, section, word in TESTS:
        results = retriever.search(query, k=len(chunks))
        
        allowed = {section, "links"} if "link" in query else {section}
        rank = next((n for n, (c, _) in enumerate(results, 1)
                     if c.metadata["section"] in allowed
                     and word.lower() in c.page_content.lower()), None)
        ranks.append(rank)
        if rank is None or rank > 3:
            print("MISS:", rank, query)

    print("Hit@1:", sum(r == 1 for r in ranks) / len(ranks))
    print("Hit@3:", sum(r is not None and r <= 3 for r in ranks) / len(ranks))
    print("MRR:", round(sum(1 / r for r in ranks if r) / len(ranks), 3))