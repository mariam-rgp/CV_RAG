import re

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, vector_store, chunks, use_reranker=False):
        self.vector_store = vector_store
        self.chunks = {c.metadata["chunk_id"]: c for c in chunks}
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi(
            [tokenize(self.chunks[i].page_content) for i in self.ids]
        )
        self.reranker = (
            CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            if use_reranker else None
        )

    def _dense(self, query):
        docs = self.vector_store.similarity_search(query, k=len(self.ids))
        return [d.metadata["chunk_id"] for d in docs]

    def _sparse(self, query):
        scores = self.bm25.get_scores(tokenize(query))
        matched = [(i, s) for i, s in zip(self.ids, scores) if s > 0]
        return [i for i, _ in sorted(matched, key=lambda x: -x[1])]

    def search(self, query, k=6, section=None, source=None):
        fused = {}
        for ranking in (self._dense(query), self._sparse(query)):
            for rank, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)

        results = []
        for i, score in sorted(fused.items(), key=lambda x: -x[1]):
            meta = self.chunks[i].metadata
            if section and meta["section"] != section:
                continue
            if source and meta["source"] != source:
                continue
            results.append((self.chunks[i], score))

        if self.reranker and results:
            scores = self.reranker.predict(
                [(query, c.page_content) for c, _ in results]
            )
            results = sorted(
                [(c, float(s)) for (c, _), s in zip(results, scores)],
                key=lambda x: -x[1],
            )

        return results[:k]