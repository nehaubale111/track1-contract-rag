"""
[FALLBACK MODULE — automatically used by retrieval.py if FAISS / sentence-transformers
cannot be loaded, e.g. no internet access to download the embedding model.]

Retrieval layer: TF-IDF + BM25-style scoring (no external model needed).
"""
import math
import re
from collections import Counter
from typing import List, Tuple
from ingest import Chunk


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class TFIDFVectorStore:
    """TF-IDF / BM25 retrieval store. Same public interface as the FAISS-backed VectorStore."""

    def __init__(self):
        self.chunks: List[Chunk] = []
        self.idf: dict = {}
        self.tf_vecs: List[dict] = []

    def build(self, chunks: List[Chunk]):
        self.chunks = chunks
        N = len(chunks)
        df = Counter()
        self.tf_vecs = []
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            self.tf_vecs.append(tf)
            for t in set(tokens):
                df[t] += 1
        self.idf = {t: math.log((N + 1) / (df[t] + 1)) for t in df}
        print(f"[fallback] TF-IDF store built: {N} chunks, {len(self.idf)} unique terms")

    def _score(self, query_tokens: List[str], tf: dict, doc_len: int) -> float:
        k1, b, avgdl = 1.5, 0.75, 200
        score = 0.0
        for t in query_tokens:
            if t not in self.idf:
                continue
            f = tf.get(t, 0)
            idf = self.idf[t]
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * doc_len / avgdl))
        return score

    def search(self, query: str, top_k: int = 8) -> List[Tuple[Chunk, float]]:
        q_tokens = tokenize(query)
        scored = []
        for chunk, tf in zip(self.chunks, self.tf_vecs):
            s = self._score(q_tokens, tf, sum(tf.values()))
            if s > 0:
                scored.append((chunk, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def retrieve_context(self, query: str, top_k: int = 8) -> str:
        results = self.search(query, top_k)
        parts = []
        for chunk, score in results:
            parts.append(
                f"[{chunk.chunk_id} | {chunk.source} | {chunk.section} | "
                f"pp.{chunk.page_start}-{chunk.page_end} | {chunk.chunk_type} | score={score:.2f}]\n{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)
