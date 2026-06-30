"""
Retrieval layer: real vector store using sentence-transformers + FAISS.

- Embeds chunks with all-MiniLM-L6-v2 (384-dim, fast, good for short passages)
- Stores vectors in a FAISS IndexFlatIP (cosine similarity on normalised vectors)
- Persists the index + chunk metadata to disk so re-runs don't re-embed
- Falls back automatically to TF-IDF (retrieval_tfidf.py) if the embedding
  model can't be loaded (e.g. no internet access to download it) — this keeps
  the pipeline runnable in restricted/offline environments without silently
  producing no results.
"""
import os
import pickle
from typing import List, Tuple
from ingest import Chunk

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "faiss_index")


class VectorStore:
    """FAISS-backed semantic vector store. Falls back to TF-IDF if embedding fails."""

    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR):
        self.index_dir = index_dir
        self.chunks: List[Chunk] = []
        self.index = None          # faiss.IndexFlatIP
        self.model = None          # SentenceTransformer
        self._fallback = None      # TFIDFVectorStore, only set if FAISS path fails
        self._load_embedding_model()

    def _load_embedding_model(self):
        try:
            import faiss  # noqa: F401  (import check)
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODEL_NAME)
            self._faiss = __import__("faiss")
        except Exception as e:
            print(
                f"[retrieval] WARNING: could not load FAISS/sentence-transformers "
                f"({type(e).__name__}: {e}). Falling back to TF-IDF retrieval. "
                f"To use real embeddings, ensure internet access to huggingface.co "
                f"and that 'faiss-cpu' and 'sentence-transformers' are installed."
            )
            self.model = None
            self._faiss = None

    # ── Persistence ───────────────────────────────────────────────────────────
    def _index_paths(self):
        return (
            os.path.join(self.index_dir, "index.faiss"),
            os.path.join(self.index_dir, "chunks.pkl"),
        )

    def _save(self):
        os.makedirs(self.index_dir, exist_ok=True)
        index_path, chunks_path = self._index_paths()
        self._faiss.write_index(self.index, index_path)
        with open(chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[retrieval] Saved FAISS index to {index_path}")

    def _load_existing(self) -> bool:
        index_path, chunks_path = self._index_paths()
        if os.path.exists(index_path) and os.path.exists(chunks_path):
            self.index = self._faiss.read_index(index_path)
            with open(chunks_path, "rb") as f:
                self.chunks = pickle.load(f)
            print(f"[retrieval] Loaded existing FAISS index ({self.index.ntotal} vectors) from {index_path}")
            return True
        return False

    # ── Build / search ───────────────────────────────────────────────────────
    def build(self, chunks: List[Chunk], force_rebuild: bool = False):
        if self.model is None:
            # Fallback path: build TF-IDF instead.
            from retrieval_tfidf import TFIDFVectorStore
            self._fallback = TFIDFVectorStore()
            self._fallback.build(chunks)
            self.chunks = chunks
            return

        if not force_rebuild and self._load_existing():
            return

        self.chunks = chunks
        texts = [c.text for c in chunks]
        print(f"[retrieval] Encoding {len(texts)} chunks with {MODEL_NAME}...")
        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        dim = embeddings.shape[1]
        import numpy as np
        self.index = self._faiss.IndexFlatIP(dim)
        self.index.add(np.array(embeddings, dtype="float32"))
        print(f"[retrieval] FAISS index built: {self.index.ntotal} vectors, dim={dim}")
        self._save()

    def search(self, query: str, top_k: int = 8) -> List[Tuple[Chunk, float]]:
        if self._fallback is not None:
            return self._fallback.search(query, top_k)

        import numpy as np
        q_emb = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(np.array(q_emb, dtype="float32"), top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        return results

    def retrieve_context(self, query: str, top_k: int = 8) -> str:
        if self._fallback is not None:
            return self._fallback.retrieve_context(query, top_k)

        results = self.search(query, top_k)
        parts = []
        for chunk, score in results:
            parts.append(
                f"[{chunk.chunk_id} | {chunk.source} | {chunk.section} | "
                f"pp.{chunk.page_start}-{chunk.page_end} | {chunk.chunk_type} | score={score:.3f}]\n{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from ingest import extract_chunks
    chunks = extract_chunks("/mnt/user-data/uploads/Track1_Sample_Contract__1_.pdf")
    store = VectorStore()
    store.build(chunks)
    print("\n--- Test query: termination notice period ---")
    print(store.retrieve_context("termination notice period days", top_k=3)[:800])
