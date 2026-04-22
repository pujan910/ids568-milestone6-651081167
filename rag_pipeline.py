"""
RAG Pipeline — Milestone 6, Part 1
Reusable retrieval-augmented generation pipeline.

Components:
  - DocumentLoader   : reads .txt files from a directory
  - Chunker          : fixed-size word-based chunks with overlap
  - Embedder         : sentence-transformers all-MiniLM-L6-v2 (384-dim)
  - VectorStore      : FAISS IndexFlatIP over L2-normalized embeddings (cosine sim)
  - Retriever        : top-k semantic retrieval
  - Generator        : Ollama-served Mistral-7B-Instruct via local HTTP API
  - RAGPipeline      : end-to-end orchestrator with latency tracking
"""

import os
import time
import glob
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
import ollama


# ---------- Config ----------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME   = "mistral:7b-instruct"
DEFAULT_CHUNK_WORDS   = 120     # ~ 160 tokens, fits well under 512-token embedder ctx
DEFAULT_CHUNK_OVERLAP = 30      # 25% overlap preserves cross-chunk context


# ---------- Data classes ----------
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str

@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float

@dataclass
class RAGResult:
    query: str
    retrieved: List[RetrievedChunk]
    answer: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    end_to_end_latency_ms: float


# ---------- Components ----------
class DocumentLoader:
    """Loads .txt files from a directory, one document per file."""
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir

    def load(self) -> Dict[str, str]:
        docs = {}
        for path in sorted(glob.glob(os.path.join(self.corpus_dir, "*.txt"))):
            doc_id = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                docs[doc_id] = f.read()
        return docs


class Chunker:
    """Fixed-size word-window chunker with overlap.

    Why word-based and not sentence-based:
      - simple, deterministic, easy to evaluate
      - corpus is short, well-edited prose; word windows preserve semantics
    Why 120 words / 30 overlap:
      - 120 words ~= 160 tokens, fits embedder window (512) with headroom
      - 25% overlap lets a fact split across windows still surface in retrieval
    """
    def __init__(self, chunk_words: int = DEFAULT_CHUNK_WORDS,
                 overlap: int = DEFAULT_CHUNK_OVERLAP):
        assert overlap < chunk_words
        self.chunk_words = chunk_words
        self.overlap = overlap

    def chunk_document(self, doc_id: str, text: str) -> List[Chunk]:
        words = text.split()
        chunks: List[Chunk] = []
        step = self.chunk_words - self.overlap
        idx = 0
        for start in range(0, len(words), step):
            window = words[start:start + self.chunk_words]
            if not window:
                break
            chunk_text = " ".join(window)
            chunks.append(Chunk(
                chunk_id=f"{doc_id}::chunk{idx:03d}",
                doc_id=doc_id,
                text=chunk_text,
            ))
            idx += 1
            if start + self.chunk_words >= len(words):
                break
        return chunks

    def chunk_corpus(self, docs: Dict[str, str]) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        for doc_id, text in docs.items():
            all_chunks.extend(self.chunk_document(doc_id, text))
        return all_chunks


class Embedder:
    """Wraps sentence-transformers; L2-normalizes for cosine similarity via inner product."""
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")  # avoid Metal VRAM contention with Ollama
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,   # cosine sim == inner product on unit vectors
        )
        return emb.astype("float32")


class VectorStore:
    """Pure-numpy dense vector store. Exact cosine similarity search via dot product
    over L2-normalized embeddings. Functionally equivalent to FAISS IndexFlatIP, used
    here to avoid native-library conflicts in mixed conda/pip environments. Suitable
    for small corpora (< ~10k chunks); for production scale, swap in FAISS or Chroma
    behind the same .add()/.search() interface."""
    def __init__(self, dim: int):
        self.dim = dim
        self.matrix: Optional[np.ndarray] = None  # shape (N, dim)
        self.chunks: List[Chunk] = []

    def add(self, embeddings: np.ndarray, chunks: List[Chunk]):
        assert embeddings.shape[0] == len(chunks)
        assert embeddings.shape[1] == self.dim
        if self.matrix is None:
            self.matrix = embeddings.astype("float32")
        else:
            self.matrix = np.vstack([self.matrix, embeddings.astype("float32")])
        self.chunks.extend(chunks)

    def search(self, query_emb: np.ndarray, k: int = 4) -> List[RetrievedChunk]:
        assert self.matrix is not None and len(self.chunks) > 0, "store is empty"
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        # cosine similarity == dot product on unit vectors
        scores = (self.matrix @ query_emb[0]).astype("float32")
        k = min(k, len(self.chunks))
        # argpartition then sort the top-k slice (faster than full argsort for large N)
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [RetrievedChunk(chunk=self.chunks[i], score=float(scores[i])) for i in top_idx]


class Generator:
    """Grounded answer generation via local Ollama HTTP API."""
    SYSTEM_PROMPT = (
        "You are a helpful MLOps assistant. Answer the user's question using ONLY the "
        "context provided below. If the context does not contain the answer, say "
        "\"I don't have enough information in the provided context to answer that.\" "
        "Cite the source filenames in square brackets like [01_docker.txt] after each "
        "claim. Be concise."
    )

    def __init__(self, model_name: str = LLM_MODEL_NAME, temperature: float = 0.1):
        self.model_name = model_name
        self.temperature = temperature

    def _format_context(self, retrieved: List[RetrievedChunk]) -> str:
        blocks = []
        for r in retrieved:
            blocks.append(f"[{r.chunk.doc_id}] (score={r.score:.3f})\n{r.chunk.text}")
        return "\n\n---\n\n".join(blocks)

    def generate(self, query: str, retrieved: List[RetrievedChunk]) -> str:
        context = self._format_context(retrieved)
        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer (with citations):"
        )
        resp = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            options={"temperature": self.temperature},
        )
        return resp["message"]["content"].strip()


# ---------- Pipeline orchestrator ----------
class RAGPipeline:
    def __init__(self,
                 corpus_dir: str = "corpus",
                 chunk_words: int = DEFAULT_CHUNK_WORDS,
                 overlap: int = DEFAULT_CHUNK_OVERLAP,
                 embed_model: str = EMBED_MODEL_NAME,
                 llm_model:   str = LLM_MODEL_NAME,
                 top_k:       int = 4):
        self.corpus_dir = corpus_dir
        self.top_k = top_k
        self.loader    = DocumentLoader(corpus_dir)
        self.chunker   = Chunker(chunk_words=chunk_words, overlap=overlap)
        self.embedder  = Embedder(embed_model)
        self.store     = VectorStore(self.embedder.dim)
        self.generator = Generator(llm_model)
        self._built = False

    def build_index(self, verbose: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        docs = self.loader.load()
        chunks = self.chunker.chunk_corpus(docs)
        embeddings = self.embedder.encode([c.text for c in chunks])
        self.store.add(embeddings, chunks)
        self._built = True
        elapsed = (time.perf_counter() - t0) * 1000
        info = {
            "n_documents": len(docs),
            "n_chunks":    len(chunks),
            "embed_dim":   self.embedder.dim,
            "build_ms":    round(elapsed, 1),
        }
        if verbose:
            print(f"[index] {info}")
        return info

    def retrieve(self, query: str, k: Optional[int] = None) -> (List[RetrievedChunk], float):
        assert self._built, "call build_index() first"
        k = k or self.top_k
        t0 = time.perf_counter()
        q_emb = self.embedder.encode([query])
        results = self.store.search(q_emb, k=k)
        latency_ms = (time.perf_counter() - t0) * 1000
        return results, latency_ms

    def answer(self, query: str, k: Optional[int] = None) -> RAGResult:
        retrieved, ret_ms = self.retrieve(query, k=k)
        t0 = time.perf_counter()
        ans = self.generator.generate(query, retrieved)
        gen_ms = (time.perf_counter() - t0) * 1000
        return RAGResult(
            query=query,
            retrieved=retrieved,
            answer=ans,
            retrieval_latency_ms=round(ret_ms, 1),
            generation_latency_ms=round(gen_ms, 1),
            end_to_end_latency_ms=round(ret_ms + gen_ms, 1),
        )


# ---------- Smoke test ----------
if __name__ == "__main__":
    rag = RAGPipeline(corpus_dir="corpus", top_k=4)
    rag.build_index()
    demo_q = "What does PSI measure in drift detection?"
    print(f"\n[query] {demo_q}")
    res = rag.answer(demo_q)
    print(f"\n[retrieved top-{len(res.retrieved)}]:")
    for r in res.retrieved:
        print(f"  - {r.chunk.chunk_id}  score={r.score:.3f}")
    print(f"\n[answer]\n{res.answer}")
    print(f"\n[latency] retrieval={res.retrieval_latency_ms} ms  "
          f"generation={res.generation_latency_ms} ms  "
          f"end_to_end={res.end_to_end_latency_ms} ms")
