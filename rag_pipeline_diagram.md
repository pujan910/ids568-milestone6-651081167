# RAG Pipeline -- Architecture Diagram

## End-to-end data flow

INDEXING (one-time, offline)
----------------------------

  corpus/*.txt
       |
       v  (load .txt files)
  DocumentLoader  -->  dict {doc_id: text}
       |
       v  (split into 120-word windows, 30-word overlap)
  Chunker  -->  List[Chunk]   (8 docs --> 25 chunks)
       |
       v  (encode each chunk text)
  Embedder (all-MiniLM-L6-v2, 384-dim, CPU, L2-normalized)
       |
       v  (numpy matrix shape (25, 384) + chunk metadata)
  VectorStore (numpy)
    - matrix : np.ndarray (N, 384)
    - chunks : List[Chunk]
    - FAISS-compatible add()/search() API


QUERY-TIME (per request)
------------------------

  user query (str)
       |
       v  (encode)
  Embedder  -->  q_emb (1, 384)
       |
       v
  VectorStore.search(k=4)
    scores = matrix @ q_emb.T   (exact cosine similarity)
    argpartition top-k
       |
       v
  List[RetrievedChunk]  (4 items: chunk + score)        [retrieval_latency_ms]
       |
       v  (format prompt: system + context + question)
  Generator
    - system prompt: "cite sources, refuse if context is insufficient"
    - context block: "[doc_id] (score=X) <chunk text>"  x 4
    - question: <user query>
       |
       v  (ollama.chat)
  Ollama HTTP API  ->  localhost:11434
    - model: mistral:7b-instruct (7.2B, Q4_K_M GGUF)
    - temperature: 0.1
       |
       v                                                 [generation_latency_ms]
  grounded answer string with [doc_id] citations
       |
       v
  RAGResult(query, retrieved, answer,
            retrieval_ms, generation_ms, end_to_end_ms)  [end_to_end_latency_ms]


## Key components (mapped to code in rag_pipeline.py)

| Component        | Class             | Responsibility                                  |
|------------------|-------------------|-------------------------------------------------|
| Document loader  | DocumentLoader    | Read corpus/*.txt from disk                     |
| Chunker          | Chunker           | 120-word windows, 30-word overlap               |
| Embedder         | Embedder          | sentence-transformers all-MiniLM-L6-v2, CPU     |
| Vector store     | VectorStore       | numpy matrix + cosine search (FAISS-equivalent) |
| Generator        | Generator         | Ollama HTTP call to mistral:7b-instruct         |
| Orchestrator     | RAGPipeline       | build_index(), retrieve(), answer()             |


## Decision points

1. Chunk size & overlap -- fixed at 120 words / 30-word overlap (justified in evaluation report section 2). No dynamic re-chunking.
2. Top-k retrieval -- fixed k=4 at query time (configurable via RAGPipeline(top_k=...)).
3. Grounding refusal -- controlled by the system prompt; the generator is instructed to output "I don't have enough information in the provided context to answer that." when no retrieved chunk supports an answer (verified working on Q9 in the evaluation report).
4. Citation format -- generator instructed to cite source filenames in square brackets after each claim, e.g. [03_mlflow.txt].


## Data transformations summary

| Step | Input                          | Output                              | Where                |
|------|--------------------------------|-------------------------------------|----------------------|
| 1    | 8 .txt files                   | dict {doc_id: text}                 | DocumentLoader.load  |
| 2    | dict {doc_id: text}            | List[Chunk] (25 items)              | Chunker.chunk_corpus |
| 3    | List[str] of chunk texts       | np.ndarray (25, 384) L2-normalized  | Embedder.encode      |
| 4    | embeddings + chunks            | populated VectorStore               | VectorStore.add      |
| 5    | query str                      | np.ndarray (1, 384)                 | Embedder.encode      |
| 6    | query embedding                | List[RetrievedChunk] of size 4      | VectorStore.search   |
| 7    | query + retrieved chunks       | formatted prompt str                | Generator.generate   |
| 8    | prompt str                     | grounded answer with citations      | Ollama HTTP API      |
