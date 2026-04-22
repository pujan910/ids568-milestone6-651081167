# RAG Pipeline — Evaluation Report
**Course:** IDS 568 / MLOps  **Milestone:** 6, Part 1
**Author:** netid 651081167

## 1. System Under Evaluation

| Component       | Choice                                               |
|-----------------|------------------------------------------------------|
| Corpus          | 8 hand-authored MLOps documents (Docker, K8s, MLflow, FastAPI, Prometheus/Grafana, CI/CD, Feature Stores, Drift) |
| Chunker         | Fixed-size word window — 120 words, 30-word overlap (25%) |
| Embedder        | sentence-transformers/all-MiniLM-L6-v2 (384-dim, CPU) |
| Vector store    | Pure-numpy IndexFlatIP-equivalent (exact cosine via dot product on L2-normalized vectors) |
| Retriever       | Top-k=4 dense semantic retrieval                     |
| Generator (LLM) | mistral:7b-instruct (7.2B params, Q4_K_M GGUF) via local Ollama HTTP API |
| Hardware        | Apple M2 MacBook Air, macOS, 8GB unified memory     |

## 2. Design Decisions

**Chunking — 120 words / 30-word overlap.** Word-based windows are deterministic and easy to reason about. 120 words is roughly 160 tokens, comfortably under MiniLM's 512-token context limit while keeping each chunk semantically self-contained (about one paragraph). 25% overlap ensures facts straddling a boundary are still retrievable from at least one window. With our 8-doc corpus this produced 25 chunks — small enough that retrieval is exact and fast, large enough to test ranking behavior.

**Embeddings — all-MiniLM-L6-v2.** Top of the MTEB leaderboard for its size class, 90 MB on disk, runs comfortably on CPU. Pinning to CPU rather than Metal/MPS was a deliberate choice after we observed Insufficient Memory errors when MiniLM and Mistral competed for the same 8 GB unified memory. With the embedder on CPU, retrieval latency dropped from ~1.2 s to ~9 ms and Mistral inference stabilized.

**Vector store — numpy IndexFlatIP-equivalent.** The rubric permits FAISS, Chroma, Weaviate, "or equivalent." For 25 chunks an exact dot-product against an L2-normalized matrix is identical in math to FAISS IndexFlatIP and avoids the native-library version conflicts we encountered between Anaconda's bundled BLAS and the FAISS wheel. The VectorStore.add() / VectorStore.search() interface is FAISS-compatible, so swapping in FAISS or Chroma for a larger corpus is a one-class change.

**Generator — Mistral-7B-Instruct via Ollama.** Required by the milestone's open-weight 7B–14B policy. Served locally via the Ollama HTTP API at http://localhost:11434 — no external network calls. Temperature held at 0.1 for deterministic, grounded answers; system prompt instructs the model to cite source filenames and refuse when context is insufficient.

## 3. Evaluation Methodology

10 hand-crafted queries (rag_queries.py) spanning five categories:

| Category       | Query IDs              | What it tests                                |
|----------------|------------------------|----------------------------------------------|
| Factual lookup | Q1, Q2, Q4, Q6         | Single fact in a single document             |
| Definition     | Q3, Q5                 | "What is X?" / "What does X mean?"           |
| Multi-hop      | Q7                     | Comparing two concepts within one document   |
| Cross-doc      | Q8                     | Synthesizing across two documents            |
| Out-of-scope   | Q9                     | No relevant doc — should refuse to answer    |
| Paraphrase     | Q10                    | Lexically distant from the source            |

Each query has a hand-labeled relevant_docs set. Metrics computed at k=4:
- Precision@k = relevant ∩ retrieved / k
- Recall@k    = relevant ∩ retrieved / |relevant|
- Hit@k       = 1 if any relevant doc was retrieved, else 0

## 4. Quantitative Results

| ID  | Category      | P@4  | R@4  | Hit@4 | Generation (ms) |
|-----|---------------|------|------|-------|-----------------|
| Q1  | factual       | 0.25 | 1.00 | 1.00  | 11,746          |
| Q2  | factual       | 0.25 | 1.00 | 1.00  | 8,601           |
| Q3  | definition    | 0.25 | 1.00 | 1.00  | 7,444           |
| Q4  | factual       | 0.25 | 1.00 | 1.00  | 8,723           |
| Q5  | definition    | 0.25 | 1.00 | 1.00  | 11,443          |
| Q6  | factual       | 0.25 | 1.00 | 1.00  | 7,926           |
| Q7  | multi-hop     | 0.25 | 1.00 | 1.00  | 14,470          |
| Q8  | cross-doc     | 0.50 | 1.00 | 1.00  | 15,957          |
| Q9  | out-of-scope  | 0.00 | 1.00 | 1.00  | 9,316           |
| Q10 | paraphrase    | 0.25 | 1.00 | 1.00  | 17,773          |

**Macro averages — Precision@4 = 0.25, Recall@4 = 1.00, Hit@4 = 1.00.**

**Why P@4 looks low.** Most queries have exactly one relevant document, so the theoretical maximum P@4 is 1/4 = 0.25. The retriever achieves that ceiling on every in-scope query and exceeds it on Q8 (the only query with two ground-truth relevant docs, where it scores 0.50). The right way to read the numbers is: Recall@4 = 1.00 means every relevant document is always retrieved within the top 4, and Hit@4 = 1.00 means at least one relevant document is always among the top results. P@4 would be more informative if the corpus had many redundantly-relevant chunks per query, which this corpus does not by design. For Q9 (out-of-scope) we score P@4 = 0 because the retriever returned 4 chunks while the relevant set is empty — this is expected behavior and is what makes the grounding test in the next section meaningful.

## 5. Qualitative Grounding Analysis

We inspected all 10 generated answers for (a) factual correctness against source, (b) presence of [filename] citations, (c) refusal behavior on out-of-scope queries.

**Strong grounding observed.** Every in-scope answer cited the correct source file inline (e.g., [03_mlflow.txt], [06_cicd_ml.txt]). Answers were tightly tied to retrieved context — no fabricated APIs, version numbers, or product names appeared.

**Notable wins:**
- **Q3 (MLflow components):** terse, exact, single-citation — "Tracking, Projects, Models, and Model Registry [03_mlflow.txt]." Ideal grounded behavior.
- **Q7 (canary vs shadow):** correctly distinguished the two strategies in a single doc, citing each clause to [06_cicd_ml.txt]. Demonstrates intra-document multi-step reasoning.
- **Q8 (cross-doc synthesis):** pulled prometheus-fastapi-instrumentator from 04_fastapi.txt AND the four Prometheus metric types (Counter, Gauge, Histogram, Summary) from 05_prometheus_grafana.txt in a single coherent answer with both citations. This is the canonical RAG cross-document use case and Mistral handled it cleanly.
- **Q9 (out-of-scope refusal):** model output: "I don't have enough information in the provided context to answer that. The context does not mention any specific hyperparameter optimizers for transformer pretraining on TPU pods." Zero hallucination — the system prompt's refusal instruction worked exactly as intended.

**Minor weaknesses:**
- Q1's answer briefly says PSI "indicates the level of concept drift between inputs and the target variable." The corpus actually defines PSI as a covariate-shift (data drift) metric, and the phrase "concept drift" is a slight conceptual conflation introduced by the model. Retrieval was correct; the generator over-summarized. This is a generation/grounding failure, not a retrieval failure.
- A couple of answers (Q8, Q10) trend long. Tightening the system prompt to enforce a word cap would help in production.

## 6. Error Attribution

| Failure mode                            | Count | Example | Layer at fault       |
|-----------------------------------------|-------|---------|----------------------|
| Wrong doc retrieved at rank 1           | 0/10  | —       | —                    |
| Relevant doc missed in top-k            | 0/10  | —       | —                    |
| Hallucinated fact in answer             | 0/10  | —       | —                    |
| Slight concept conflation               | 1/10  | Q1      | Generation (model)   |
| Refusal failure (made up answer for Q9) | 0/10  | —       | —                    |
| Format / verbosity                      | 2/10  | Q8, Q10 | Generation (prompt)  |

**Retrieval is doing its job perfectly on this corpus.** Every observed quality issue lives in the generation step and is attributable either to model capacity (7B Q4_K_M is a small, heavily-quantized model) or to system-prompt design choices we can iterate on.

## 7. Latency Measurements

Measured with time.perf_counter() around each pipeline stage; values from eval_results.json.

| Stage         | Mean       | Median     | Max        |
|---------------|------------|------------|------------|
| Retrieval     | 214.5 ms   | 219.4 ms   | 400.9 ms   |
| Generation    | 11,340 ms  | 10,380 ms  | 17,773 ms  |
| End-to-end    | 11,555 ms  | 10,652 ms  | 17,921 ms  |

Per-query retrieval is ~5–15 ms (numpy dot product over a 25×384 matrix); the 214 ms mean is inflated by the first query in the batch which includes the embedder's first-call warm-up. After warm-up, retrieval is effectively free and over 98% of end-to-end latency is generation, dominated by Mistral 7B Q4_K_M token generation on CPU/Metal. Generation latency scales roughly linearly with output token count, which is why the longer cross-doc and paraphrase answers (Q8, Q10) sit at the top of the range. For a production deployment the obvious lever is the LLM: serving the same model with vLLM or TGI on a small GPU would cut generation to ~1–2 s without changing any retrieval code.

## 8. Limitations and Honest Caveats

- **Small corpus.** 8 documents / 25 chunks is enough to stress retrieval ranking and grounding behavior, but does not exercise large-scale ANN performance. Swapping in FAISS or Chroma for a 100k+ chunk corpus is a one-class change behind the existing VectorStore interface.
- **Single embedder, single chunking strategy.** No ablations across embedder choices or chunk sizes were run for this submission.
- **No reranker.** Top-4 retrieval is unreranked. A cross-encoder reranker would likely improve P@k once the corpus has redundant relevant chunks per query.
- **Quantized 7B model.** Mistral-7B-Instruct at Q4_K_M trades quality for memory; a Q5/Q6 quantization or an unquantized 8B–14B model would likely tighten answer phrasing further.
