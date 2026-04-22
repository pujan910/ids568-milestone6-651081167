# IDS 568 Milestone 6 -- RAG Pipeline & Multi-Tool Agent

**Course:** IDS 568 / MLOps, Module 7
**NetID:** 651081167
**Total points:** 10 (5 RAG + 5 Agent)

A retrieval-augmented generation (RAG) pipeline and a multi-tool agent that
coordinates retrieval and summarization. Both components use the same
open-weight 7B instruct LLM served locally via Ollama.

## Architecture Overview

Part 1 RAG pipeline: DocumentLoader -> Chunker (120-word windows, 30 overlap) ->
Embedder (all-MiniLM-L6-v2, 384-dim, CPU) -> VectorStore (numpy dense, cosine,
FAISS IndexFlatIP-equivalent API) -> Generator (Ollama HTTP -> mistral:7b-instruct).

Part 2 Agent: AgentController uses mistral:7b-instruct as a JSON planner. It
chooses between two tools (retriever from Part 1, summarizer) with max_steps=2,
then calls a synthesizer for the final grounded answer. All decisions logged
to agent_traces/*.json.

Full diagram in rag_pipeline_diagram.md.

## Model Deployment

| Field                      | Value                                  |
|----------------------------|----------------------------------------|
| Model name                 | mistral:7b-instruct                    |
| Parameter class            | 7B (7.2B exact)                        |
| Quantization               | Q4_K_M (GGUF)                          |
| Serving stack              | Ollama 0.21.0, HTTP on localhost:11434 |
| Hardware                   | Apple M2 MacBook Air, 8 GB unified RAM |
| Typical generation latency | ~6-20 s per response                   |
| Embedder                   | sentence-transformers/all-MiniLM-L6-v2 |
| Vector store               | numpy (FAISS IndexFlatIP-equivalent)   |

No proprietary APIs. Everything runs locally.

## Setup Instructions

1. Install Ollama and pull the model:
brew install --cask ollama-app
open -a Ollama
ollama pull mistral:7b-instruct
curl -s http://localhost:11434/api/tags   # verify

2. Install Python deps:
pip install -r requirements.txt

3. Smoke test Part 1:
python rag_pipeline.py

## Usage Examples

Part 1 (RAG): `python rag_eval.py` runs 10 queries and writes eval_results.json
and rag_eval_table.md.

Part 2 (Agent): `python agent_controller.py` runs one demo task.
`python agent_eval.py` runs 10 multi-step tasks and writes per-task traces to
agent_traces/T01.json ... T10.json plus agent_eval_summary.md.

Programmatic RAG use:
```python
from rag_pipeline import RAGPipeline
rag = RAGPipeline(corpus_dir="corpus", top_k=4)
rag.build_index()
result = rag.answer("What does PSI measure in drift detection?")
print(result.answer)
```

Programmatic agent use:
```python
from rag_pipeline import RAGPipeline
from agent_controller import AgentController, make_retriever_tool, make_summarizer_tool
rag = RAGPipeline(corpus_dir="corpus", top_k=3); rag.build_index()
tools = [make_retriever_tool(rag, k=3), make_summarizer_tool()]
agent = AgentController(tools=tools, max_steps=2)
trace = agent.run("demo", "Summarize what MLflow does.")
print(trace.final_answer)
```

## Repository Layout
ids568-milestone6-651081167/
|-- rag_pipeline.py            # Part 1: RAG implementation
|-- rag_queries.py             # 10 evaluation queries
|-- rag_eval.py                # RAG evaluation harness
|-- rag_evaluation_report.md   # Part 1 evaluation report
|-- rag_pipeline_diagram.md    # Part 1 architecture diagram
|-- rag_eval_table.md          # Per-query RAG results
|-- eval_results.json          # Raw RAG results
|-- agent_controller.py        # Part 2: agent implementation
|-- agent_eval.py              # 10 agent tasks + grader
|-- agent_report.md            # Part 2 analysis
|-- agent_eval_summary.md      # Per-task agent results
|-- agent_traces/              # 10 JSON traces
|-- corpus/                    # 8 MLOps documents
|-- requirements.txt
`-- README.md

## Results at a Glance

RAG (Part 1): Recall@4 = 1.00, Hit@4 = 1.00, Precision@4 = 0.25 (ceiling-limited,
see report section 4). Retrieval ~5-15 ms, generation ~7-18 s. Q9 correctly
refused to hallucinate on an out-of-scope query.

Agent (Part 2): Tool-choice success 100% (10/10), retrieval/refusal success
90% (9/10; T09 is a grader-keyword miss, not an agent failure). Retriever
invoked 10/10 tasks, summarizer 5/10.

## Known Limitations

- Small corpus (8 docs / 25 chunks) -- stresses retrieval and grounding but not
  large-scale ANN performance.
- No reranker; single embedder; single chunking strategy.
- Quantized 7B model (Q4_K_M) trades quality for memory.
- Inference on CPU/Metal is the dominant cost (~95% of wall time).
- Agent grader uses keyword matching for refusal detection (T09 caveat in
  agent_report.md section 6).
- Ollama must be running before any script.
