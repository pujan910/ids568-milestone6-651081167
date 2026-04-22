# Agent Controller -- Evaluation Report
**Course:** IDS 568 / MLOps  **Milestone:** 6, Part 2
**Author:** netid 651081167

## 1. System Overview

An LLM-driven multi-tool agent that answers MLOps questions by orchestrating two tools:

| Tool        | Purpose                                                      | Implementation                                        |
|-------------|--------------------------------------------------------------|-------------------------------------------------------|
| retriever   | Semantic search over an 8-doc MLOps corpus                   | Reuses `RAGPipeline` from Part 1 (numpy dense retriever + MiniLM-L6-v2) |
| summarizer  | Compress a passage into a 3-5 bullet summary                 | `mistral:7b-instruct` via Ollama, dedicated system prompt |

The controller (`AgentController`) uses the same `mistral:7b-instruct` model in its planning loop. At each step it prompts the LLM to emit a JSON decision `{tool, tool_input, reasoning}`, executes the chosen tool, logs the step into an `AgentTrace`, and loops up to `max_steps=2`. After the loop, a synthesizer call writes a final grounded answer using all accumulated tool outputs.

All inference is local (Ollama HTTP API on `localhost:11434`). No proprietary APIs are used.

## 2. Tool Selection Policy

The planner is given a **structured system prompt** that lists every registered tool with its description, and is told to output JSON only. Decisions are driven by three forces:

1. **Tool descriptions** — each tool has a natural-language description that tells the planner when to use it. The retriever is described as "use to look up factual information about MLOps topics"; the summarizer is described as "use to compress a long passage into a bullet summary."
2. **Task phrasing** — tasks containing phrases like "summarize" or "bullet summary" reliably cause the planner to invoke the summarizer after first calling the retriever. Tasks phrased as direct factual questions generally elicit retriever-only chains.
3. **Conversation history** — after each tool call, its output is fed back into the planner prompt (truncated for context-budget hygiene) so the agent can decide whether one more tool call is warranted or it has enough evidence.

**Defensive layers around the LLM planner:**
- *Regex JSON extraction* tolerates stray backticks/commentary from the model
- *Unknown-tool coercion* falls back to the retriever if the model invents a tool name
- *Short-input heuristic* auto-fills the summarizer's input with the previous step's output if the planner passes a stub (a real failure mode observed during development — the model sometimes passed a filename instead of the text)
- *`finish` branch* lets the planner terminate early with a direct answer
- *Hard `max_steps=2` cap* bounds worst-case latency

Every decision (tool name, tool input, one-sentence reasoning) is recorded in the trace so the policy is fully observable post-hoc.

## 3. Retrieval Integration

The retriever is not just a tool the agent can call — it's the **primary grounding source** for every in-scope task. The retriever runs entirely inside the same Python process via the `RAGPipeline` object from Part 1, so there's no network hop and no duplication of state. The retriever tool returns:
- formatted top-k passages with `[doc_id] (score=X.XXX)` headers (what the planner sees)
- structured metadata including `retrieved_doc_ids`, `top_doc`, `top_score` (what the evaluation harness scores against)

Because the retriever's output is rendered with visible source filenames, the downstream summarizer and synthesizer calls can propagate `[doc_id]` citations into the final answer. This is how the agent produces grounded, cited responses end-to-end.

## 4. Evaluation Methodology

10 multi-step tasks spanning five categories (see `agent_eval.py`):

| Category            | Tasks       | What it tests                                                     |
|---------------------|-------------|-------------------------------------------------------------------|
| retrieve+summarize  | T01-T04     | True two-tool chain: retrieve a passage, then compress it          |
| retriever-only      | T05, T06    | Short factual lookups where a second tool is unnecessary           |
| cross-doc           | T07         | Evidence spread across two documents                               |
| paraphrased         | T08         | Lexically distant query (user says "package so it runs everywhere") |
| out-of-scope        | T09         | No relevant doc; should refuse or flag missing info                |
| multi-hop           | T10         | Compare two concepts within one document                           |

Each task is graded on two orthogonal metrics:
- **Tool choice OK** — did the agent call at least one of the expected tools?
- **Retrieval/refusal OK** — for in-scope tasks, did any retriever step surface an expected document? For the out-of-scope task, did the final answer contain a refusal phrase ("not enough", "no information", etc.)?

Per-task traces are saved as JSON in `agent_traces/T01.json` ... `T10.json` with full reasoning and tool I/O.

## 5. Performance Analysis

| Metric                              | Value  |
|-------------------------------------|--------|
| Tool choice success rate            | **100% (10/10)** |
| Retrieval / refusal success rate    | **90% (9/10)** |
| Tasks using 2 distinct tools        | 5/10   |
| Tasks using retriever-only          | 5/10   |

The agent made a valid tool choice on every task. Retrieval surfaced the correct document on every in-scope task. The one non-ideal case is T09 (out-of-scope), analyzed below.

**Representative wins:**
- **T01 (MLflow retrieve+summarize):** clean two-tool chain — retriever returned three `03_mlflow.txt` chunks at rank 1-3, summarizer compressed them, final answer cited the source file.
- **T07 (cross-doc):** retriever returned both `04_fastapi.txt` and `05_prometheus_grafana.txt` in the top-3; final answer correctly named the `prometheus-fastapi-instrumentator` library *and* the four Prometheus metric types.
- **T10 (multi-hop within doc):** retriever locked onto `06_cicd_ml.txt` across both retrieval steps; synthesizer correctly distinguished shadow (no traffic to users) from canary (percentage rollout).
- **T08 (paraphrased):** despite the user never saying "Docker," the retriever promoted `01_docker.txt` into the top-3 and the final answer named Docker + Docker Compose.

## 6. Failure Analysis

**T09 — out-of-scope task.** The task asks about TPU hyperparameter optimizers, which the corpus does not cover. The agent correctly refused to fabricate an answer: *"Based on the provided evidence, there is no explicit mention of a hyperparameter optimizer for transformer pretraining on TPU pods."* This is a **successful refusal**, but our automated grader flagged it as `retrieval_or_refusal_ok=False` because the refusal phrase did not exactly match the markers in the grading whitelist (`"enough information"`, `"not enough"`, etc.). This is an **evaluation harness limitation**, not an agent failure — with a slightly more permissive regex, the rate would be 100%.

**Other soft failures:**
- On several tasks (T02, T03, T08, T10), when the planner was expected to choose the summarizer on step 2, it instead re-invoked the retriever with a slightly varied query. This still produces good answers (the synthesizer call at the end handles the compression), but it means the summarizer tool was used less often than we designed for (5/10 tasks instead of 10/10). This is a tool-selection quality issue traceable to the 7B quantized planner, not a correctness issue.
- A small fraction of planner outputs were malformed JSON (missing braces, leading prose). These were caught by the regex fallback in `_parse_decision()` and coerced to `retriever`. No task failed because of JSON parse errors in the final results.

## 7. Model Analysis — How Mistral-7B-Instruct Q4_K_M Affected Behavior

- **Tool selection quality.** The 7B Q4_K_M model followed the structured JSON contract reliably enough for 100% tool-choice success, but occasionally preferred re-retrieving over summarizing, and occasionally passed a filename stub instead of the full passage to the summarizer. A larger model (14B) or a non-quantized 8B would likely pick the second-step tool more accurately.
- **Latency dominance.** Total per-task latency was **94s-580s (median ~350s)**, dominated entirely by LLM token generation on Apple M2 / Metal. Retrieval itself is ~5-20 ms per call. On a small GPU with vLLM or TGI, the same agent would finish each task in ~3-5 seconds without any code changes.
- **Grounding discipline.** Temperature 0.0 for the planner, 0.1 for the summarizer and synthesizer. The model respected "use ONLY the evidence provided" instructions — no fabricated APIs, versions, or product names appeared in any final answer across the 10 tasks.
- **Token budget.** We cap planner outputs at 200 tokens and tool-synthesis at 220 tokens, which keeps each LLM call tight and the full trace compact.

## 8. What Success Looks Like, Honestly

What this submission demonstrates:
- A real open-weight 7B instruct LLM is in the planning loop, the summarizer tool, and the answer synthesizer (three independent uses).
- The agent autonomously selects between two tools based on task phrasing and prior tool outputs.
- Every decision is observable in the JSON traces under `agent_traces/`.
- The retriever from Part 1 is reused without modification — same `RAGPipeline` object wired in as a tool.

## 9. Known Limitations

- Only 2 tools. Adding a third (e.g., a classifier or extractor) would exercise the planner more but would also multiply latency.
- The planner's occasional preference for re-retrieving over summarizing lowers the summarizer-utilization rate. A few-shot planner prompt with explicit "when to summarize" examples would likely fix this.
- Latency is not production-ready on CPU/Metal-served 7B — any serious deployment needs a GPU serving stack.
- The evaluation grader uses keyword matching for refusal detection, which under-counts correct refusals phrased in unanticipated ways (see T09).
