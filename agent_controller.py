"""
Multi-Tool Agent Controller -- Milestone 6, Part 2

Architecture:
  - Two tools registered in a Tool Registry:
      1. retriever  : reuses RAGPipeline from Part 1 (semantic search over MLOps corpus)
      2. summarizer : LLM-based summarization with bullet-point output
  - Controller asks Mistral-7B-Instruct to choose which tool to call (JSON output),
    executes the chosen tool, optionally chains a second tool, then produces a final answer.
  - Every decision (tool choice + reasoning) is logged to an AgentTrace and saved
    as a JSON file in agent_traces/ so the decision logic is fully observable.

Design notes:
  - We bound max_steps=2 to keep latency manageable on CPU/Metal-served 7B models.
  - The controller prompt is structured: it MUST reply with a JSON object
    {tool, tool_input, reasoning}. We parse defensively and fall back to retriever
    if parsing fails.
"""

import os
import re
import json
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Callable, Optional

import ollama
from rag_pipeline import RAGPipeline, RetrievedChunk

LLM_MODEL = "mistral:7b-instruct"


# ------------------------------------------------------------------ Tool layer
@dataclass
class ToolResult:
    tool_name: str
    output: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


class Tool:
    """Minimal tool interface: name, description (used by controller for selection),
    and a callable. Description is what the LLM sees when deciding which tool to use."""
    def __init__(self, name: str, description: str, fn: Callable[[str], ToolResult]):
        self.name = name
        self.description = description
        self.fn = fn

    def run(self, tool_input: str) -> ToolResult:
        t0 = time.perf_counter()
        result = self.fn(tool_input)
        result.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        result.tool_name = self.name
        return result


# ------------------------------------------------------------------ Tool 1: retriever
def make_retriever_tool(rag: RAGPipeline, k: int = 3) -> Tool:
    def _retrieve(query: str) -> ToolResult:
        retrieved, _ = rag.retrieve(query, k=k)
        formatted = "\n\n".join(
            f"[{r.chunk.doc_id}] (score={r.score:.3f})\n{r.chunk.text}"
            for r in retrieved
        )
        return ToolResult(
            tool_name="retriever",
            output=formatted,
            metadata={
                "n_results": len(retrieved),
                "top_doc": retrieved[0].chunk.doc_id if retrieved else None,
                "top_score": round(retrieved[0].score, 3) if retrieved else None,
                "retrieved_doc_ids": [r.chunk.doc_id for r in retrieved],
            },
        )
    return Tool(
        name="retriever",
        description=(
            "Use this tool to look up factual information about MLOps topics "
            "(Docker, Kubernetes, MLflow, FastAPI, Prometheus/Grafana, CI/CD, "
            "feature stores, drift monitoring). Input: a natural-language question "
            "or search query. Output: relevant passages from the knowledge base."
        ),
        fn=_retrieve,
    )


# ------------------------------------------------------------------ Tool 2: summarizer
def make_summarizer_tool() -> Tool:
    SUMMARIZER_SYSTEM = (
        "You are a precise summarizer. Given a passage of text, produce a tight "
        "bullet-point summary (3-5 bullets, one short sentence each). Do not add "
        "facts that are not in the passage. Do not editorialize."
    )
    def _summarize(text: str) -> ToolResult:
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SUMMARIZER_SYSTEM},
                {"role": "user", "content": f"Summarize:\n\n{text}"},
            ],
            options={"temperature": 0.1, "num_predict": 220},
        )
        return ToolResult(
            tool_name="summarizer",
            output=resp["message"]["content"].strip(),
            metadata={"input_chars": len(text)},
        )
    return Tool(
        name="summarizer",
        description=(
            "Use this tool to compress a long passage of text into a concise "
            "bullet-point summary. Input: a chunk of text (typically the output "
            "of the retriever tool). Output: 3-5 bullet points capturing the key facts."
        ),
        fn=_summarize,
    )


# ------------------------------------------------------------------ Trace
@dataclass
class AgentStep:
    step_idx: int
    decision_reasoning: str
    chosen_tool: str
    tool_input: str
    tool_output: str
    tool_metadata: Dict[str, Any]
    tool_latency_ms: float

@dataclass
class AgentTrace:
    task_id: str
    task: str
    steps: List[AgentStep]
    final_answer: str
    total_latency_ms: float
    success: Optional[bool] = None         # filled in by eval harness if labelled

    def to_dict(self):
        return {
            "task_id": self.task_id,
            "task": self.task,
            "steps": [asdict(s) for s in self.steps],
            "final_answer": self.final_answer,
            "total_latency_ms": self.total_latency_ms,
            "success": self.success,
        }


# ------------------------------------------------------------------ Controller
class AgentController:
    """LLM-driven controller. At each step it asks Mistral to pick a tool and emit
    a JSON decision. Bounded by max_steps to control latency."""

    PLANNER_SYSTEM = (
        "You are a tool-using agent controller. You must answer the user's task by "
        "selecting tools from this list:\n\n{tool_descriptions}\n\n"
        "On each turn, output ONLY a JSON object on a single line with these keys:\n"
        '  {{"tool": "<tool_name>", "tool_input": "<string passed to the tool>", '
        '"reasoning": "<one sentence: why this tool now>"}}\n'
        "Special tool name 'finish' means you have enough information; tool_input "
        "should then be your final answer to the user. Do not output anything except "
        "the JSON object. No backticks, no commentary."
    )

    def __init__(self, tools: List[Tool], max_steps: int = 2):
        self.tools = {t.name: t for t in tools}
        self.max_steps = max_steps
        self.tool_descriptions = "\n".join(
            f"- {t.name}: {t.description}" for t in tools
        )

    # -------- decision parsing --------
    def _parse_decision(self, raw: str) -> Dict[str, str]:
        """Extract the first JSON object from an LLM response. Tolerant to backticks
        and stray prose."""
        # strip code fences if model added them
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
        # find the first {...} block
        match = re.search(r"\{.*?\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"no JSON object found in: {raw!r}")
        obj = json.loads(match.group(0))
        for key in ("tool", "tool_input", "reasoning"):
            obj.setdefault(key, "")
        return obj

    def _ask_planner(self, task: str, history: List[AgentStep]) -> Dict[str, str]:
        sys_prompt = self.PLANNER_SYSTEM.format(tool_descriptions=self.tool_descriptions)
        history_text = ""
        if history:
            history_text = "\n\nPrevious steps:\n" + "\n".join(
                f"step {s.step_idx}: chose '{s.chosen_tool}' with input "
                f"'{s.tool_input[:80]}...'\n  -> result: {s.tool_output[:200]}..."
                for s in history
            )
        user_prompt = (
            f"Task: {task}{history_text}\n\n"
            f"What is the next single tool call? Respond with ONLY the JSON object."
        )
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            options={"temperature": 0.0, "num_predict": 200},
        )
        raw = resp["message"]["content"]
        try:
            return self._parse_decision(raw)
        except Exception as e:
            # fallback: assume retriever, log the parse error in reasoning
            return {
                "tool": "retriever",
                "tool_input": task,
                "reasoning": f"[fallback] could not parse planner output ({e}); defaulting to retriever",
            }

    # -------- main loop --------
    def run(self, task_id: str, task: str) -> AgentTrace:
        t0 = time.perf_counter()
        steps: List[AgentStep] = []
        final_answer = ""

        for i in range(self.max_steps):
            decision = self._ask_planner(task, steps)
            tool_name = decision["tool"].strip().lower()

            # finish branch
            if tool_name == "finish":
                final_answer = decision["tool_input"].strip()
                steps.append(AgentStep(
                    step_idx=i,
                    decision_reasoning=decision["reasoning"],
                    chosen_tool="finish",
                    tool_input=final_answer,
                    tool_output="(no tool executed; agent declared completion)",
                    tool_metadata={},
                    tool_latency_ms=0.0,
                ))
                break

            # unknown tool branch -> coerce to retriever
            if tool_name not in self.tools:
                decision["reasoning"] += f" [coerced unknown tool '{tool_name}' -> 'retriever']"
                tool_name = "retriever"

            tool = self.tools[tool_name]
            # heuristic: if agent tries to summarize but passed a tiny stub
            # (common failure where the LLM passes a filename instead of text),
            # fall back to the previous tool\'s output as the summarizer input.
            tool_input = decision["tool_input"]
            if tool_name == "summarizer" and len(tool_input) < 80 and steps:
                tool_input = steps[-1].tool_output
                decision["reasoning"] += " [auto-filled summarizer input from previous step output]"
            result = tool.run(tool_input)
            steps.append(AgentStep(
                step_idx=i,
                decision_reasoning=decision["reasoning"],
                chosen_tool=tool_name,
                tool_input=tool_input,
                tool_output=result.output,
                tool_metadata=result.metadata,
                tool_latency_ms=result.latency_ms,
            ))

        # if loop ended without an explicit finish, synthesize a final answer
        if not final_answer:
            final_answer = self._synthesize_final(task, steps)

        return AgentTrace(
            task_id=task_id,
            task=task,
            steps=steps,
            final_answer=final_answer,
            total_latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    def _synthesize_final(self, task: str, steps: List[AgentStep]) -> str:
        """Last-mile call: ask the LLM to write a grounded final answer using all
        tool outputs gathered so far. Cites source filenames if any appear."""
        evidence = "\n\n".join(
            f"[step {s.step_idx} via {s.chosen_tool}] {s.tool_output}" for s in steps
        )
        sys_prompt = (
            "You are an MLOps assistant. Using ONLY the evidence collected by the "
            "tools below, write a concise final answer (2-5 sentences). Cite source "
            "filenames in square brackets when they appear in the evidence. If the "
            "evidence is insufficient, say so plainly."
        )
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Task: {task}\n\nEvidence:\n{evidence}\n\nFinal answer:"},
            ],
            options={"temperature": 0.1, "num_predict": 220},
        )
        return resp["message"]["content"].strip()


# ------------------------------------------------------------------ Smoke test
if __name__ == "__main__":
    rag = RAGPipeline(corpus_dir="corpus", top_k=3)
    rag.build_index()

    tools = [make_retriever_tool(rag, k=3), make_summarizer_tool()]
    agent = AgentController(tools=tools, max_steps=2)

    demo_task = "Find what MLflow does and give me a short bullet-point summary."
    print(f"\n[smoke task] {demo_task}\n")
    trace = agent.run("smoke", demo_task)
    for s in trace.steps:
        print(f"--- step {s.step_idx} ---")
        print(f"reasoning: {s.decision_reasoning}")
        print(f"tool: {s.chosen_tool}  input: {s.tool_input[:120]}")
        print(f"output (first 200 chars): {s.tool_output[:200]}")
        print(f"latency: {s.tool_latency_ms} ms\n")
    print(f"[final answer]\n{trace.final_answer}")
    print(f"\n[total latency] {trace.total_latency_ms} ms")
