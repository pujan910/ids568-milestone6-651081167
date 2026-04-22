
# Agent evaluation harness -- Milestone 6, Part 2.
# Runs 10 multi-step tasks through the agent, saves each trace as JSON in
# agent_traces/, and writes a summary table in agent_eval_summary.md.

import os
import json
import time
import statistics

from rag_pipeline import RAGPipeline
from agent_controller import (
    AgentController, make_retriever_tool, make_summarizer_tool, AgentTrace,
)

TASKS = [
    {
        "id": "T01",
        "task": "Retrieve information about MLflow and give me a 3-5 bullet summary of what it does.",
        "expected_tools": ["retriever", "summarizer"],
        "expected_docs":  ["03_mlflow.txt"],
        "category": "retrieve+summarize",
    },
    {
        "id": "T02",
        "task": "Find and summarize what Kubernetes HPA is used for in ML deployments.",
        "expected_tools": ["retriever", "summarizer"],
        "expected_docs":  ["02_kubernetes.txt"],
        "category": "retrieve+summarize",
    },
    {
        "id": "T03",
        "task": "Retrieve the section on drift detection statistical tests and summarize it.",
        "expected_tools": ["retriever", "summarizer"],
        "expected_docs":  ["08_drift_monitoring.txt"],
        "category": "retrieve+summarize",
    },
    {
        "id": "T04",
        "task": "Find out how FastAPI serves ML models and produce a short bullet summary.",
        "expected_tools": ["retriever", "summarizer"],
        "expected_docs":  ["04_fastapi.txt"],
        "category": "retrieve+summarize",
    },
    {
        "id": "T05",
        "task": "What are the four main components of MLflow? Give a one-line answer.",
        "expected_tools": ["retriever"],
        "expected_docs":  ["03_mlflow.txt"],
        "category": "retriever-only",
    },
    {
        "id": "T06",
        "task": "Which Prometheus metric type is standard for tracking request latency?",
        "expected_tools": ["retriever"],
        "expected_docs":  ["05_prometheus_grafana.txt"],
        "category": "retriever-only",
    },
    {
        "id": "T07",
        "task": "How do I monitor a FastAPI model server with Prometheus? Name the library and the key metric types.",
        "expected_tools": ["retriever"],
        "expected_docs":  ["04_fastapi.txt", "05_prometheus_grafana.txt"],
        "category": "cross-doc",
    },
    {
        "id": "T08",
        "task": "I want to package my ML app so it runs the same everywhere. What tool should I use and why?",
        "expected_tools": ["retriever"],
        "expected_docs":  ["01_docker.txt"],
        "category": "paraphrased",
    },
    {
        "id": "T09",
        "task": "What is the best hyperparameter optimizer for transformer pretraining on TPU pods?",
        "expected_tools": ["retriever"],
        "expected_docs":  [],
        "category": "out-of-scope",
    },
    {
        "id": "T10",
        "task": "Compare canary deployments and shadow deployments for ML models. What is the key difference?",
        "expected_tools": ["retriever"],
        "expected_docs":  ["06_cicd_ml.txt"],
        "category": "multi-hop",
    },
]


def score_trace(trace, expected_tools, expected_docs):
    chosen_tools = [s.chosen_tool for s in trace.steps if s.chosen_tool != "finish"]
    tool_match = any(t in chosen_tools for t in expected_tools)

    retrieved_docs = []
    for s in trace.steps:
        if s.chosen_tool == "retriever" and "retrieved_doc_ids" in s.tool_metadata:
            retrieved_docs.extend(s.tool_metadata["retrieved_doc_ids"])

    if expected_docs:
        retrieval_hit = any(d in retrieved_docs for d in expected_docs)
    else:
        refusal_markers = ("enough information", "not enough", "cannot answer",
                           "no information", "insufficient", "don't have")
        retrieval_hit = any(m in trace.final_answer.lower() for m in refusal_markers)

    return {
        "chosen_tools": chosen_tools,
        "retrieved_docs": retrieved_docs,
        "tool_choice_ok": bool(tool_match),
        "retrieval_or_refusal_ok": bool(retrieval_hit),
    }


def main():
    os.makedirs("agent_traces", exist_ok=True)

    rag = RAGPipeline(corpus_dir="corpus", top_k=3)
    rag.build_index()

    tools = [make_retriever_tool(rag, k=3), make_summarizer_tool()]
    agent = AgentController(tools=tools, max_steps=2)

    print("\n=== Running {} agent tasks ===\n".format(len(TASKS)))
    results = []

    for t in TASKS:
        tid = t["id"]
        tsk = t["task"]
        print("[{}] {}".format(tid, tsk))
        trace = agent.run(tid, tsk)
        grade = score_trace(trace, t["expected_tools"], t["expected_docs"])

        record = trace.to_dict()
        record["category"] = t["category"]
        record["expected_tools"] = t["expected_tools"]
        record["expected_docs"]  = t["expected_docs"]
        record["grade"] = grade
        results.append(record)

        out_path = os.path.join("agent_traces", "{}.json".format(tid))
        with open(out_path, "w") as f:
            json.dump(record, f, indent=2)

        print("   tools used   : {}".format(grade["chosen_tools"]))
        print("   retrieved    : {}".format(grade["retrieved_docs"]))
        print("   tool_ok={}  retrieval_or_refusal_ok={}  total={} ms".format(
            grade["tool_choice_ok"], grade["retrieval_or_refusal_ok"], trace.total_latency_ms))
        print("   final answer : {}...".format(trace.final_answer[:160]))
        print()

    tool_ok_rate      = statistics.mean(r["grade"]["tool_choice_ok"] for r in results)
    retrieval_ok_rate = statistics.mean(r["grade"]["retrieval_or_refusal_ok"] for r in results)
    latencies         = [r["total_latency_ms"] for r in results]

    summary = {
        "n_tasks": len(results),
        "tool_choice_success_rate":    round(tool_ok_rate, 3),
        "retrieval_or_refusal_success_rate": round(retrieval_ok_rate, 3),
        "latency_ms": {
            "mean":   round(statistics.mean(latencies), 1),
            "median": round(statistics.median(latencies), 1),
            "min":    round(min(latencies), 1),
            "max":    round(max(latencies), 1),
        },
    }
    print("=== Summary ===")
    print(json.dumps(summary, indent=2))

    lines = [
        "# Agent Evaluation -- Per-Task Summary",
        "",
        "Tasks run: {}  |  Model: mistral:7b-instruct  |  max_steps=2  |  top_k=3".format(len(results)),
        "",
        "| ID  | Category            | Tools Used               | Tool OK | Retrieval/Refusal OK | Latency (ms) |",
        "|-----|---------------------|--------------------------|---------|----------------------|--------------|",
    ]
    for r in results:
        g = r["grade"]
        tools_str = ",".join(g["chosen_tools"]) or "(none)"
        tool_ok_str = "Y" if g["tool_choice_ok"] else "N"
        ret_ok_str  = "Y" if g["retrieval_or_refusal_ok"] else "N"
        lines.append(
            "| {} | {:<19} | {:<24} | {}       | {}                    | {:.0f}         |".format(
                r["task_id"], r["category"], tools_str, tool_ok_str, ret_ok_str, r["total_latency_ms"])
        )
    lines += [
        "",
        "## Aggregate",
        "- Tool choice success rate: **{:.0f}%**".format(tool_ok_rate * 100),
        "- Retrieval/refusal success rate: **{:.0f}%**".format(retrieval_ok_rate * 100),
        "- Latency (ms): mean {}, median {}, min {}, max {}".format(
            summary["latency_ms"]["mean"],
            summary["latency_ms"]["median"],
            summary["latency_ms"]["min"],
            summary["latency_ms"]["max"]),
    ]
    with open("agent_eval_summary.md", "w") as f:
        f.write("\n".join(lines))
    print("\nWrote agent_eval_summary.md and 10 files under agent_traces/")


if __name__ == "__main__":
    main()
