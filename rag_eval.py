"""
RAG evaluation harness — Milestone 6, Part 1.

Computes:
  - precision@k, recall@k, hit@k per query
  - macro-averaged precision/recall/hit
  - per-stage latency stats (retrieval, generation, end-to-end)
  - per-query qualitative records (retrieved chunks, generated answer)

Outputs:
  - eval_results.json   : raw, machine-readable results
  - rag_eval_table.md   : human-readable summary table for the report
"""

import json
import statistics
from rag_pipeline import RAGPipeline
from rag_queries import QUERIES

K = 4   # top-k retrieval


def precision_at_k(retrieved_docs, relevant_docs, k):
    if k == 0:
        return 0.0
    top = retrieved_docs[:k]
    if not relevant_docs:                          # out-of-scope query
        return 1.0 if not top else 0.0             # ideally retriever returns nothing relevant
    hits = sum(1 for d in top if d in relevant_docs)
    return hits / k

def recall_at_k(retrieved_docs, relevant_docs, k):
    if not relevant_docs:
        return 1.0                                  # no ground truth to recall
    top = set(retrieved_docs[:k])
    hits = sum(1 for d in relevant_docs if d in top)
    return hits / len(relevant_docs)

def hit_at_k(retrieved_docs, relevant_docs, k):
    if not relevant_docs:
        return 1.0
    top = set(retrieved_docs[:k])
    return 1.0 if any(d in top for d in relevant_docs) else 0.0


def main():
    rag = RAGPipeline(corpus_dir="corpus", top_k=K)
    rag.build_index()

    results = []
    print(f"\n=== Running {len(QUERIES)} evaluation queries (top-k={K}) ===\n")

    for q in QUERIES:
        print(f"[{q['id']}] {q['query']}")
        res = rag.answer(q["query"], k=K)

        # dedup retrieved doc list, preserving rank order
        retrieved_docs = []
        for r in res.retrieved:
            if r.chunk.doc_id not in retrieved_docs:
                retrieved_docs.append(r.chunk.doc_id)

        prec = precision_at_k(retrieved_docs, q["relevant_docs"], K)
        rec  = recall_at_k(retrieved_docs,  q["relevant_docs"], K)
        hit  = hit_at_k(retrieved_docs,     q["relevant_docs"], K)

        record = {
            "id": q["id"],
            "query": q["query"],
            "category": q["category"],
            "relevant_docs": q["relevant_docs"],
            "retrieved_docs_ranked": retrieved_docs,
            "retrieved_chunks": [
                {"chunk_id": r.chunk.chunk_id, "score": round(r.score, 3)}
                for r in res.retrieved
            ],
            "answer": res.answer,
            "metrics": {
                f"precision@{K}": round(prec, 3),
                f"recall@{K}":    round(rec, 3),
                f"hit@{K}":       round(hit, 3),
            },
            "latency_ms": {
                "retrieval":  res.retrieval_latency_ms,
                "generation": res.generation_latency_ms,
                "end_to_end": res.end_to_end_latency_ms,
            },
        }
        results.append(record)

        print(f"   retrieved (ranked docs): {retrieved_docs}")
        print(f"   p@{K}={prec:.2f}  r@{K}={rec:.2f}  hit@{K}={hit:.2f}  "
              f"gen={res.generation_latency_ms:.0f}ms\n")

    # aggregates
    macro_prec = statistics.mean(r["metrics"][f"precision@{K}"] for r in results)
    macro_rec  = statistics.mean(r["metrics"][f"recall@{K}"]    for r in results)
    macro_hit  = statistics.mean(r["metrics"][f"hit@{K}"]       for r in results)
    ret_lat = [r["latency_ms"]["retrieval"]  for r in results]
    gen_lat = [r["latency_ms"]["generation"] for r in results]
    e2e_lat = [r["latency_ms"]["end_to_end"] for r in results]

    summary = {
        "k": K,
        "n_queries": len(results),
        "macro_metrics": {
            f"precision@{K}": round(macro_prec, 3),
            f"recall@{K}":    round(macro_rec, 3),
            f"hit@{K}":       round(macro_hit, 3),
        },
        "latency_ms": {
            "retrieval":  {"mean": round(statistics.mean(ret_lat), 1),
                           "median": round(statistics.median(ret_lat), 1),
                           "max": round(max(ret_lat), 1)},
            "generation": {"mean": round(statistics.mean(gen_lat), 1),
                           "median": round(statistics.median(gen_lat), 1),
                           "max": round(max(gen_lat), 1)},
            "end_to_end": {"mean": round(statistics.mean(e2e_lat), 1),
                           "median": round(statistics.median(e2e_lat), 1),
                           "max": round(max(e2e_lat), 1)},
        },
    }

    print("=== Summary ===")
    print(json.dumps(summary, indent=2))

    with open("eval_results.json", "w") as f:
        json.dump({"summary": summary, "per_query": results}, f, indent=2)
    print("\nWrote eval_results.json")

    # markdown summary table
    lines = [
        "# RAG Evaluation — Per-Query Results",
        "",
        f"top-k = {K}, embedder = all-MiniLM-L6-v2, generator = mistral:7b-instruct",
        "",
        "| ID | Category | P@k | R@k | Hit@k | Retrieval ms | Generation ms |",
        "|----|----------|-----|-----|-------|--------------|---------------|",
    ]
    for r in results:
        m = r["metrics"]
        l = r["latency_ms"]
        lines.append(
            f"| {r['id']} | {r['category']} | {m[f'precision@{K}']:.2f} | "
            f"{m[f'recall@{K}']:.2f} | {m[f'hit@{K}']:.2f} | "
            f"{l['retrieval']:.0f} | {l['generation']:.0f} |"
        )
    lines += [
        "",
        "## Macro averages",
        f"- Precision@{K}: **{macro_prec:.3f}**",
        f"- Recall@{K}: **{macro_rec:.3f}**",
        f"- Hit@{K}: **{macro_hit:.3f}**",
        "",
        "## Latency (ms)",
        f"- Retrieval  : mean {summary['latency_ms']['retrieval']['mean']}, "
        f"median {summary['latency_ms']['retrieval']['median']}, "
        f"max {summary['latency_ms']['retrieval']['max']}",
        f"- Generation : mean {summary['latency_ms']['generation']['mean']}, "
        f"median {summary['latency_ms']['generation']['median']}, "
        f"max {summary['latency_ms']['generation']['max']}",
        f"- End-to-end : mean {summary['latency_ms']['end_to_end']['mean']}, "
        f"median {summary['latency_ms']['end_to_end']['median']}, "
        f"max {summary['latency_ms']['end_to_end']['max']}",
    ]
    with open("rag_eval_table.md", "w") as f:
        f.write("\n".join(lines))
    print("Wrote rag_eval_table.md")


if __name__ == "__main__":
    main()
