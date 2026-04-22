# RAG Evaluation — Per-Query Results

top-k = 4, embedder = all-MiniLM-L6-v2, generator = mistral:7b-instruct

| ID | Category | P@k | R@k | Hit@k | Retrieval ms | Generation ms |
|----|----------|-----|-----|-------|--------------|---------------|
| Q1 | factual | 0.25 | 1.00 | 1.00 | 17 | 11746 |
| Q2 | factual | 0.25 | 1.00 | 1.00 | 252 | 8601 |
| Q3 | definition | 0.25 | 1.00 | 1.00 | 238 | 7444 |
| Q4 | factual | 0.25 | 1.00 | 1.00 | 212 | 8723 |
| Q5 | definition | 0.25 | 1.00 | 1.00 | 401 | 11443 |
| Q6 | factual | 0.25 | 1.00 | 1.00 | 244 | 7926 |
| Q7 | multi-hop | 0.25 | 1.00 | 1.00 | 213 | 14470 |
| Q8 | cross-doc | 0.50 | 1.00 | 1.00 | 195 | 15957 |
| Q9 | out-of-scope | 0.00 | 1.00 | 1.00 | 226 | 9316 |
| Q10 | paraphrased | 0.25 | 1.00 | 1.00 | 148 | 17773 |

## Macro averages
- Precision@4: **0.250**
- Recall@4: **1.000**
- Hit@4: **1.000**

## Latency (ms)
- Retrieval  : mean 214.5, median 219.4, max 400.9
- Generation : mean 11340.0, median 10379.6, max 17772.9
- End-to-end : mean 11554.6, median 10652.3, max 17920.7