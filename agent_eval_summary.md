# Agent Evaluation -- Per-Task Summary

Tasks run: 10  |  Model: mistral:7b-instruct  |  max_steps=2  |  top_k=3

| ID  | Category            | Tools Used               | Tool OK | Retrieval/Refusal OK | Latency (ms) |
|-----|---------------------|--------------------------|---------|----------------------|--------------|
| T01 | retrieve+summarize  | retriever,summarizer     | Y       | Y                    | 94232         |
| T02 | retrieve+summarize  | retriever,retriever      | Y       | Y                    | 240081         |
| T03 | retrieve+summarize  | retriever,retriever      | Y       | Y                    | 203738         |
| T04 | retrieve+summarize  | retriever,summarizer     | Y       | Y                    | 564460         |
| T05 | retriever-only      | retriever,summarizer     | Y       | Y                    | 412449         |
| T06 | retriever-only      | retriever,summarizer     | Y       | Y                    | 579609         |
| T07 | cross-doc           | retriever,summarizer     | Y       | Y                    | 300423         |
| T08 | paraphrased         | retriever,retriever      | Y       | Y                    | 398427         |
| T09 | out-of-scope        | retriever,retriever      | Y       | N                    | 458865         |
| T10 | multi-hop           | retriever,retriever      | Y       | Y                    | 242251         |

## Aggregate
- Tool choice success rate: **100%**
- Retrieval/refusal success rate: **90%**
- Latency (ms): mean 349453.5, median 349424.8, min 94232.4, max 579608.9