"""
10 handcrafted RAG evaluation queries with ground-truth document labels.

Diversity coverage:
  - factual lookup (single doc, single fact)        : Q1, Q2, Q4, Q6
  - definition / "what is X"                         : Q3, Q5
  - multi-doc / cross-topic synthesis                : Q7, Q8
  - edge case (out-of-scope, should refuse)          : Q9
  - paraphrased / lexically distant                  : Q10
"""

QUERIES = [
    {
        "id": "Q1",
        "query": "What does PSI measure in drift detection and what threshold indicates significant drift?",
        "relevant_docs": ["08_drift_monitoring.txt"],
        "category": "factual",
    },
    {
        "id": "Q2",
        "query": "Which Kubernetes object is used to autoscale model inference pods based on CPU or custom metrics?",
        "relevant_docs": ["02_kubernetes.txt"],
        "category": "factual",
    },
    {
        "id": "Q3",
        "query": "What are the four main components of MLflow?",
        "relevant_docs": ["03_mlflow.txt"],
        "category": "definition",
    },
    {
        "id": "Q4",
        "query": "What ASGI server is typically used to run a FastAPI model server in production?",
        "relevant_docs": ["04_fastapi.txt"],
        "category": "factual",
    },
    {
        "id": "Q5",
        "query": "What is point-in-time correctness in a feature store and why does it matter?",
        "relevant_docs": ["07_feature_stores.txt"],
        "category": "definition",
    },
    {
        "id": "Q6",
        "query": "Which Prometheus metric type should be used to track request latency?",
        "relevant_docs": ["05_prometheus_grafana.txt"],
        "category": "factual",
    },
    {
        "id": "Q7",
        "query": "How do canary deployments and shadow deployments differ when releasing a new ML model?",
        "relevant_docs": ["06_cicd_ml.txt"],
        "category": "multi-hop",
    },
    {
        "id": "Q8",
        "query": "If I want to monitor a FastAPI model server with Prometheus, what library and metric types would I use?",
        "relevant_docs": ["04_fastapi.txt", "05_prometheus_grafana.txt"],
        "category": "cross-doc",
    },
    {
        "id": "Q9",
        "query": "What is the best hyperparameter optimizer for transformer pretraining on TPU pods?",
        "relevant_docs": [],   # out-of-scope: nothing in corpus
        "category": "out-of-scope",
    },
    {
        "id": "Q10",
        "query": "How can I package my ML app so it runs the same on my laptop and on a production server?",
        "relevant_docs": ["01_docker.txt"],
        "category": "paraphrased",
    },
]
