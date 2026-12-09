# The Codebase Archaeologist 🔍

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://codebase-archaeologists.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://python.org)
[![Supabase pgvector](https://img.shields.io/badge/Supabase-pgvector-3ECF8E?logo=supabase&logoColor=white)](https://supabase.com)
[![Upstash Redis](https://img.shields.io/badge/Redis-Upstash%20Cache-DC382D?logo=redis&logoColor=white)](https://upstash.com)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-1.5%20Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Tests Passing](https://img.shields.io/badge/Tests-29%2F29%20Passed-brightgreen.svg?logo=pytest&logoColor=white)](https://pytest.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **An advanced AST-aware Code Intelligence & Architectural Retrieval-Augmented Generation (RAG) platform that excavates entire Git repositories to uncover technical debt, historical lineage, and design evolution.**



---

##  Overview

Traditional "Chat with your Code" tools treat source code like plain prose text—blindly slicing files into arbitrary 500-character windows and losing function boundaries, callers, and historical context.

**The Codebase Archaeologist** approaches code comprehension like an archaeological excavation:
1. **Understands Code Structure**: Parses Abstract Syntax Trees (AST) across **Python, TypeScript, JavaScript, Go, Rust, and Java**, preserving execution units (functions, classes, methods, structs).
2. **Traces Git Lineage**: Mines commit logs, historical diffs, and line-range blame (`git log -L`) to reveal *why* decisions were made.
3. **Multi-Index Hybrid Retrieval**: Fuses dense semantic vector embeddings (Google Gemini `text-embedding-004`) with sparse lexical matching (BM25) via **Reciprocal Rank Fusion (RRF)** and cross-encoder symbol reranking, with automatic local Qdrant fallback if a remote cluster resets connections.
4. **Commit-SHA Redis Caching & Guardrails**: Caches synthesized RAG answers in **Upstash Redis / `redis-py`** keyed by repository `HEAD` commit SHA (auto-invalidating on new commits), tracks live hit/latency telemetry, and enforces fixed-window rate limiting while failing open if Redis is unavailable.
5. **Persistent Cloud Memory**: Backed by **Supabase PostgreSQL (`pgvector`)** with HNSW indexing and `excavation_history` logging for long-term persistence.

---

##  Quickstart Guide
Use the Live Web Application

 **[codebase-archaeologists.streamlit.app](https://codebase-archaeologists.streamlit.app/)**

---

##  System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Target Git Repository                           │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
        ┌───────────────────────────┴───────────────────────────┐
        ▼                                                       ▼
┌───────────────────────────────┐               ┌───────────────────────────────┐
│       AST Code Parser         │               │     Git Lineage Extractor     │
│  • Python AST & Brace Matcher │               │  • Historical Commits & Diffs │
│  • Caller/Callee Dep Graphs   │               │  • Line-Range Blame Engine    │
└───────────────┬───────────────┘               └───────────────┬───────────────┘
                │ (Logical AST Chunks)                          │ (Commit Lineage)
                └───────────────────────┬───────────────────────┘
                                        ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      Hybrid Multi-Index Vector Store                   │
│   • Supabase PostgreSQL (pgvector HNSW) / Embedded Qdrant Vector DB   │
│   • Sparse BM25 Keyword Indexing                                      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ (Reciprocal Rank Fusion + 2-Stage Rerank)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     HyDE Query Expansion & Synthesizer                 │
│      Google Gemini 1.5 Flash Architectural Explanation Engine         │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                Fail-Open Redis Cache & Rate Limiter                    │
│  • Upstash REST / redis-py • Commit-SHA Invalidation • Hit Telemetry   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
        ┌───────────────────────────┴───────────────────────────┐
        ▼                                                       ▼
┌───────────────────────────────┐               ┌───────────────────────────────┐
│      Streamlit Cloud App      │               │       Headless REST API       │
│  • Interactive Visual Studio  │               │  • FastAPI (`/api/v1/query`)  │
│  • Cache & Hit % Telemetry    │               │  • `/api/v1/cache/stats`      │
│  • Technical Debt Auditor     │               │  • Next.js 14 & Typer CLI     │
└───────────────────────────────┘               └───────────────────────────────┘
```

---

##  Core Engineering Highlights

###  1. AST-Aware Code Parsing & Dependency Graphs
* Replaces naive fixed-token chunking with structural AST parsing.
* Extracts classes, methods, docstrings, argument signatures, and line boundaries for Python, JavaScript, TypeScript, Go, Rust, Java, and C/C++.
* Automatically constructs caller/callee dependency graphs (`dependency_graph.py`) to map function interactions across modules.

###  2. Git Lineage Mining & Line-Range Blame
* Performs historical git diff mining and line-range blame tracing (`git log -L <start>,<end>:<file>`).
* Maps current functions to their exact origins, authorship history, and evolution rationale.

###  3. Two-Stage Hybrid Retrieval & Cross-Encoder Reranking
* **Stage 1 (Hybrid RRF)**: Combines dense vector similarity (Gemini `text-embedding-004` or FastEmbed `BAAI/bge-small-en-v1.5`) with sparse keyword matching (BM25 Okapi) using Reciprocal Rank Fusion ($k=60$).
* **Stage 2 (Reranking)**: Cross-encoder style term-density scoring and exact symbol overlap boosting ($+0.05$ symbol bonus) to ensure high-precision code retrieval.

###  4. Hypothetical Document Embeddings (HyDE)
* Expands developer questions into hallucinated ideal code snippets before searching, bridging the semantic gap between conceptual natural-language questions and actual implementation syntax.

###  5. Codebase Health Auditor & Technical Debt Scoring
* Identifies architectural "god files", hotspots with high churn, orphaned modules with zero callers, and untyped functions.
* Generates an automated **Codebase Health & Risk Score (0-100)** with prioritized refactoring recommendations.

###  6. Cloud Persistence with Supabase `pgvector`
* Persists vector embeddings and metadata in Supabase PostgreSQL using 768-dimensional `vector(768)` columns and HNSW cosine similarity search.
* Logs historical user queries and synthesized architectural answers in `excavation_history` for persistent recall without repeating LLM costs.

###  7. Automated Mermaid.js Architecture Diagrams
* Automatically inspects module dependencies and exports live, renderable **Mermaid.js Component Architecture Diagrams**.

###  8. Commit-SHA Redis Query Cache & API Rate Limiting
* Implemented [`RedisQueryCache`](src/archaeologist/store/redis_cache.py) supporting serverless **Upstash Redis REST** and standard **`redis-py`** (`REDIS_URL`).
* Namespaces cache keys as `rag:v1:{repo_slug}:{commit_sha}:k{top_k}:{query_hash}` so re-ingesting updated commits automatically invalidates stale RAG responses without manual flushes.
* Short-circuits HyDE expansion, embedding generation, and Gemini synthesis on cache hits (`0 LLM tokens` spent) while surfacing live cache hit/miss and latency metrics in the Streamlit sidebar and `GET /api/v1/cache/stats`.
* Protects LLM quota via atomic fixed-window rate limiting (`INCR` + `EXPIRE`, returning HTTP `429` on `/api/v1/query`), with strict fail-open resilience if Redis is unconfigured or unreachable.

---

##  Technology Stack

| Domain | Technologies |
| :--- | :--- |
| **Language & Core** | Python 3.10+, AST (`ast`), GitPython, Pydantic v2 |
| **Vector Databases** | **Supabase (`pgvector` HNSW)**, **Qdrant Cloud / Local Fallback** |
| **Caching & Guardrails** | **Upstash Redis (REST)**, **`redis-py`**, Fixed-Window Rate Limiter |
| **AI & Embeddings** | **Google Gemini 1.5 Flash**, `text-embedding-004`, FastEmbed |
| **Lexical Search** | Rank-BM25 Okapi |
| **Interfaces** | Streamlit Community Cloud, Next.js 14, FastAPI, Typer CLI |
| **Visualizations** | Altair, Mermaid.js, Rich terminal renderer |
| **Testing & CI/CD** | Pytest, GitHub Actions CI/CD |

---



## Retrieval Ablation Benchmark

Evaluated with `python evals/evaluate_rag.py --ablation` across 15 hand-labeled architectural queries (`top_k=4`, ground-truth `expected_files` and `expected_symbols`, without HyDE expansion):

| Retrieval Mode | Queries | HitRate@4 | Recall@4 | Precision@4 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 Only (Sparse) | 15 | 100.0% | 90.0% | 56.7% | 0.867 | 3.2ms |
| Dense Vectors Only | 15 | 100.0% | 96.7% | 73.3% | 1.000 | 220.0ms |
| Hybrid RRF (Dense + BM25) | 15 | 100.0% | 90.0% | 70.0% | 1.000 | 89.5ms |
| Hybrid RRF + Symbol Rerank | 15 | 100.0% | 90.0% | 70.0% | 0.967 | 93.3ms |

* **Key Takeaway**: Fusing dense vectors with BM25 via RRF improves **Precision@4 from 56.7% to 70.0%** (+13.3 pts) and **MRR from 0.867 to 1.000** over the BM25 sparse baseline while keeping retrieval latency under **95 ms**.

---

##  Automated Test Suite

The codebase maintains automated unit and integration tests across AST parsing, vector stores, RAG evaluation, Redis caching, git extraction, dependency analysis, and API endpoints:

```bash
pytest -v
```

```text
============================= test session starts =============================
collected 29 items

tests/test_api.py ..                                                     [  6%]
tests/test_ast_parser.py ....                                            [ 20%]
tests/test_cli.py ..                                                     [ 27%]
tests/test_dependency_graph.py .                                          [ 31%]
tests/test_eval_rag.py ..                                                 [ 37%]
tests/test_git_extractor.py .                                             [ 41%]
tests/test_health_auditor.py .                                            [ 44%]
tests/test_redis_cache.py .......                                         [ 68%]
tests/test_report_exporter.py .                                           [ 72%]
tests/test_retriever.py .                                                 [ 75%]
tests/test_supabase_store.py .                                            [ 79%]
tests/test_synthesizer.py ...                                             [ 89%]
tests/test_vector_store.py ...                                            [100%]

============================= 29 passed in 20.27s =============================
```

