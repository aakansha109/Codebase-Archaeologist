import argparse
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from archaeologist.config import settings
from archaeologist.query.retriever import CodebaseRetriever
from archaeologist.query.synthesizer import CodeArchaeologistSynthesizer
from archaeologist.store.vector_store import HybridVectorStore


# Hand-curated 15-query architectural benchmark with ground-truth files and symbols
# for the Codebase Archaeologist repository. Queries intentionally avoid verbatim
# private symbol names where possible to test semantic + hybrid retrieval quality.
DEFAULT_ARCHAEOLOGIST_BENCHMARK: List[Dict[str, Any]] = [
    {
        "query": "How does Redis caching invalidate stale answers when new commits are pushed?",
        "expected_files": ["redis_cache.py", "retriever.py"],
        "expected_symbols": ["build_cache_key", "RedisQueryCache", "get_cache_context"],
    },
    {
        "query": "How does fixed-window API rate limiting protect the query endpoint?",
        "expected_files": ["redis_cache.py", "server.py"],
        "expected_symbols": ["check_rate_limit", "query_codebase"],
    },
    {
        "query": "How does line-range git blame trace function commit history?",
        "expected_files": ["git_extractor.py", "retriever.py"],
        "expected_symbols": ["get_chunk_lineage", "retrieve"],
    },
    {
        "query": "How are Python classes, functions, and methods parsed via AST?",
        "expected_files": ["ast_parser.py"],
        "expected_symbols": ["_parse_python", "ASTCodeParser"],
    },
    {
        "query": "How are curly-brace languages like TypeScript, Go, and Rust chunked without infinite loops?",
        "expected_files": ["ast_parser.py"],
        "expected_symbols": ["_parse_brace_language", "_find_block_boundary"],
    },
    {
        "query": "How does Qdrant handle connection reset errors and fall back to local storage?",
        "expected_files": ["vector_store.py"],
        "expected_symbols": ["_upsert_points_resilient", "_create_client", "HybridVectorStore"],
    },
    {
        "query": "How does Reciprocal Rank Fusion merge dense embeddings and BM25 scores before reranking?",
        "expected_files": ["vector_store.py"],
        "expected_symbols": ["search", "rerank"],
    },
    {
        "query": "How does Hypothetical Document Embeddings expand natural language questions into code snippets?",
        "expected_files": ["retriever.py"],
        "expected_symbols": ["hyde_expand_query", "retrieve"],
    },
    {
        "query": "How are caller and callee cross-references constructed across parsed modules?",
        "expected_files": ["dependency_graph.py"],
        "expected_symbols": ["CodeDependencyGraph", "build_graph", "get_related_symbols"],
    },
    {
        "query": "How is codebase technical debt risk score computed from chunk sizes and churn hotspots?",
        "expected_files": ["health_auditor.py"],
        "expected_symbols": ["CodebaseHealthAuditor", "analyze_health"],
    },
    {
        "query": "How are Mermaid component architecture diagrams generated from indexed symbols?",
        "expected_files": ["synthesizer.py"],
        "expected_symbols": ["generate_architecture_diagram", "CodeArchaeologistSynthesizer"],
    },
    {
        "query": "How does Supabase store code chunks and persist past user question history?",
        "expected_files": ["supabase_store.py"],
        "expected_symbols": ["SupabaseVectorStore", "ingest_chunks", "save_query_history"],
    },
    {
        "query": "How are Markdown and HTML archaeological technical reports exported?",
        "expected_files": ["report_exporter.py"],
        "expected_symbols": ["ArchaeologicalReportExporter", "generate_markdown_report", "generate_html_report"],
    },
    {
        "query": "How does the semantic diff explainer summarize differences between two commits?",
        "expected_files": ["synthesizer.py", "git_extractor.py"],
        "expected_symbols": ["explain_diff", "get_file_diff"],
    },
    {
        "query": "How are oversized repository files skipped and excluded directories filtered during ingestion?",
        "expected_files": ["retriever.py"],
        "expected_symbols": ["ingest_repository", "CodebaseRetriever"],
    },
]


class RAGEvaluator:
    """Evaluates retrieval quality (Precision@k, Recall@k, HitRate@k, MRR, latency) and ablations."""

    def __init__(self, retriever: Optional[CodebaseRetriever] = None, force_self_repo: bool = False):
        self.force_self_repo = force_self_repo
        self._owns_temp_client = False
        self.retriever = retriever if (retriever is not None or force_self_repo) else CodebaseRetriever()
        self.synthesizer = CodeArchaeologistSynthesizer()

    def _ensure_indexed_for_eval(self) -> None:
        """Indexes the local repository into an isolated temp store when needed."""
        chunks = getattr(self.retriever.store, "chunks", {}) if self.retriever else {}
        if chunks and not self.force_self_repo:
            return

        repo_root = Path(__file__).resolve().parent.parent
        if not (repo_root / "src" / "archaeologist").exists():
            if self.retriever is None:
                self.retriever = CodebaseRetriever()
            return

        tmp_qdrant_dir = Path(tempfile.mkdtemp(prefix="arch_eval_qdrant_"))
        original_path = settings.QDRANT_PATH
        try:
            settings.QDRANT_PATH = tmp_qdrant_dir
            eval_store = HybridVectorStore(collection_name="eval_benchmark_col", force_local=True)
            eval_retriever = CodebaseRetriever(store=eval_store)
            eval_retriever.ingest_repository(str(repo_root))
            self.retriever = eval_retriever
            self._owns_temp_client = True
            self.force_self_repo = False
        finally:
            settings.QDRANT_PATH = original_path

    def close(self) -> None:
        """Cleanly closes underlying Qdrant client to avoid interpreter shutdown noise."""
        try:
            if self.retriever and getattr(self.retriever, "store", None):
                client = getattr(self.retriever.store, "client", None)
                if client and hasattr(client, "close"):
                    client.close()
        except Exception:
            pass

    def _is_self_repo(self) -> bool:
        chunks = getattr(self.retriever.store, "chunks", {})
        return any("archaeologist/" in c.file_path.replace("\\", "/") for c in chunks.values())

    def _build_dynamic_dataset(self, max_queries: int = 12) -> List[Dict[str, Any]]:
        """Builds ground-truth retrieval queries from docstrings/symbols for arbitrary external repos."""
        chunks = list(getattr(self.retriever.store, "chunks", {}).values())
        if not chunks:
            return DEFAULT_ARCHAEOLOGIST_BENCHMARK

        dataset: List[Dict[str, Any]] = []
        seen_files = set()

        # Pass 1: Prefer chunks with meaningful docstrings (avoids leaking exact symbol name)
        for chunk in chunks:
            if len(dataset) >= max_queries:
                break
            if not chunk.docstring or len(chunk.docstring.strip()) < 20:
                continue
            if chunk.file_path in seen_files:
                continue
            doc_first_line = chunk.docstring.strip().splitlines()[0].strip()
            # Strip exact symbol name from query text if present so semantic search is tested
            cleaned_doc = re.sub(rf"\b{re.escape(chunk.name)}\b", "this component", doc_first_line, flags=re.IGNORECASE)
            dataset.append({
                "query": f"Where is the logic that: {cleaned_doc}",
                "expected_files": [chunk.file_path],
                "expected_symbols": [chunk.name],
            })
            seen_files.add(chunk.file_path)

        # Pass 2: Fill remaining quota with diverse named symbols
        for chunk in chunks:
            if len(dataset) >= max_queries:
                break
            if chunk.file_path in seen_files or chunk.chunk_type in ("text_window", "module"):
                continue
            words = re.sub(r"([a-z])([A-Z])", r"\1 \2", chunk.name.replace("_", " ").replace(".", " ")).lower()
            if len(words.split()) < 2:
                continue
            dataset.append({
                "query": f"How is {words} implemented?",
                "expected_files": [chunk.file_path],
                "expected_symbols": [chunk.name],
            })
            seen_files.add(chunk.file_path)

        return dataset if dataset else DEFAULT_ARCHAEOLOGIST_BENCHMARK

    def _select_dataset(self, eval_dataset: Optional[List[Dict[str, Any]]]) -> tuple[List[Dict[str, Any]], str]:
        if eval_dataset:
            return eval_dataset, f"custom_{len(eval_dataset)}q"
        if self._is_self_repo():
            return DEFAULT_ARCHAEOLOGIST_BENCHMARK, f"codebase_archaeologist_{len(DEFAULT_ARCHAEOLOGIST_BENCHMARK)}q"
        dynamic = self._build_dynamic_dataset(max_queries=12)
        return dynamic, f"auto_self_eval_{len(dynamic)}q"

    @staticmethod
    def _is_chunk_relevant(result: Any, item: Dict[str, Any]) -> bool:
        expected_files = [f.lower() for f in item.get("expected_files", [])]
        expected_symbols = [s.lower() for s in item.get("expected_symbols", [])]
        expected_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]

        r_file = getattr(result, "file_path", "").replace("\\", "/").lower()
        r_name = getattr(result, "name", "").lower()

        if expected_files or expected_symbols:
            file_hit = any(ef in r_file for ef in expected_files)
            symbol_hit = any(es == r_name or es in r_name for es in expected_symbols)
            return file_hit or symbol_hit

        content_lower = f"{r_name} {getattr(result, 'content', '')}".lower()
        return any(kw in content_lower for kw in expected_keywords)

    @staticmethod
    def _compute_target_recall(results: List[Any], item: Dict[str, Any]) -> float:
        expected_files = [f.lower() for f in item.get("expected_files", [])]
        expected_symbols = [s.lower() for s in item.get("expected_symbols", [])]

        if expected_files or expected_symbols:
            # Recall measures how many expected file targets were surfaced in top-k
            targets = expected_files if expected_files else expected_symbols
            matched = 0
            for t in targets:
                if any(
                    t in getattr(r, "file_path", "").replace("\\", "/").lower()
                    or t in getattr(r, "name", "").lower()
                    for r in results
                ):
                    matched += 1
            return matched / len(targets)

        expected_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
        if not expected_keywords:
            return 1.0
        found = sum(
            1
            for kw in expected_keywords
            if any(
                kw in getattr(r, "content", "").lower() or kw in getattr(r, "name", "").lower()
                for r in results
            )
        )
        return found / len(expected_keywords)

    def _judge_faithfulness(self, query: str, answer: str, results: List[Any]) -> Optional[float]:
        """Optional Gemini-as-a-judge groundedness check (returns 0.0-1.0, or None if offline)."""
        if not self.synthesizer.llm or self.synthesizer.provider != "gemini" or not results:
            return None
        context = "\n\n".join(
            f"[{r.file_path}::{r.name}]\n{r.content[:600]}" for r in results
        )
        prompt = (
            "Rate from 1 to 5 how strictly grounded the Answer is in the Context (5 = every factual claim "
            "and symbol name is directly supported by Context, 1 = fabricated/unsupported). "
            "Respond with ONLY a single digit 1-5.\n\n"
            f"Question: {query}\n\nContext:\n{context}\n\nAnswer:\n{answer[:1500]}"
        )
        try:
            resp = self.synthesizer.llm.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
            )
            match = re.search(r"[1-5]", (resp.text or "").strip())
            if match:
                return round(int(match.group(0)) / 5.0, 4)
        except Exception:
            pass
        return None

    def evaluate_benchmark(
        self,
        eval_dataset: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 4,
        mode: str = "hybrid_rerank",
        use_hyde: bool = False,
        evaluate_faithfulness: bool = False,
    ) -> Dict[str, Any]:
        """Runs retrieval evaluation and returns precision, recall, HitRate@k, MRR, and latency."""
        self._ensure_indexed_for_eval()
        dataset, dataset_name = self._select_dataset(eval_dataset)

        precision_scores: List[float] = []
        recall_scores: List[float] = []
        reciprocal_ranks: List[float] = []
        hit_at_k_flags: List[float] = []
        latency_records: List[float] = []
        faithfulness_scores: List[float] = []
        per_query: List[Dict[str, Any]] = []

        for item in dataset:
            query = item["query"]
            t0 = time.perf_counter()
            if mode == "hybrid_rerank":
                results = self.retriever.retrieve(query, top_k=top_k, use_hyde=use_hyde, attach_lineage=False)
            else:
                results = self.retriever.retrieve(query, top_k=top_k, use_hyde=use_hyde, mode=mode, attach_lineage=False)
            latency = time.perf_counter() - t0
            latency_records.append(latency)

            if not results:
                precision_scores.append(0.0)
                recall_scores.append(0.0)
                reciprocal_ranks.append(0.0)
                hit_at_k_flags.append(0.0)
                per_query.append({
                    "query": query,
                    "precision": 0.0,
                    "recall": 0.0,
                    "rr": 0.0,
                    "hit": False,
                    "latency_ms": round(latency * 1000, 2),
                })
                continue

            relevant_flags = [self._is_chunk_relevant(r, item) for r in results]
            precision = sum(1 for flag in relevant_flags if flag) / len(results)
            recall = self._compute_target_recall(results, item)

            rr = 0.0
            for rank_idx, flag in enumerate(relevant_flags, start=1):
                if flag:
                    rr = 1.0 / rank_idx
                    break

            hit = 1.0 if any(relevant_flags) else 0.0
            precision_scores.append(precision)
            recall_scores.append(recall)
            reciprocal_ranks.append(rr)
            hit_at_k_flags.append(hit)

            if evaluate_faithfulness and len(faithfulness_scores) < 5:
                answer = self.synthesizer.synthesize(query, results)
                f_score = self._judge_faithfulness(query, answer, results)
                if f_score is not None:
                    faithfulness_scores.append(f_score)

            per_query.append({
                "query": query,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "rr": round(rr, 4),
                "hit": bool(hit),
                "latency_ms": round(latency * 1000, 2),
                "top_hit": f"{results[0].file_path}::{results[0].name}",
            })

        n = max(1, len(dataset))
        mean_precision = round(sum(precision_scores) / n, 4)
        mean_recall = round(sum(recall_scores) / n, 4)
        mean_mrr = round(sum(reciprocal_ranks) / n, 4)
        hit_rate = round(sum(hit_at_k_flags) / n, 4)
        mean_latency = round(sum(latency_records) / n, 4)
        sorted_lat = sorted(latency_records)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
        p95_latency_ms = round(sorted_lat[p95_idx] * 1000, 2) if sorted_lat else 0.0

        f1_score = round(
            2 * (mean_precision * mean_recall) / max(0.0001, (mean_precision + mean_recall)),
            4,
        )
        mean_faithfulness = (
            round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
            if faithfulness_scores
            else None
        )

        return {
            "eval_count": len(dataset),
            "dataset_name": dataset_name,
            "mode": mode,
            "top_k": top_k,
            "context_precision": mean_precision,
            "context_recall": mean_recall,
            "hit_rate_at_k": hit_rate,
            "mrr": mean_mrr,
            "rag_triad_f1": f1_score,
            "faithfulness_score": mean_faithfulness,
            "avg_latency_sec": mean_latency,
            "p95_latency_ms": p95_latency_ms,
            "per_query_results": per_query,
        }

    def run_ablation(
        self,
        eval_dataset: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 4,
        use_hyde: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Benchmarks BM25-only, Dense-only, Hybrid RRF, and Hybrid+Rerank on identical queries."""
        self._ensure_indexed_for_eval()
        modes = ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]
        report: Dict[str, Dict[str, Any]] = {}
        for mode in modes:
            report[mode] = self.evaluate_benchmark(
                eval_dataset=eval_dataset,
                top_k=top_k,
                mode=mode,
                use_hyde=use_hyde if mode == "hybrid_rerank" else False,
                evaluate_faithfulness=False,
            )
        return report

    @staticmethod
    def format_ablation_markdown(ablation_report: Dict[str, Dict[str, Any]]) -> str:
        """Formats ablation benchmark metrics as a clean Markdown table."""
        lines = [
            "| Retrieval Mode | Queries | HitRate@4 | Recall@4 | Precision@4 | MRR | Avg Latency |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        labels = {
            "bm25": "BM25 Only (Sparse)",
            "dense": "Dense Vectors Only",
            "hybrid_rrf": "Hybrid RRF (Dense + BM25)",
            "hybrid_rerank": "Hybrid RRF + Symbol Rerank",
        }
        for mode, m in ablation_report.items():
            lines.append(
                f"| {labels.get(mode, mode)} | {m['eval_count']} | "
                f"{m['hit_rate_at_k']*100:.1f}% | {m['context_recall']*100:.1f}% | "
                f"{m['context_precision']*100:.1f}% | {m['mrr']:.3f} | "
                f"{m['avg_latency_sec']*1000:.1f}ms |"
            )
        return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Codebase Archaeologist RAG Retrieval Benchmark")
    parser.add_argument("--ablation", action="store_true", help="Compare BM25 vs Dense vs Hybrid RRF vs Rerank")
    parser.add_argument("--top-k", type=int, default=4, help="Top-K chunks per query")
    parser.add_argument("--hyde", action="store_true", help="Enable HyDE query expansion (uses GEMINI_API_KEY)")
    parser.add_argument("--faithfulness", action="store_true", help="Score LLM faithfulness via Gemini judge")
    parser.add_argument("--use-cached", action="store_true", help="Evaluate against currently cached qdrant_db instead of fresh self-repo index")
    args = parser.parse_args()

    evaluator = RAGEvaluator(force_self_repo=not args.use_cached)
    try:
        if args.ablation:
            ablation = evaluator.run_ablation(top_k=args.top_k, use_hyde=args.hyde)
            print("\n--- Archaeological Retrieval Ablation Benchmark ---")
            print(evaluator.format_ablation_markdown(ablation))
        else:
            metrics = evaluator.evaluate_benchmark(
                top_k=args.top_k,
                use_hyde=args.hyde,
                evaluate_faithfulness=args.faithfulness,
            )
            print("\n--- Archaeological RAG Retrieval Benchmark ---")
            for k, v in metrics.items():
                if k != "per_query_results":
                    print(f"  {k}: {v}")
    finally:
        evaluator.close()
