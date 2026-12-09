from pathlib import Path
from git import Repo

from archaeologist.config import settings
from archaeologist.query.retriever import CodebaseRetriever
from archaeologist.store.vector_store import HybridVectorStore
from evals.evaluate_rag import RAGEvaluator


def _build_temp_repo(tmp_path: Path) -> Path:
    repo_dir = tmp_path / "eval_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Test Dev")
        cw.set_value("user", "email", "dev@example.com")

    (repo_dir / "auth.py").write_text(
        'def verify_jwt_token(token: str) -> bool:\n'
        '    """Validates signed JWT tokens and checks session expiration."""\n'
        '    return bool(token)\n'
    )
    (repo_dir / "billing.py").write_text(
        'def calculate_invoice_total(items):\n'
        '    """Computes total invoice amount across line items and taxes."""\n'
        '    return sum(items)\n'
    )
    repo.index.add(["auth.py", "billing.py"])
    repo.index.commit("Add auth and billing modules")
    return repo_dir


def test_rag_evaluator_ground_truth_and_ablation(tmp_path: Path, monkeypatch):
    repo_dir = _build_temp_repo(tmp_path)
    qdrant_dir = tmp_path / "qdrant_eval_db"
    monkeypatch.setattr(settings, "QDRANT_PATH", qdrant_dir)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    store = HybridVectorStore(collection_name="test_eval_col")
    retriever = CodebaseRetriever(store=store)
    retriever.ingest_repository(str(repo_dir))

    evaluator = RAGEvaluator(retriever=retriever)
    dataset = [
        {
            "query": "How does token validation check session expiration?",
            "expected_files": ["auth.py"],
            "expected_symbols": ["verify_jwt_token"],
        },
        {
            "query": "How is invoice amount summed across line items?",
            "expected_files": ["billing.py"],
            "expected_symbols": ["calculate_invoice_total"],
        },
    ]

    metrics = evaluator.evaluate_benchmark(eval_dataset=dataset, top_k=2, use_hyde=False)
    assert metrics["eval_count"] == 2
    assert metrics["hit_rate_at_k"] >= 0.5
    assert 0.0 <= metrics["mrr"] <= 1.0
    assert 0.0 <= metrics["context_precision"] <= 1.0
    assert 0.0 <= metrics["context_recall"] <= 1.0
    assert metrics["faithfulness_score"] is None

    ablation = evaluator.run_ablation(eval_dataset=dataset, top_k=2, use_hyde=False)
    assert set(ablation.keys()) == {"bm25", "dense", "hybrid_rrf", "hybrid_rerank"}
    md_table = evaluator.format_ablation_markdown(ablation)
    assert "BM25 Only" in md_table
    assert "Hybrid RRF + Symbol Rerank" in md_table


def test_rag_evaluator_dynamic_dataset_generation(tmp_path: Path, monkeypatch):
    repo_dir = _build_temp_repo(tmp_path)
    qdrant_dir = tmp_path / "qdrant_dyn_db"
    monkeypatch.setattr(settings, "QDRANT_PATH", qdrant_dir)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    store = HybridVectorStore(collection_name="test_dyn_col")
    retriever = CodebaseRetriever(store=store)
    retriever.ingest_repository(str(repo_dir))

    evaluator = RAGEvaluator(retriever=retriever)
    dynamic_ds = evaluator._build_dynamic_dataset(max_queries=5)
    assert len(dynamic_ds) == 2
    assert all("expected_files" in item and "expected_symbols" in item for item in dynamic_ds)
