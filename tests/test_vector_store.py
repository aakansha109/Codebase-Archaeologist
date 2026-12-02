import pytest
from pathlib import Path
from archaeologist.ingest.ast_parser import CodeChunk
from archaeologist.store.vector_store import HybridVectorStore, SearchResult

def test_vector_store_ingest_and_search(tmp_path: Path, monkeypatch):
    # Use temporary Qdrant directory
    qdrant_dir = tmp_path / "qdrant_db"
    from archaeologist.config import settings
    monkeypatch.setattr(settings, "QDRANT_PATH", qdrant_dir)
    
    store = HybridVectorStore(collection_name="test_collection")
    
    chunks = [
        CodeChunk(
            chunk_id="file1.py::calculate_total::L1-L10",
            file_path="file1.py",
            language="python",
            chunk_type="function",
            name="calculate_total",
            content="def calculate_total(items):\n    return sum(items)",
            start_line=1,
            end_line=10
        ),
        CodeChunk(
            chunk_id="file2.py::AuthHandler::L1-L20",
            file_path="file2.py",
            language="python",
            chunk_type="class",
            name="AuthHandler",
            content="class AuthHandler:\n    def authenticate(self, user):\n        return True",
            start_line=1,
            end_line=20
        )
    ]
    
    lineage_map = {
        "file1.py": [{"commit_hash": "a1b2c3d4", "date": "2026-01-01", "author": "Alice", "message": "Initial totals"}],
        "file2.py": [{"commit_hash": "e5f6g7h8", "date": "2026-01-02", "author": "Bob", "message": "Add AuthHandler"}]
    }
    
    store.ingest_chunks(chunks, lineage_map)
    assert len(store.chunks) == 2
    assert store.bm25 is not None
    
    # Perform Search
    results = store.search("authenticate user", top_k=2)
    assert len(results) > 0
    assert isinstance(results[0], SearchResult)
    top_names = [r.name for r in results]
    assert "AuthHandler" in top_names

def test_vector_store_clear_cache(tmp_path: Path, monkeypatch):
    qdrant_dir = tmp_path / "qdrant_db"
    from archaeologist.config import settings
    monkeypatch.setattr(settings, "QDRANT_PATH", qdrant_dir)
    
    store = HybridVectorStore(collection_name="test_clear_collection")
    chunks = [
        CodeChunk(
            chunk_id="sample.py::sample_fn::L1-L5",
            file_path="sample.py",
            language="python",
            chunk_type="function",
            name="sample_fn",
            content="def sample_fn(): pass",
            start_line=1,
            end_line=5
        )
    ]
    store.ingest_chunks(chunks, lineage_map={})
    assert len(store.chunks) == 1
    
    store.clear_cache()
    assert len(store.chunks) == 0
    assert store.bm25 is None
    assert len(store.chunk_ids) == 0


def test_vector_store_remote_connection_reset_fallback(tmp_path: Path, monkeypatch):
    from unittest.mock import MagicMock
    from archaeologist.config import settings

    qdrant_dir = tmp_path / "qdrant_fallback_db"
    monkeypatch.setattr(settings, "QDRANT_PATH", qdrant_dir)
    monkeypatch.setenv("QDRANT_URL", "https://dead-cluster.example.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    broken_remote = MagicMock()
    broken_remote.get_collections.side_effect = ConnectionResetError(104, "Connection reset by peer")
    broken_remote.delete_collection.side_effect = ConnectionResetError(104, "Connection reset by peer")
    broken_remote.create_collection.side_effect = ConnectionResetError(104, "Connection reset by peer")
    broken_remote.upsert.side_effect = ConnectionResetError(104, "Connection reset by peer")

    from qdrant_client import QdrantClient

    original_qdrant_client = QdrantClient

    def fake_qdrant_client(*args, **kwargs):
        if "url" in kwargs:
            return broken_remote
        return original_qdrant_client(*args, **kwargs)

    monkeypatch.setattr("archaeologist.store.vector_store.QdrantClient", fake_qdrant_client)
    monkeypatch.setattr("archaeologist.store.vector_store.time.sleep", lambda *_args: None)

    store = HybridVectorStore(collection_name="test_fallback_collection")
    chunks = [
        CodeChunk(
            chunk_id="app.py::hello::L1-L4",
            file_path="app.py",
            language="python",
            chunk_type="function",
            name="hello",
            content="def hello(): return 'world'",
            start_line=1,
            end_line=4,
        )
    ]
    store.ingest_chunks(chunks, lineage_map={})

    assert store._using_local_fallback is True
    assert len(store.chunks) == 1
    results = store.search("hello", top_k=1)
    assert len(results) == 1
    assert results[0].name == "hello"
