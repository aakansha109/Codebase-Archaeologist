from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from archaeologist.api import server
from archaeologist.store.redis_cache import RedisQueryCache
from archaeologist.store.vector_store import SearchResult


class _FakePipeline:
    def __init__(self, store):
        self._store = store
        self._ops = []

    def incr(self, key):
        self._ops.append(("incr", key))
        return self

    def expire(self, key, ttl):
        self._ops.append(("expire", key, ttl))
        return self

    def execute(self):
        results = []
        for op in self._ops:
            if op[0] == "incr":
                k = op[1]
                val = int(self._store.get(k, 0)) + 1
                self._store[k] = str(val)
                results.append(val)
            elif op[0] == "expire":
                results.append(True)
        return results


class _FakeRedisClient:
    def __init__(self):
        self.data = {}
        self.ttls = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value
        self.ttls[key] = ex
        return True

    def pipeline(self):
        return _FakePipeline(self.data)


def test_redis_cache_disabled_fails_open(monkeypatch):
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)

    cache = RedisQueryCache()
    assert not cache.is_enabled()
    assert cache.backend == "disabled"
    assert cache.get_cached_response("repo", "sha1", "How does auth work?") is None
    assert cache.set_cached_response("repo", "sha1", "How does auth work?", 4, "Answer", []) is False
    rl = cache.check_rate_limit("127.0.0.1")
    assert rl.allowed is True


def test_redis_cache_commit_sha_invalidation_and_normalization():
    fake = _FakeRedisClient()
    cache = RedisQueryCache(ttl_seconds=3600, redis_client=fake)

    evidence = [
        {
            "chunk_id": "a.py::fn::L1-L5",
            "file_path": "a.py",
            "name": "fn",
            "chunk_type": "function",
            "language": "python",
            "content": "def fn(): return 1",
            "start_line": 1,
            "end_line": 5,
            "score": 0.05,
            "metadata": {},
            "lineage": [],
        }
    ]
    assert cache.set_cached_response("org/repo", "aaa1111", "How does auth work?", 4, "Uses JWT.", evidence)

    # Normalized whitespace/casing should still hit under the same commit SHA
    hit = cache.get_cached_response("org/repo", "aaa1111", "  how DOES   auth work? ", 4)
    assert hit is not None
    assert hit["answer"] == "Uses JWT."

    # New commit SHA automatically invalidates the cached answer
    miss = cache.get_cached_response("org/repo", "bbb2222", "How does auth work?", 4)
    assert miss is None


def test_redis_cache_skips_transient_fallbacks():
    fake = _FakeRedisClient()
    cache = RedisQueryCache(redis_client=fake)

    assert not cache.set_cached_response(
        "org/repo",
        "aaa1111",
        "q",
        4,
        "⚠️ *Gemini API is temporarily experiencing high demand (503).*",
        [],
    )
    assert not cache.set_cached_response(
        "org/repo",
        "aaa1111",
        "q",
        4,
        "🏛️ **Offline Archaeological Analysis** for query",
        [],
    )
    assert fake.data == {}


def test_redis_rate_limiter_enforces_window():
    fake = _FakeRedisClient()
    cache = RedisQueryCache(rate_limit_requests=2, rate_limit_window_sec=60, redis_client=fake)

    r1 = cache.check_rate_limit("10.0.0.1")
    r2 = cache.check_rate_limit("10.0.0.1")
    r3 = cache.check_rate_limit("10.0.0.1")

    assert r1.allowed is True and r1.remaining == 1
    assert r2.allowed is True and r2.remaining == 0
    assert r3.allowed is False and r3.remaining == 0


def test_redis_error_fails_open():
    broken = MagicMock()
    broken.get.side_effect = RuntimeError("connection refused")
    broken.set.side_effect = RuntimeError("connection refused")
    broken.pipeline.side_effect = RuntimeError("connection refused")

    cache = RedisQueryCache(redis_client=broken)
    assert cache.get_cached_response("repo", "sha", "q") is None
    assert cache.set_cached_response("repo", "sha", "q", 4, "Valid answer", []) is False
    assert cache.check_rate_limit("10.0.0.1").allowed is True
    assert cache.error_count == 3


def test_upstash_rest_backend(monkeypatch):
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "https://example.upstash.io")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "secret-token")

    cache = RedisQueryCache(rate_limit_requests=5, rate_limit_window_sec=60)
    assert cache.backend == "upstash"

    with patch("archaeologist.store.redis_cache.requests.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, json=lambda: {"result": "OK"})
        assert cache.set_cached_response("repo", "sha1", "query", 4, "Cached answer", []) is True

        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: {"result": '{"answer": "Cached answer", "evidence": []}'},
        )
        hit = cache.get_cached_response("repo", "sha1", "query", 4)
        assert hit is not None
        assert hit["answer"] == "Cached answer"

        mock_post.return_value = MagicMock(
            status_code=200,
            json=lambda: [{"result": 1}, {"result": 1}],
        )
        rl = cache.check_rate_limit("client-a")
        assert rl.allowed is True and rl.remaining == 4


def test_api_query_cache_hit_and_rate_limit(monkeypatch):
    fake = _FakeRedisClient()
    test_cache = RedisQueryCache(rate_limit_requests=2, rate_limit_window_sec=60, redis_client=fake)

    sample_result = SearchResult(
        chunk_id="auth.py::verify::L1-L4",
        file_path="auth.py",
        name="verify",
        chunk_type="function",
        language="python",
        content="def verify(token): return True",
        start_line=1,
        end_line=4,
        score=0.08,
        metadata={},
        lineage=[],
    )

    mock_retriever = MagicMock()
    mock_retriever.get_cache_context.return_value = ("org/repo", "abc123def456")
    mock_retriever.retrieve.return_value = [sample_result]

    mock_synth = MagicMock()
    mock_synth.synthesize.return_value = "Token verification happens in `verify`."

    monkeypatch.setattr(server, "query_cache", test_cache)
    monkeypatch.setattr(server, "retriever", mock_retriever)
    monkeypatch.setattr(server, "CodeArchaeologistSynthesizer", lambda: mock_synth)

    client = TestClient(server.app)

    # First call: cache miss -> calls retriever & synthesizer once
    res1 = client.post("/api/v1/query", json={"question": "How are tokens verified?", "top_k": 4})
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["cache_hit"] is False
    assert d1["commit_sha"] == "abc123def456"
    assert d1["answer"] == "Token verification happens in `verify`."
    assert mock_retriever.retrieve.call_count == 1
    assert mock_synth.synthesize.call_count == 1

    # Second call: cache hit -> does NOT invoke retriever or synthesizer again
    res2 = client.post("/api/v1/query", json={"question": "  how are tokens verified? ", "top_k": 4})
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["cache_hit"] is True
    assert d2["answer"] == "Token verification happens in `verify`."
    assert mock_retriever.retrieve.call_count == 1
    assert mock_synth.synthesize.call_count == 1

    # Third call: exceeds rate limit (2/60s) -> HTTP 429
    res3 = client.post("/api/v1/query", json={"question": "Another question", "top_k": 4})
    assert res3.status_code == 429

    # Cache stats endpoint reports hits/misses cleanly
    stats_res = client.get("/api/v1/cache/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["hits"] == 1
    assert stats_res.json()["misses"] == 1
