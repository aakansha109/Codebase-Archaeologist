import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests


@dataclass
class RateLimitResult:
    """Outcome of a Redis-backed fixed-window rate limit check."""

    allowed: bool
    remaining: int
    limit: int
    reset_in_sec: int
    backend: str


class RedisQueryCache:
    """Fail-open Redis cache and rate limiter for RAG `/query` responses.

    Supports both Upstash Redis REST API (ideal for serverless/Streamlit Cloud)
    and standard `redis://` / `rediss://` connections via `redis-py`.
    Keys are namespaced by `(repo_id, commit_sha)` so re-ingesting updated
    commits automatically invalidates stale cached answers.
    """

    def __init__(
        self,
        ttl_seconds: Optional[int] = None,
        rate_limit_requests: Optional[int] = None,
        rate_limit_window_sec: Optional[int] = None,
        redis_client: Optional[Any] = None,
    ):
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else self._parse_int_env("REDIS_CACHE_TTL", 86400)
        self.rate_limit_requests = (
            rate_limit_requests
            if rate_limit_requests is not None
            else self._parse_int_env("RATE_LIMIT_REQUESTS", 20)
        )
        self.rate_limit_window_sec = (
            rate_limit_window_sec
            if rate_limit_window_sec is not None
            else self._parse_int_env("RATE_LIMIT_WINDOW_SEC", 60)
        )

        self.upstash_url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
        self.upstash_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
        self.redis_url = os.getenv("REDIS_URL", "").strip()

        self._client = redis_client
        self.backend = "disabled"

        if self._client is not None:
            self.backend = "redis"
        elif self.upstash_url and self.upstash_token:
            self.backend = "upstash"
        elif self.redis_url:
            self._init_redis_client()

        # Lightweight process-level telemetry
        self.hits = 0
        self.misses = 0
        self.rate_limited_count = 0
        self.error_count = 0

    @staticmethod
    def _parse_int_env(name: str, default: int) -> int:
        raw = os.getenv(name, "").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            return val if val > 0 else default
        except ValueError:
            return default

    def _init_redis_client(self) -> None:
        """Lazily initializes standard redis-py client with strict short timeouts."""
        try:
            import redis  # type: ignore

            self._client = redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
                retry_on_timeout=False,
            )
            self.backend = "redis"
        except Exception as e:
            self.error_count += 1
            print(f"Notice: Redis client unavailable, failing open ({e})")
            self._client = None
            self.backend = "disabled"

    def is_enabled(self) -> bool:
        """Returns True when a Redis backend is configured and active."""
        return self.backend != "disabled"

    @staticmethod
    def _slugify(value: str, fallback: str = "default") -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (value or "").strip()).strip("_")
        return cleaned[-40:] if cleaned else fallback

    @classmethod
    def build_cache_key(
        cls,
        repo_id: str,
        commit_sha: str,
        question: str,
        top_k: int = 4,
    ) -> str:
        """Builds a commit-SHA-scoped key so code changes auto-invalidate stale cache."""
        normalized_q = " ".join((question or "").strip().lower().split())
        q_hash = hashlib.sha256(normalized_q.encode("utf-8")).hexdigest()[:16]
        repo_slug = cls._slugify(repo_id, fallback="repo")
        sha_slug = cls._slugify(commit_sha, fallback="unversioned")[:12]
        return f"rag:v1:{repo_slug}:{sha_slug}:k{top_k}:{q_hash}"

    @staticmethod
    def is_cacheable_answer(answer: str) -> bool:
        """Skips caching transient fallback/error strings."""
        if not answer or not answer.strip():
            return False
        blocked_markers = (
            "temporarily experiencing high demand (503)",
            "Offline Archaeological Analysis",
            "No relevant code chunks found",
            "Failed to query backend",
        )
        return not any(marker in answer for marker in blocked_markers)

    def _upstash_command(self, args: List[Any]) -> Optional[Any]:
        res = requests.post(
            self.upstash_url,
            headers={
                "Authorization": f"Bearer {self.upstash_token}",
                "Content-Type": "application/json",
            },
            json=args,
            timeout=2.5,
        )
        if res.status_code != 200:
            raise RuntimeError(f"Upstash HTTP {res.status_code}")
        payload = res.json()
        return payload.get("result")

    def _upstash_pipeline(self, commands: List[List[Any]]) -> List[Any]:
        res = requests.post(
            f"{self.upstash_url}/pipeline",
            headers={
                "Authorization": f"Bearer {self.upstash_token}",
                "Content-Type": "application/json",
            },
            json=commands,
            timeout=2.5,
        )
        if res.status_code != 200:
            raise RuntimeError(f"Upstash pipeline HTTP {res.status_code}")
        items = res.json()
        return [item.get("result") if isinstance(item, dict) else None for item in items]

    def get_cached_response(
        self,
        repo_id: str,
        commit_sha: str,
        question: str,
        top_k: int = 4,
    ) -> Optional[Dict[str, Any]]:
        """Fetches a cached RAG response from Redis; fails open (returns None) on error."""
        if not self.is_enabled():
            return None

        key = self.build_cache_key(repo_id, commit_sha, question, top_k=top_k)
        try:
            raw: Optional[str] = None
            if self.backend == "upstash":
                raw = self._upstash_command(["GET", key])
            elif self._client is not None:
                raw = self._client.get(key)

            if not raw:
                self.misses += 1
                return None

            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict) and "answer" in parsed:
                self.hits += 1
                return parsed
            self.misses += 1
            return None
        except Exception as e:
            self.error_count += 1
            self.misses += 1
            print(f"Notice: Redis cache get failed, failing open ({e})")
            return None

    def set_cached_response(
        self,
        repo_id: str,
        commit_sha: str,
        question: str,
        top_k: int,
        answer: str,
        evidence: List[Dict[str, Any]],
    ) -> bool:
        """Stores a synthesized RAG response in Redis with TTL; never raises on failure."""
        if not self.is_enabled() or not self.is_cacheable_answer(answer):
            return False

        key = self.build_cache_key(repo_id, commit_sha, question, top_k=top_k)
        payload = json.dumps(
            {
                "question": question,
                "answer": answer,
                "evidence": evidence,
                "repo_id": repo_id,
                "commit_sha": commit_sha,
                "cached_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        try:
            if self.backend == "upstash":
                self._upstash_command(["SET", key, payload, "EX", str(self.ttl_seconds)])
                return True
            if self._client is not None:
                self._client.set(key, payload, ex=self.ttl_seconds)
                return True
        except Exception as e:
            self.error_count += 1
            print(f"Notice: Redis cache set failed, continuing without cache ({e})")
        return False

    def check_rate_limit(self, client_id: str = "global") -> RateLimitResult:
        """Fixed-window API rate limiter backed by Redis; fails open if Redis is unavailable."""
        now = time.time()
        window = self.rate_limit_window_sec
        bucket = int(now // window)
        reset_in = max(1, int(window - (now % window)))

        if not self.is_enabled():
            return RateLimitResult(
                allowed=True,
                remaining=self.rate_limit_requests,
                limit=self.rate_limit_requests,
                reset_in_sec=reset_in,
                backend=self.backend,
            )

        rl_key = f"ratelimit:v1:{self._slugify(client_id, 'anon')}:{bucket}"
        try:
            count = 0
            if self.backend == "upstash":
                results = self._upstash_pipeline(
                    [["INCR", rl_key], ["EXPIRE", rl_key, str(window + 5)]]
                )
                count = int(results[0] or 1)
            elif self._client is not None:
                pipe = self._client.pipeline()
                pipe.incr(rl_key)
                pipe.expire(rl_key, window + 5)
                results = pipe.execute()
                count = int(results[0] or 1)

            allowed = count <= self.rate_limit_requests
            remaining = max(0, self.rate_limit_requests - count)
            if not allowed:
                self.rate_limited_count += 1

            return RateLimitResult(
                allowed=allowed,
                remaining=remaining,
                limit=self.rate_limit_requests,
                reset_in_sec=reset_in,
                backend=self.backend,
            )
        except Exception as e:
            self.error_count += 1
            print(f"Notice: Redis rate limit check failed, failing open ({e})")
            return RateLimitResult(
                allowed=True,
                remaining=self.rate_limit_requests,
                limit=self.rate_limit_requests,
                reset_in_sec=reset_in,
                backend=self.backend,
            )

    def get_stats(self) -> Dict[str, Any]:
        """Returns cache configuration and runtime hit/miss telemetry."""
        total = self.hits + self.misses
        hit_rate = round((self.hits / total) * 100, 1) if total > 0 else 0.0
        return {
            "enabled": self.is_enabled(),
            "backend": self.backend,
            "ttl_seconds": self.ttl_seconds,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_percent": hit_rate,
            "rate_limit_requests": self.rate_limit_requests,
            "rate_limit_window_sec": self.rate_limit_window_sec,
            "rate_limited_count": self.rate_limited_count,
            "error_count": self.error_count,
        }
