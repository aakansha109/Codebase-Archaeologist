import time
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Request
from archaeologist.query.retriever import CodebaseRetriever
from archaeologist.query.synthesizer import CodeArchaeologistSynthesizer
from archaeologist.ingest.health_auditor import CodebaseHealthAuditor
from archaeologist.store.redis_cache import RedisQueryCache

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="🏛️ Codebase Archaeologist REST API",
    description="Headless RAG & Vector Search API for Git repository AST chunking, lineage querying, and health auditing.",
    version="0.2.0"
)

# Enable CORS for Vercel origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global shared retriever and fail-open Redis query cache instances
retriever = CodebaseRetriever()
query_cache = RedisQueryCache()

class IngestRequest(BaseModel):
    target: str = Field(..., json_schema_extra={"example": "https://github.com/paperclipai/paperclip"}, description="Git repo URL or local path")

class QueryRequest(BaseModel):
    question: str = Field(..., json_schema_extra={"example": "How does authentication work?"}, description="Codebase architectural question")
    top_k: Optional[int] = Field(default=4, description="Top evidence chunks to retrieve")

@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "Codebase Archaeologist REST API",
        "docs_url": "/docs"
    }

@app.post("/api/v1/ingest")
def ingest_repository(req: IngestRequest):
    """Ingests a Git repository into Qdrant Hybrid Store."""
    try:
        stats = retriever.ingest_repository(req.target)
        return {"success": True, "stats": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/query")
def query_codebase(req: QueryRequest, request: Request):
    """Performs rate-limited, commit-SHA cached HyDE RRF search and synthesizes an explanation."""
    client_ip = (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (request.client.host if request.client else "global")
    )
    rl = query_cache.check_rate_limit(client_ip)
    if not rl.allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({rl.limit} queries per {rl.reset_in_sec}s window). Please retry shortly.",
        )

    t0 = time.perf_counter()
    try:
        top_k = req.top_k or 4
        repo_id, commit_sha = (
            retriever.get_cache_context()
            if hasattr(retriever, "get_cache_context")
            else ("default_repo", "unversioned")
        )

        cached = query_cache.get_cached_response(repo_id, commit_sha, req.question, top_k=top_k)
        if cached is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "question": req.question,
                "answer": cached["answer"],
                "evidence": cached.get("evidence", []),
                "cache_hit": True,
                "cache_backend": query_cache.backend,
                "commit_sha": commit_sha,
                "latency_ms": latency_ms,
                "rate_limit_remaining": rl.remaining,
            }

        results = retriever.retrieve(req.question, top_k=top_k)
        if not results:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "question": req.question,
                "answer": "No relevant code chunks found.",
                "evidence": [],
                "cache_hit": False,
                "cache_backend": query_cache.backend,
                "commit_sha": commit_sha,
                "latency_ms": latency_ms,
                "rate_limit_remaining": rl.remaining,
            }

        synthesizer = CodeArchaeologistSynthesizer()
        answer = synthesizer.synthesize(req.question, results)
        evidence_data = [r.model_dump() if hasattr(r, "model_dump") else r for r in results]

        query_cache.set_cached_response(repo_id, commit_sha, req.question, top_k, answer, evidence_data)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "question": req.question,
            "answer": answer,
            "evidence": evidence_data,
            "cache_hit": False,
            "cache_backend": query_cache.backend,
            "commit_sha": commit_sha,
            "latency_ms": latency_ms,
            "rate_limit_remaining": rl.remaining,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/cache/stats")
def get_cache_stats():
    """Returns Redis cache hit/miss telemetry and active rate-limit configuration."""
    return query_cache.get_stats()

@app.get("/api/v1/health")
def get_codebase_health():
    """Computes technical debt risk score and codebase health metrics."""
    try:
        auditor = CodebaseHealthAuditor()
        chunks = list(retriever.store.chunks.values()) if hasattr(retriever.store, 'chunks') else []
        lineage_map = getattr(retriever.store, 'lineage_map', {})
        health_data = auditor.analyze_health(chunks, lineage_map)
        return health_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/diagram")
def get_architecture_diagram():
    """Returns valid Mermaid.js component architecture diagram code."""
    try:
        synthesizer = CodeArchaeologistSynthesizer()
        chunks = list(retriever.store.chunks.values()) if hasattr(retriever.store, 'chunks') else []
        dep_graph = getattr(retriever, 'dep_graph', None)
        diagram_code = synthesizer.generate_architecture_diagram(chunks, dep_graph)
        return {"diagram": diagram_code}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
