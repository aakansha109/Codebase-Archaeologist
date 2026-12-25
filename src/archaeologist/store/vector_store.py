import json
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from archaeologist.config import settings
from archaeologist.ingest.ast_parser import CodeChunk

class SearchResult(BaseModel):
    """Result returned from hybrid search combining semantic and exact matches."""
    chunk_id: str
    file_path: str
    name: str
    chunk_type: str
    language: str
    content: str
    start_line: int
    end_line: int
    score: float
    metadata: Dict[str, Any]
    lineage: List[Dict[str, Any]]

class HybridVectorStore:
    """Combines Qdrant dense vector search with BM25 sparse keyword search via RRF."""
    
    def __init__(self, collection_name: str = settings.COLLECTION_NAME, force_local: bool = False):
        self.collection_name = collection_name
        self._using_local_fallback = False
        self.client = self._create_client(force_local=force_local)
            
        self.chunks: Dict[str, CodeChunk] = {}
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids: List[str] = []
        
        # Will be lazy-loaded on demand
        self._embedder_instance = None
            
        self._init_collection()
        self._load_cache()

    def _create_client(self, force_local: bool = False) -> QdrantClient:
        """Creates a QdrantClient for cloud URL (with short timeout) or local persistent disk storage."""
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        if qdrant_url and not force_local:
            self._using_local_fallback = False
            return QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=6)
        self._using_local_fallback = bool(qdrant_url and force_local)
        return QdrantClient(path=str(settings.QDRANT_PATH))

    @property
    def embedder(self):
        """Lazy-loaded embedding model to optimize startup memory footprint."""
        if self._embedder_instance is None:
            try:
                from fastembed import TextEmbedding
                # Restrict ONNX runtime thread pool to 1 thread to optimize memory on serverless nodes
                self._embedder_instance = TextEmbedding(model_name=settings.EMBEDDING_MODEL, threads=1)
            except Exception as e:
                print(f"Warning: Failed to load TextEmbedding model: {e}")
                self._embedder_instance = None
        return self._embedder_instance

    def _load_cache(self):
        """Loads chunks, metadata, and git lineage from local cache or scrolls Qdrant for stateless recovery."""
        self.lineage_map = {}
        cache_path = settings.QDRANT_PATH / "chunks_cache.json"
        
        loaded = False
        if cache_path.exists():
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.chunks = {cid: CodeChunk(**val) for cid, val in data.items()}
                    self.chunk_ids = list(self.chunks.keys())
                    corpus_tokens = [self._tokenize(chunk.name + " " + chunk.content) for chunk in self.chunks.values()]
                    if corpus_tokens:
                        self.bm25 = BM25Okapi(corpus_tokens)
                    loaded = True
            except Exception as e:
                print(f"Warning: Failed to load chunks cache: {e}")
                
        # Cloud/Serverless recovery fallback: reconstruct index from Qdrant DB scroll
        if not loaded:
            try:
                collections = [c.name for c in self.client.get_collections().collections]
                if self.collection_name in collections:
                    offset = None
                    all_chunks = {}
                    while True:
                        records, next_offset = self.client.scroll(
                            collection_name=self.collection_name,
                            limit=100,
                            with_payload=True,
                            with_vectors=False,
                            offset=offset
                        )
                        for r in records:
                            payload = r.payload
                            if payload and "chunk_id" in payload:
                                cid = payload["chunk_id"]
                                chunk_data = {
                                    "chunk_id": cid,
                                    "file_path": payload["file_path"],
                                    "language": payload["language"],
                                    "chunk_type": payload["chunk_type"],
                                    "name": payload["name"],
                                    "content": payload["content"],
                                    "start_line": payload["start_line"],
                                    "end_line": payload["end_line"],
                                    "docstring": payload.get("docstring"),
                                    "metadata": payload.get("metadata", {})
                                }
                                all_chunks[cid] = CodeChunk(**chunk_data)
                                self.lineage_map[payload["file_path"]] = payload.get("lineage", [])
                        offset = next_offset
                        if not offset:
                            break
                    
                    if all_chunks:
                        self.chunks = all_chunks
                        self.chunk_ids = list(self.chunks.keys())
                        corpus_tokens = [self._tokenize(chunk.name + " " + chunk.content) for chunk in self.chunks.values()]
                        self.bm25 = BM25Okapi(corpus_tokens)
                        print(f"Successfully recovered {len(all_chunks)} chunks from Qdrant DB!")
            except Exception as e:
                print(f"Warning: Failed to recover state from Qdrant DB: {e}")
                
        lineage_cache_path = settings.QDRANT_PATH / "lineage_cache.json"
        if not self.lineage_map and lineage_cache_path.exists():
            try:
                with open(lineage_cache_path, "r", encoding="utf-8") as f:
                    self.lineage_map = json.load(f)
            except Exception as e:
                print(f"Warning: Failed to load lineage cache: {e}")

    def _init_collection(self):
        """Creates Qdrant collection if not exists, or recreates if vector dimension mismatches."""
        import os
        expected_size = 768 if os.getenv("GEMINI_API_KEY") else 384
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            if self.collection_name in collections:
                info = self.client.get_collection(self.collection_name)
                current_size = info.config.params.vectors.size
                if current_size != expected_size:
                    print(f"Vector dimension changed ({current_size} -> {expected_size}). Recreating collection...")
                    self.client.delete_collection(self.collection_name)
                    collections.remove(self.collection_name)
            
            if self.collection_name not in collections:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=expected_size, distance=Distance.COSINE)
                )
        except Exception as e:
            print(f"Warning initializing Qdrant collection: {e}")
            if os.getenv("QDRANT_URL") and not self._using_local_fallback:
                try:
                    self.client = self._create_client(force_local=True)
                    collections = [c.name for c in self.client.get_collections().collections]
                    if self.collection_name not in collections:
                        self.client.create_collection(
                            collection_name=self.collection_name,
                            vectors_config=VectorParams(size=expected_size, distance=Distance.COSINE)
                        )
                except Exception as local_err:
                    print(f"Warning initializing local Qdrant fallback: {local_err}")

    def _get_vector_size(self) -> int:
        """Determines the vector size of the current collection, defaulting based on API availability."""
        try:
            info = self.client.get_collection(self.collection_name)
            return info.config.params.vectors.size
        except Exception:
            import os
            return 768 if os.getenv("GEMINI_API_KEY") else 384

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenizer for BM25 keyword matching."""
        # Split on whitespace and snake/camel case transitions
        tokens = re.findall(r'[a-zA-Z0-9]+', text.lower())
        return tokens

    def ingest_chunks(self, chunks: List[CodeChunk], lineage_map: Dict[str, Any], extractor: Optional[Any] = None):
        """Indexes code chunks into Qdrant (dense) and BM25 (sparse) after clearing previous repository data."""
        if not chunks:
            return

        api_key = os.getenv("GEMINI_API_KEY")
        use_gemini = bool(api_key)

        self.chunks = {}
        self.chunk_ids = []
        self.lineage_map = {}
        self.bm25 = None

        import gc
        gc.collect()

        # Prepare embeddings BEFORE creating collection so fallback to FastEmbed sets matching dimension
        texts_to_embed = [f"{c.name}\n{c.docstring or ''}\n{c.content[:500]}" for c in chunks]
        embeddings = []

        if use_gemini:
            embeddings = self._embed_with_gemini(api_key, texts_to_embed)

        if not embeddings:
            if self.embedder:
                try:
                    embeddings = [list(vec) for vec in self.embedder.embed(texts_to_embed)]
                except Exception as e:
                    print(f"Warning embedding failed, using dummy vectors: {e}")
                    embeddings = [[0.0] * 384 for _ in chunks]
            else:
                embeddings = [[0.0] * 384 for _ in chunks]

        vector_size = len(embeddings[0]) if embeddings and len(embeddings[0]) > 0 else 384

        # Reset database collection with exact embedding dimensionality; switch immediately to local if remote fails
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
        except Exception as e:
            print(f"Warning: Failed to create collection: {e}")
            if os.getenv("QDRANT_URL") and not self._using_local_fallback:
                try:
                    self.client = self._create_client(force_local=True)
                    try:
                        self.client.delete_collection(self.collection_name)
                    except Exception:
                        pass
                    self.client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                    )
                except Exception as local_err:
                    print(f"Warning: Local fallback collection creation failed: {local_err}")

        points = []
        corpus_tokens = []
            
        for i, chunk in enumerate(chunks):
            self.chunks[chunk.chunk_id] = chunk
            self.chunk_ids.append(chunk.chunk_id)
            
            # BM25 tokens
            tokens = self._tokenize(chunk.name + " " + chunk.content)
            corpus_tokens.append(tokens)
            
            # Lineage
            lineage = [c.model_dump() if hasattr(c, 'model_dump') else c for c in lineage_map.get(chunk.file_path, [])]
            
            # Qdrant point payload with capped content & lineage to prevent oversized HTTP payloads
            payload = chunk.model_dump()
            if len(payload.get("content", "")) > 4000:
                payload["content"] = payload["content"][:4000] + "\n... [truncated for vector payload]"
            payload["lineage"] = lineage[:5]
            
            # Integer ID hash for Qdrant point ID
            point_id = abs(hash(chunk.chunk_id)) % (2**63 - 1)
            points.append(PointStruct(
                id=point_id,
                vector=list(embeddings[i]),
                payload=payload
            ))
            
        # Upload points to Qdrant in safe batches of 25 with retry + local Qdrant fallback
        if points:
            self._upsert_points_resilient(points, vector_size)
            
        # Build BM25 index
        if corpus_tokens:
            self.bm25 = BM25Okapi(corpus_tokens)

        # Save to cache file on disk
        cache_path = settings.QDRANT_PATH / "chunks_cache.json"
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                serialized = {cid: chunk.model_dump() for cid, chunk in self.chunks.items()}
                json.dump(serialized, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save chunks cache: {e}")
            
        # Save lineage map to disk cache
        self.lineage_map = {
            file_path: [c.model_dump() if hasattr(c, 'model_dump') else c for c in commits]
            for file_path, commits in lineage_map.items()
        }
        lineage_cache_path = settings.QDRANT_PATH / "lineage_cache.json"
        try:
            with open(lineage_cache_path, "w", encoding="utf-8") as f:
                json.dump(self.lineage_map, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save lineage cache: {e}")

    def _embed_with_gemini(self, api_key: str, texts: List[str]) -> List[List[float]]:
        """Attempts Gemini embedding across supported models, returning [] on failure."""
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=api_key)
        except Exception as e:
            print(f"Warning: Gemini client unavailable for embeddings: {e}")
            return []

        batch_size = 100
        for model_name in ("text-embedding-004", "gemini-embedding-001"):
            try:
                all_vecs: List[List[float]] = []
                for start_idx in range(0, len(texts), batch_size):
                    batch_texts = texts[start_idx:start_idx + batch_size]
                    kwargs: Dict[str, Any] = {"model": model_name, "contents": batch_texts}
                    if model_name == "gemini-embedding-001":
                        kwargs["config"] = types.EmbedContentConfig(output_dimensionality=768)
                    response = client.models.embed_content(**kwargs)
                    all_vecs.extend([e.values for e in response.embeddings])
                return all_vecs
            except Exception as e:
                print(f"Warning: Gemini embedding ({model_name}) failed: {e}")
        return []

    def _upsert_points_resilient(self, points: List[PointStruct], vector_size: int) -> None:
        """Uploads points in batches with fast retry on connection reset and local Qdrant fallback."""
        batch_size = 25
        last_error: Optional[Exception] = None

        for attempt in range(2):
            try:
                for b_start in range(0, len(points), batch_size):
                    b_points = points[b_start:b_start + batch_size]
                    self.client.upsert(collection_name=self.collection_name, points=b_points)
                return
            except Exception as e:
                last_error = e
                print(f"Warning: Qdrant upsert attempt {attempt + 1}/2 failed: {e}")
                if attempt < 1:
                    time.sleep(0.3)
                    if os.getenv("QDRANT_URL") and not self._using_local_fallback:
                        try:
                            self.client = self._create_client()
                        except Exception:
                            pass

        # Fallback to local disk Qdrant if remote cluster dropped/suspended connections
        if os.getenv("QDRANT_URL") and not self._using_local_fallback:
            print(f"Warning: Remote Qdrant unavailable ({last_error}). Falling back to local Qdrant store.")
            try:
                self.client = self._create_client(force_local=True)
                try:
                    self.client.delete_collection(self.collection_name)
                except Exception:
                    pass
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                )
                for b_start in range(0, len(points), batch_size):
                    b_points = points[b_start:b_start + batch_size]
                    self.client.upsert(collection_name=self.collection_name, points=b_points)
                return
            except Exception as fallback_err:
                print(f"Warning: Local Qdrant fallback upsert failed, continuing with BM25 index: {fallback_err}")

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> List[SearchResult]:
        """Performs retrieval over Dense and Sparse results.

        Modes:
            - "hybrid_rerank": Dense + BM25 RRF followed by 2-stage rerank (default)
            - "hybrid_rrf": Dense + BM25 RRF without stage-2 reranking
            - "dense": Dense vector similarity only
            - "bm25": Sparse BM25 keyword matching only
        """
        if not self.chunks:
            return []

        rrf_scores: Dict[str, float] = {}
        k = 60  # RRF constant
        use_dense = mode in ("hybrid_rerank", "hybrid_rrf", "dense")
        use_bm25 = mode in ("hybrid_rerank", "hybrid_rrf", "bm25")

        # 1. Dense Retrieval
        dense_results = []
        query_vec = None

        if use_dense:
            vector_size = self._get_vector_size()

            if vector_size == 768:
                api_key = os.getenv("GEMINI_API_KEY")
                if api_key:
                    vecs = self._embed_with_gemini(api_key, [query])
                    if vecs:
                        query_vec = vecs[0]
            else:
                if self.embedder:
                    try:
                        query_vec = list(self.embedder.embed([query]))[0]
                    except Exception:
                        pass

        if use_dense and query_vec is not None:
            try:
                dense_hits = []
                if hasattr(self.client, "query_points"):
                    res = self.client.query_points(
                        collection_name=self.collection_name,
                        query=list(query_vec),
                        limit=top_k * 2
                    )
                    dense_hits = getattr(res, "points", [])
                elif hasattr(self.client, "search"):
                    dense_hits = self.client.search(
                        collection_name=self.collection_name,
                        query_vector=list(query_vec),
                        limit=top_k * 2
                    )
                for rank, hit in enumerate(dense_hits):
                    cid = hit.payload.get("chunk_id")
                    if cid:
                        dense_results.append(cid)
                        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))
            except Exception as e:
                print(f"Warning during Qdrant dense vector search: {e}")

        # 2. Sparse (BM25) Keyword Retrieval
        if use_bm25 and self.bm25 and self.chunk_ids:
            query_tokens = self._tokenize(query)
            bm25_scores = self.bm25.get_scores(query_tokens)
            # Get top indices
            top_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k * 2]
            for rank, idx in enumerate(top_indices):
                if bm25_scores[idx] > 0:
                    cid = self.chunk_ids[idx]
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (k + rank + 1))

        # Sort combined scores to get candidate pool
        pool_size = top_k * 2 if mode == "hybrid_rerank" else top_k
        candidate_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:pool_size]

        candidates = []
        for cid in candidate_cids:
            chunk = self.chunks.get(cid)
            if chunk:
                lineage = self.lineage_map.get(chunk.file_path, [])
                candidates.append(SearchResult(
                    chunk_id=chunk.chunk_id,
                    file_path=chunk.file_path,
                    name=chunk.name,
                    chunk_type=chunk.chunk_type,
                    language=chunk.language,
                    content=chunk.content,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    score=round(rrf_scores[cid], 4),
                    metadata=chunk.metadata,
                    lineage=lineage
                ))

        if mode == "hybrid_rerank":
            return self.rerank(query, candidates, top_k)
        return candidates[:top_k]

    def rerank(self, query: str, candidates: List[SearchResult], top_k: int) -> List[SearchResult]:
        """Cross-encoder style term-density and stopword-filtered symbol boost reranking stage."""
        if not candidates:
            return []

        stopwords = {
            "a", "an", "and", "are", "as", "at", "be", "between", "by", "can",
            "do", "does", "for", "from", "get", "how", "if", "in", "into", "is",
            "it", "make", "of", "on", "or", "set", "that", "the", "this", "to",
            "use", "using", "via", "what", "when", "where", "which", "why", "with",
        }
        raw_tokens = set(self._tokenize(query))
        query_tokens = {t for t in raw_tokens if len(t) > 1 and t not in stopwords}
        if not query_tokens:
            query_tokens = raw_tokens
        if not query_tokens:
            return candidates[:top_k]

        scored_candidates = []
        for item in candidates:
            base_score = item.score

            # Stopword-filtered symbol name match boost (proportional so weak tail hits don't leapfrog consensus hits)
            name_tokens = {t for t in self._tokenize(item.name) if len(t) > 1 and t not in stopwords}
            name_overlap = len(query_tokens.intersection(name_tokens))
            symbol_boost = base_score * min(0.6, 0.25 * name_overlap)

            # Content token density score (gentle tie-breaker)
            content_tokens = self._tokenize(item.content)
            matched_content_tokens = sum(1 for t in content_tokens if t in query_tokens)
            density_score = (matched_content_tokens / (len(content_tokens) + 20)) * 0.01

            final_score = round(base_score + symbol_boost + density_score, 4)

            updated = item.model_copy(update={"score": final_score})
            scored_candidates.append(updated)

        scored_candidates.sort(key=lambda x: x.score, reverse=True)
        return scored_candidates[:top_k]

    def clear_cache(self):
        """Wipes the database collection and clears all local caches on disk and in memory."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._init_collection()
        
        self.chunks = {}
        self.chunk_ids = []
        self.lineage_map = {}
        self.bm25 = None
        
        # Delete cache files from disk
        chunks_cache = settings.QDRANT_PATH / "chunks_cache.json"
        lineage_cache = settings.QDRANT_PATH / "lineage_cache.json"
        try:
            if chunks_cache.exists():
                chunks_cache.unlink()
            if lineage_cache.exists():
                lineage_cache.unlink()
        except Exception:
            pass
            
        # Force garbage collection to reclaim memory instantly
        import gc
        gc.collect()
