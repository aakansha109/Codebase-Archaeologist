import os
from pathlib import Path
from typing import List, Dict, Any
from archaeologist.config import settings
from archaeologist.ingest.ast_parser import ASTCodeParser, CodeChunk
from archaeologist.ingest.git_extractor import GitExtractor
from archaeologist.store.vector_store import HybridVectorStore, SearchResult

from archaeologist.ingest.dependency_graph import CodeDependencyGraph

class CodebaseRetriever:
    """Orchestrates ingestion of code files + Git history and multi-index query retrieval."""
    
    def __init__(self, store: HybridVectorStore = None):
        self.store = store or HybridVectorStore()
        self.parser = ASTCodeParser()
        self.extractor: GitExtractor = None
        self.dep_graph: CodeDependencyGraph = None
        self.current_repo_id: str = ""
        self.current_commit_sha: str = ""

    def get_cache_context(self) -> tuple[str, str]:
        """Returns (repo_id, commit_sha) used to namespace and auto-invalidate RAG caches."""
        repo_id = self.current_repo_id
        if not repo_id:
            if self.extractor and getattr(self.extractor, "target", None):
                repo_id = str(self.extractor.target).strip().rstrip("/")
            else:
                repo_id = "default_repo"

        commit_sha = self.current_commit_sha
        if not commit_sha and self.extractor and hasattr(self.extractor, "get_head_sha"):
            sha = self.extractor.get_head_sha()
            if sha and sha != "unknown":
                commit_sha = sha

        if not commit_sha:
            # Deterministic fallback fingerprint from indexed chunk IDs so re-indexing invalidates stale cache
            chunks = getattr(self.store, "chunks", {})
            if chunks:
                import hashlib
                joined = "|".join(sorted(chunks.keys()))
                commit_sha = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]
            else:
                commit_sha = "empty"

        return repo_id, commit_sha

    def ingest_repository(self, target: str, progress_callback=None) -> Dict[str, Any]:
        """Clones repo, parses AST chunks, mines commit lineage, and indexes into Qdrant."""
        if progress_callback:
            progress_callback("Mining Git repository and commit lineage...")
            
        self.extractor = GitExtractor(target)
        repo_path = self.extractor.prepare_repo()
        commits = self.extractor.mine_commit_history()
        lineage_map = self.extractor.file_commit_map
        
        if progress_callback:
            progress_callback(f"Parsed {len(commits)} historical commits. Chunking code files via AST...")
            
        all_chunks: List[CodeChunk] = []
        valid_extensions = {
            ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", 
            ".java", ".c", ".cpp", ".h", ".cs", ".html", ".css", ".json", ".md"
        }
        exclude_dirs = {
            "node_modules", "dist", "build", "__pycache__", "tests", "docs",
            "screenshots", "docker", "releases", "report", "evals", "scripts",
            "repos", "qdrant_db", "venv", "env", "htmlcov", "coverage",
            ".git", ".github", ".agents", ".claude", "public"
        }
        
        file_count = 0
        max_files = settings.MAX_FILES_PER_REPO
        truncated = False
        
        for root, dirs, files in os.walk(repo_path):
            # Ignore hidden, build, test, and config folders
            dirs[:] = [d for d in dirs if not d.startswith(".") and d.lower() not in exclude_dirs]
            for file in files:
                if file_count >= max_files:
                    truncated = True
                    break
                file_path = Path(root) / file
                if file_path.suffix.lower() in valid_extensions:
                    try:
                        # Skip oversized data or model files (> 300KB) to prevent payload explosion
                        if file_path.stat().st_size > 300_000:
                            continue
                        chunks = self.parser.parse_file(file_path, relative_to=repo_path)
                        all_chunks.extend(chunks)
                        file_count += 1
                    except Exception as e:
                        pass
            if file_count >= max_files:
                truncated = True
                break
                        
        if progress_callback:
            progress_callback(f"Generated {len(all_chunks)} AST code chunks across {file_count} files. Building Code Dependency Graph & Indexing...")
            
        # Build Code Dependency Graph
        self.dep_graph = CodeDependencyGraph(all_chunks)
        self.store.ingest_chunks(all_chunks, lineage_map)
        
        # Re-populate lineage in search results during lookup
        self.lineage_map = lineage_map
        self.current_repo_id = str(target).strip().rstrip("/")
        self.current_commit_sha = self.extractor.get_head_sha() if hasattr(self.extractor, "get_head_sha") else "unknown"
        
        stats = {
            "repo_path": str(repo_path),
            "commits_mined": len(commits),
            "chunks_indexed": len(all_chunks),
            "files_parsed": file_count,
            "truncated": truncated,
            "head_commit": self.current_commit_sha
        }
        if progress_callback:
            progress_callback("Ingestion complete!")
        return stats

    def hyde_expand_query(self, query: str) -> str:
        """Generates hypothetical code snippets to bridge natural language queries and code symbols."""
        if len(query.strip().split()) < 3:
            return query
            
        import os
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return query
            
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = (
                f"Generate a 2-line hypothetical code function snippet or key symbol names that would answer this query:\n"
                f"\"{query}\"\nReturn ONLY code/symbol names, no markdown explanations."
            )
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt
            )
            hypothetical_code = response.text.strip()
            if hypothetical_code:
                return f"{query}\n{hypothetical_code}"
        except Exception:
            pass
        return query

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_hyde: bool = True,
        mode: str = "hybrid_rerank",
        attach_lineage: bool = True,
    ) -> List[SearchResult]:
        """Retrieves top matches using optional HyDE query expansion and attaches Git lineage dynamically at query time."""
        search_query = self.hyde_expand_query(query) if use_hyde else query
        if mode == "hybrid_rerank":
            results = self.store.search(search_query, top_k=top_k)
        else:
            results = self.store.search(search_query, top_k=top_k, mode=mode)

        if not attach_lineage:
            return results
        
        # Load GitExtractor dynamically if not present (e.g. across CLI runs)
        if not self.extractor and settings.REPOS_DIR.exists():
            existing_repos = [d for d in settings.REPOS_DIR.iterdir() if d.is_dir()]
            if existing_repos:
                # Pick the most recently modified repo folder
                latest_repo = max(existing_repos, key=lambda p: p.stat().st_mtime)
                self.extractor = GitExtractor(str(latest_repo))
                
        for r in results:
            if self.extractor:
                try:
                    lineage = self.extractor.get_chunk_lineage(r.file_path, r.start_line, r.end_line)
                    if lineage:
                        r.lineage = [c.model_dump() if hasattr(c, 'model_dump') else c for c in lineage]
                except Exception:
                    pass
                    
            if not r.lineage and self.extractor:
                try:
                    r.lineage = [c.model_dump() if hasattr(c, 'model_dump') else c 
                                 for c in self.extractor.get_file_lineage(r.file_path)]
                except Exception:
                    pass
                    
            if self.dep_graph:
                try:
                    deps = self.dep_graph.get_related_symbols(r.name, r.file_path)
                    r.metadata["dependencies"] = deps
                except Exception:
                    pass
                    
        return results

    def clear_cache(self):
        """Delegates cache clearing to the vector store."""
        self.store.clear_cache()
        self.extractor = None
        self.dep_graph = None
        self.current_repo_id = ""
        self.current_commit_sha = ""
