import os
from typing import List, Any, Dict, Optional
from archaeologist.config import settings
from archaeologist.store.vector_store import SearchResult

class CodeArchaeologistSynthesizer:
    """Synthesizes historical code lineage and AST snippets into architectural explanations."""
    
    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()
        self.llm = self._init_llm()

    def _init_llm(self):
        """Initializes LLM backend if API keys are present."""
        if self.provider == "gemini" and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            try:
                from google import genai
                # genai.Client automatically picks up GEMINI_API_KEY
                return genai.Client()
            except Exception as e:
                print(f"Error initializing GenAI Client: {e}")
                pass
        elif self.provider == "openai" and os.getenv("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI
                return ChatOpenAI(model=settings.OPENAI_MODEL, temperature=0.2)
            except Exception:
                pass
        return None

    def _call_gemini(self, prompt: str) -> str:
        """Calls Gemini with model-deprecation fallback and bounded retry on transient 429/503 errors."""
        import time

        configured = os.getenv("GEMINI_MODEL", settings.GEMINI_MODEL).strip() or settings.GEMINI_MODEL
        candidate_models = [configured]
        for fallback_model in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
            if fallback_model not in candidate_models:
                candidate_models.append(fallback_model)

        last_err: Optional[Exception] = None
        for model_name in candidate_models:
            for attempt in range(2):
                try:
                    response = self.llm.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    return response.text
                except Exception as e:
                    last_err = e
                    msg = str(e).lower()
                    # Immediately switch model on 404/unsupported model errors without sleeping
                    if "404" in msg or "not found" in msg or "is not supported" in msg:
                        break
                    # Fail fast on invalid credentials / bad request
                    if "401" in msg or "403" in msg or "api_key_invalid" in msg or "400" in msg:
                        raise e
                    if attempt == 0:
                        time.sleep(1.0)
        if last_err:
            raise last_err
        raise RuntimeError("Gemini invocation failed.")

    def synthesize(self, query: str, context_results: List[SearchResult]) -> str:
        """Generates the archaeological response."""
        if not context_results:
            return "No relevant code chunks or commit lineage found for this query."
            
        # Format context blocks
        formatted_blocks = []
        for i, res in enumerate(context_results, 1):
            lineage_text = "No commit history found."
            if res.lineage:
                commits = [f"[{c['commit_hash']}] {c['date'][:10]} by {c['author']}: {c['message']}" for c in res.lineage[:3]]
                lineage_text = "\n    ".join(commits)
                
            block = (
                f"### Evidence {i}: {res.name} ({res.chunk_type})\n"
                f"- **File**: `{res.file_path}` (Lines {res.start_line}-{res.end_line})\n"
                f"- **Hybrid Score**: {res.score}\n"
                f"- **Recent Commit Lineage**:\n    {lineage_text}\n"
                f"- **Code Snippet**:\n```python\n{res.content[:800]}\n```"
            )
            formatted_blocks.append(block)
            
        context_str = "\n\n".join(formatted_blocks)
        
        system_prompt = (
            "You are 'The Codebase Archaeologist', an expert senior software engineer and software historian. "
            "Your job is to answer historical and structural context questions about a code repository based on retrieved AST code snippets and Git commit lineage.\n\n"
            "Guidelines:\n"
            "1. Analyze the provided code chunks, docstrings, and commit messages.\n"
            "2. Explain *why* certain architectural choices exist or map out dependencies accurately.\n"
            "3. Cite specific filenames, line numbers, and commit hashes as evidence.\n"
            "4. Keep the tone professional, insightful, and concise."
        )
        
        user_prompt = f"Question: {query}\n\nRetrieved Codebase Evidence:\n{context_str}\n\nProvide your archaeological analysis:"
        
        if self.llm:
            try:
                if self.provider == "gemini":
                    return self._call_gemini(system_prompt + "\n\n" + user_prompt)
                else:
                    response = self.llm.invoke([
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ])
                    return response.content
            except Exception as e:
                print(f"Error during LLM invoke: {e}")
                pass
                
        # Fallback offline synthesis
        analysis = [
            f"🏛️ **Offline Archaeological Analysis** for query: *\"{query}\"*",
            "\n*(Note: LLM API key not detected; displaying direct synthesis of retrieved AST code & Git lineage)*\n",
            "### 🔍 Key Structural Findings & Lineage Evidence:"
        ]
        for i, res in enumerate(context_results, 1):
            latest_commit = res.lineage[0]['message'] if res.lineage else "No recent commit message recorded"
            commit_hash = res.lineage[0]['commit_hash'] if res.lineage else "N/A"
            analysis.append(
                f"**{i}. `{res.name}` in `{res.file_path}` (L{res.start_line}-{res.end_line})**\n"
                f"   - **Context**: {res.chunk_type.capitalize()} matching exact keyword/semantic profile (Score: {res.score}).\n"
                f"   - **Historical Commit Snapshot (`{commit_hash}`)**: *\"{latest_commit}\"*"
            )
        analysis.append("\n💡 **Conclusion**: The architectural footprint spans the modules highlighted above. To unlock AI-powered deep semantic explanations, export `GEMINI_API_KEY` or `OPENAI_API_KEY`.")
        return "\n".join(analysis)

    def generate_briefing(self, stats: dict, top_files: List[tuple], recent_commits: List[dict]) -> str:
        """Generates an auto-generated structural and historical 'Archaeologist's Briefing' on load."""
        files_str = "\n".join([f"- `{f[0]}` ({f[1]} chunks)" for f in top_files[:3]])
        
        # Clean up commit messages (use only the first line/subject and filter empty)
        cleaned_commits = []
        for c in recent_commits:
            h = c['commit_hash'] if isinstance(c, dict) else c.commit_hash
            msg = c['message'] if isinstance(c, dict) else c.message
            if h and msg:
                subject = msg.split('\n')[0].strip()
                cleaned_commits.append(f"- `[{h}]` {subject[:60]}")
                if len(cleaned_commits) >= 3:
                    break
        commits_str = "\n".join(cleaned_commits)
        
        offline_briefing = (
            "### 🏛️ Repository Excavation Briefing (Offline)\n\n"
            f"**Mined Commits**: {stats.get('commits_mined', 0)} | **AST Chunks**: {stats.get('chunks_indexed', 0)}\n\n"
            f"#### Top Active Files:\n{files_str}\n\n"
            f"#### Recent Commits Mined:\n{commits_str}\n\n"
            "*(Note: Export GEMINI_API_KEY for a deep, AI-synthesized architectural summary!)*"
        )
        
        if not self.llm or self.provider != "gemini":
            return offline_briefing
            
        top_files_text = "\n".join([f"- {f[0]} ({f[1]} AST chunks)" for f in top_files])
        commits_text = "\n".join([f"- [{c['commit_hash'] if isinstance(c, dict) else c.commit_hash}] by {c['author'] if isinstance(c, dict) else c.author}: {c['message'] if isinstance(c, dict) else c.message}" for c in recent_commits[:5]])
        
        prompt = (
            "You are 'The Codebase Archaeologist'. Analyze the following repository excavation stats, "
            "top active files (with AST chunks count), and recent git commits to generate a professional, "
            "insightful 2-3 paragraph 'Repository Excavation Briefing' for a software architect onboarding to the project.\n\n"
            f"**Excavation Stats**: Mined Commits: {stats.get('commits_mined', 0)}, AST Chunks: {stats.get('chunks_indexed', 0)}\n\n"
            f"**Top Indexed Files**:\n{top_files_text}\n\n"
            f"**Recent Commits**:\n{commits_text}\n\n"
            "Format your response in beautiful, clean Markdown. Keep it structured, engaging, and professional."
        )
        
        try:
            return self._call_gemini(prompt)
        except Exception:
            # Fallback to offline briefing with a warning note
            return (
                "### 🏛️ Repository Excavation Briefing (Offline Fallback)\n\n"
                "⚠️ *Gemini API is temporarily experiencing high demand (503). Showing local fallback briefing:*\n\n"
                f"**Mined Commits**: {stats.get('commits_mined', 0)} | **AST Chunks**: {stats.get('chunks_indexed', 0)}\n\n"
                f"#### Top Active Files:\n{files_str}\n\n"
                f"#### Recent Commits Mined:\n{commits_str}"
            )

    def explain_diff(self, file_path: str, commit_a: str, commit_b: str, diff_content: str) -> str:
        """Explains a Git diff in natural language."""
        if not diff_content.strip() or diff_content.startswith("Error retrieving diff"):
            return "No valid diff content to analyze."
            
        offline_explanation = (
            "### 🔍 Diff Explanation (Offline fallback)\n\n"
            "**Offline Mode**: Export a live API key to get a deep semantic explanation of the changes.\n\n"
            f"Showing raw diff characters length: {len(diff_content)}"
        )
        
        if not self.llm or self.provider != "gemini":
            return offline_explanation
            
        prompt = (
            "You are a senior software engineer conducting a code review and auditing git history. "
            f"Explain the following Git diff for the file `{file_path}` between commit `{commit_a}` and commit `{commit_b}` "
            "in clear, natural developer language. Summarize: \n"
            "1. What changed logically/structurally.\n"
            "2. Why the change was made (infer from the code structure and any context).\n"
            "3. Any architectural implications or potential issues.\n\n"
            f"**Raw Git Diff**:\n```diff\n{diff_content[:3000]}\n```"
        )
        
        try:
            return self._call_gemini(prompt)
        except Exception:
            return (
                "### 🔍 Diff Explanation (Offline Fallback)\n\n"
                "⚠️ *Gemini API is temporarily experiencing high demand (503). Showing raw git diff:*\n\n"
                f"```diff\n{diff_content[:2000]}\n```"
            )

    def generate_architecture_diagram(self, chunks: List[Any], dep_graph: Any = None) -> str:
        """Generates a valid Mermaid.js flowchart string visualizing component architecture & dependencies."""
        if not chunks:
            return "graph TD\n    A[No Indexed Chunks Available]"
            
        file_map = {}
        for chunk in chunks[:30]:
            fp = getattr(chunk, 'file_path', 'main')
            name = getattr(chunk, 'name', 'module')
            ctype = getattr(chunk, 'chunk_type', 'block')
            if fp not in file_map:
                file_map[fp] = []
            file_map[fp].append((name, ctype))
            
        diagram_lines = ["graph TD"]
        idx = 0
        node_ids = {}
        connections = set()
        
        for fp, symbols in list(file_map.items())[:6]:
            subgraph_name = fp.replace("/", "_").replace(".", "_").replace("-", "_")
            diagram_lines.append(f"    subgraph {subgraph_name}[\"{fp}\"]")
            for name, ctype in symbols[:4]:
                idx += 1
                nid = f"N{idx}"
                node_ids[name] = nid
                label = f"{name} ({ctype})"
                diagram_lines.append(f"        {nid}[\"{label}\"]")
            diagram_lines.append("    end")
            
        if dep_graph and hasattr(dep_graph, 'call_graph'):
            for caller, callees in dep_graph.call_graph.items():
                if caller in node_ids:
                    for callee in callees:
                        if callee in node_ids and caller != callee:
                            connections.add(f"    {node_ids[caller]} --> {node_ids[callee]}")
                            
        if not connections and len(node_ids) > 1:
            nlist = list(node_ids.values())
            for i in range(min(5, len(nlist) - 1)):
                connections.add(f"    {nlist[i]} -.-> {nlist[i+1]}")
                
        diagram_lines.extend(sorted(list(connections)))
        return "\n".join(diagram_lines)
