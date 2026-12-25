import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
import pandas as pd
import altair as alt
import os
import time
import uuid
try:
    for k, v in getattr(st, "secrets", {}).items():
        if isinstance(v, str) and k not in os.environ:
            os.environ[k] = v
except Exception:
    pass

from archaeologist.query.retriever import CodebaseRetriever
from archaeologist.query.synthesizer import CodeArchaeologistSynthesizer
from archaeologist.store.supabase_store import SupabaseVectorStore
from archaeologist.store.redis_cache import RedisQueryCache
from archaeologist.store.vector_store import SearchResult

st.set_page_config(
    page_title="The Codebase Archaeologist",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Premium Custom CSS Styling (Dark Theme, Glassmorphism, Neon Accents, Custom Font)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;700&family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');
    
    /* Global Background & Typography */
    .stApp {
        background: linear-gradient(135deg, #09090e 0%, #120e2e 50%, #09090e 100%);
        color: #f8fafc;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Custom headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Title Styling */
    .hero-title {
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.1rem;
        font-family: 'Space Grotesk', sans-serif;
        letter-spacing: -0.02em;
    }
    
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(129, 140, 248, 0.5);
        transform: translateY(-2px);
        box-shadow: 0 12px 40px 0 rgba(129, 140, 248, 0.15);
    }
    
    /* Key Metric Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Space Grotesk', sans-serif;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
        font-weight: 600;
    }
    
    /* Evidence Badge */
    .badge {
        background: linear-gradient(135deg, #38bdf8, #6366f1);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        display: inline-block;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Timeline styling */
    .timeline-container {
        padding-left: 10px;
        margin-top: 1.5rem;
    }
    .timeline-item {
        border-left: 2px solid rgba(129, 140, 248, 0.3);
        padding-left: 1.5rem;
        position: relative;
        padding-bottom: 1.5rem;
    }
    .timeline-item:last-child {
        border-left: 2px solid transparent;
    }
    .timeline-dot {
        width: 12px;
        height: 12px;
        background: #818cf8;
        border-radius: 50%;
        position: absolute;
        left: -7px;
        top: 6px;
        box-shadow: 0 0 10px #818cf8, 0 0 20px #818cf8;
        transition: all 0.3s ease;
    }
    .timeline-item:hover .timeline-dot {
        background: #38bdf8;
        box-shadow: 0 0 12px #38bdf8, 0 0 25px #38bdf8;
        transform: scale(1.2);
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(9, 9, 14, 0.85) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    
    /* Tabs custom border styling */
    div[data-baseweb="tab-list"] {
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }
    button[data-baseweb="tab"] {
        color: #94a3b8 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #818cf8 !important;
        border-bottom-color: #818cf8 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_retriever():
    return CodebaseRetriever()

@st.cache_resource
def get_query_cache():
    return RedisQueryCache()

@st.cache_data(ttl=30)
def fetch_recent_history(limit: int = 5):
    """Caches Supabase history queries briefly so UI reruns stay instantaneous."""
    sb_inst = SupabaseVectorStore()
    if not sb_inst.is_configured():
        return []
    return sb_inst.get_recent_history(limit=limit)

def _get_cache_context(retriever) -> tuple[str, str]:
    """Safely extracts (repo_id, commit_sha) even across hot-reloaded cache instances."""
    if hasattr(retriever, "get_cache_context"):
        try:
            return retriever.get_cache_context()
        except Exception:
            pass
    repo_id = st.session_state.get("repo_input_val", "default_repo").strip().rstrip("/") or "default_repo"
    commit_sha = st.session_state.get("stats", {}).get("head_commit", "unversioned")
    return repo_id, commit_sha

def render_evidence_card(ev):
    # Convert raw score to simple, human-friendly confidence rating
    match_rating = "🔥 Strong Match" if ev.score >= 0.03 else "⚡ Relevant Match"
    
    # Format git commit lineage subjects
    lineage_html = ""
    if ev.lineage:
        for c in ev.lineage[:2]:
            h = c.get('commit_hash', '') if isinstance(c, dict) else c.commit_hash
            msg = c.get('message', '') if isinstance(c, dict) else c.message
            subject = msg.split('\n')[0].strip()
            lineage_html += f"<div style='font-size:0.8rem; color:#c084fc; margin-bottom:2px;'><code>{h}</code>: {subject[:60]}</div>"
    else:
        lineage_html = "<div style='font-size:0.8rem; color:#94a3b8;'>No recent commit lineage available.</div>"

    # Dependency graph metadata
    deps_html = ""
    deps = ev.metadata.get("dependencies", {}) if ev.metadata else {}
    if deps:
        callees = deps.get("callees", [])
        callers = deps.get("callers", [])
        if callees or callers:
            deps_html += "<div style='margin-top:6px; font-size:0.8rem; color:#94a3b8;'>"
            if callers:
                deps_html += f"<strong>Callers:</strong> <code>{', '.join(callers[:3])}</code> "
            if callees:
                deps_html += f"<strong>Callees:</strong> <code>{', '.join(callees[:3])}</code>"
            deps_html += "</div>"

    st.markdown(f"""
    <div class="glass-card" style="margin-bottom: 1rem; border-left: 4px solid #818cf8;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <span class="badge" style="background:linear-gradient(135deg, #38bdf8, #6366f1);">{ev.chunk_type.upper()}</span>
            <span style="font-size:0.85rem; color:#818cf8; font-weight:bold;">{match_rating}</span>
        </div>
        <h4 style="margin: 0 0 6px 0; color:#f8fafc; font-family:'Space Grotesk', sans-serif;"><code>{ev.name}</code></h4>
        <p style="font-size:0.85rem; color:#94a3b8; margin: 4px 0;">📁 <strong>File Path:</strong> <code>{ev.file_path}</code> (Lines {ev.start_line} - {ev.end_line})</p>
        {deps_html}
        <div style="margin-top:8px; border-top: 1px solid rgba(255,255,255,0.06); padding-top:8px;">
            <p style="font-size:0.85rem; color:#f8fafc; font-weight:600; margin-bottom:4px;">⏳ Code Evolution History (Line-Range Blame):</p>
            {lineage_html}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("👁️ View Source Code Snippet", expanded=False):
        st.code(ev.content, language=ev.language)



# Initialize Session State
if "retriever" not in st.session_state:
    st.session_state.retriever = get_retriever()
if "query_cache" not in st.session_state:
    st.session_state.query_cache = get_query_cache()
if "client_session_id" not in st.session_state:
    st.session_state.client_session_id = str(uuid.uuid4())[:12]

# Auto-detect cached database
if "ingested" not in st.session_state:
    if st.session_state.retriever.store.chunks:
        st.session_state.ingested = True
        st.session_state.stats = {
            "commits_mined": len(st.session_state.retriever.store.lineage_map.values()) or "300 (Cached)",
            "chunks_indexed": len(st.session_state.retriever.store.chunks)
        }
    else:
        st.session_state.ingested = False

if "repo_input_val" not in st.session_state:
    st.session_state.repo_input_val = "https://github.com/paperclipai/paperclip"
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "🏠 Welcome Hub"
if "stats" not in st.session_state:
    st.session_state.stats = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_results" not in st.session_state:
    st.session_state.last_results = []

# Sidebar - Ingestion Controls
with st.sidebar:
    st.markdown("### 🧭 Navigation")
    nav_options = ["🏠 Welcome Hub"]
    if st.session_state.ingested:
        nav_options.append("⛏️ Excavation Workspace")
        
    page = st.radio(
        "Select Page",
        options=nav_options,
        index=nav_options.index(st.session_state.nav_page) if st.session_state.nav_page in nav_options else 0,
        label_visibility="collapsed"
    )
    st.session_state.nav_page = page
    
    st.markdown("---")
    st.markdown("### ⚙️ Repository Excavation")
    repo_input = st.text_input(
        "Target Repository URL or Path",
        value=st.session_state.repo_input_val,
        key="repo_input_val",
        help="Git URL or local folder path"
    )
    
    if st.button("🚀 Excavate & Index", width="stretch", type="primary"):
        error_msg = None
        with st.status(" Excavating codebase...", expanded=True) as status:
            try:
                st.write("Cloning repository & mining Git commit lineage...")
                stats = st.session_state.retriever.ingest_repository(
                    repo_input,
                    progress_callback=lambda m: st.write(f"⏳ {m}")
                )
                st.session_state.stats = stats
                st.session_state.ingested = True
                
                # Cloud sync to Supabase pgvector if credentials configured (capped to avoid UI timeouts)
                try:
                    sb_store = SupabaseVectorStore()
                    if sb_store.is_configured():
                        sb_chunks = list(st.session_state.retriever.store.chunks.values())[:300]
                        st.write(f"⏳ Syncing {len(sb_chunks)} AST chunks to Supabase...")
                        sb_store.ingest_chunks(sb_chunks, st.session_state.retriever.store.lineage_map)
                        st.session_state.supabase_synced = len(sb_chunks)
                except Exception as sb_err:
                    print(f"Supabase sync notice: {sb_err}")

                # Clear stale cache and logs from previous repository excavations
                st.session_state.pop("briefing", None)
                st.session_state.chat_history = []
                st.session_state.last_results = []
                st.session_state.nav_page = "⛏️ Excavation Workspace"
                status.update(label="✔ Excavation Complete!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="❌ Excavation Failed", state="error", expanded=False)
                error_msg = str(e)
                
        if error_msg:
            st.error(f"Failed to index repository: {error_msg}")
        elif st.session_state.ingested:
            st.success("Codebase successfully indexed into Qdrant!")
            if st.session_state.stats.get("truncated"):
                st.warning(f"⚠️ Note: Repository was capped at top {st.session_state.stats.get('files_parsed')} files.")
            st.rerun()
            
    if st.session_state.ingested and st.session_state.stats:
        st.markdown("---")
        st.markdown("#### 📊 Current Metrics")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{st.session_state.stats.get("commits_mined", 0)}</div>
                <div class="metric-label">Commits Mined</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{st.session_state.stats.get("chunks_indexed", 0)}</div>
                <div class="metric-label">AST Chunks</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Background Auto-Briefing Generation
        chunks = list(st.session_state.retriever.store.chunks.values())
        if chunks and "briefing" not in st.session_state:
            file_chunk_counts = {}
            for chunk in chunks:
                file_chunk_counts[chunk.file_path] = file_chunk_counts.get(chunk.file_path, 0) + 1
            top_files = sorted(file_chunk_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            
            commits = []
            if st.session_state.retriever.extractor:
                try:
                    commits = st.session_state.retriever.extractor.mine_commit_history(max_commits=10)
                except Exception:
                    pass
            if not commits and st.session_state.retriever.store.lineage_map:
                unique_commits = {}
                for file_path, file_commits in st.session_state.retriever.store.lineage_map.items():
                    for c in file_commits:
                        unique_commits[c["commit_hash"]] = c
                commits = sorted(unique_commits.values(), key=lambda x: x.get("date", ""), reverse=True)[:10]
                
            synthesizer = CodeArchaeologistSynthesizer()
            with st.spinner("Analyzing repository briefing..."):
                briefing_text = synthesizer.generate_briefing(st.session_state.stats, top_files, commits)
                st.session_state.briefing = briefing_text
                
        # Export Report Button
        if "briefing" in st.session_state:
            report_text = f"""# Archaeological Excavation Report: {repo_input}

## Repository Summary
- **Commits Mined**: {st.session_state.stats.get("commits_mined", 0)}
- **AST Chunks Mined**: {st.session_state.stats.get("chunks_indexed", 0)}

## Executive Briefing
{st.session_state.briefing}

## Q&A Exploration History
"""
            for msg in st.session_state.chat_history:
                role_name = "User" if msg["role"] == "user" else "Archaeologist Assistant"
                report_text += f"\n### {role_name}\n{msg['content']}\n"
                
            st.markdown("---")
            st.download_button(
                label="📥 Export Archaeology Report",
                data=report_text,
                file_name="archaeology_report.md",
                mime="text/markdown",
                width="stretch"
            )
            
        # Reset & Clear Workspace Button (visible if ingested)
        st.markdown("---")
        if st.button("🗑️ Reset & Clear Workspace", type="secondary", width="stretch"):
            with st.spinner("Clearing local caches & database collection..."):
                retriever = st.session_state.retriever
                if hasattr(retriever, "clear_cache"):
                    retriever.clear_cache()
                else:
                    # Safe fallback for hot-reloaded active cache sessions
                    try:
                        retriever.store.clear_cache()
                    except Exception:
                        pass
                    retriever.extractor = None
                    
                st.session_state.ingested = False
                st.session_state.stats = {}
                st.session_state.chat_history = []
                st.session_state.last_results = []
                st.session_state.pop("briefing", None)
                st.session_state.nav_page = "🏠 Welcome Hub"
            st.rerun()

    # ⚡ Redis Query Cache & Rate-Limit Telemetry
    st.markdown("---")
    st.markdown("### ⚡ Query Cache & Guardrails")
    try:
        qcache = st.session_state.query_cache
        cstats = qcache.get_stats()
        if cstats["enabled"]:
            st.caption(f"🟢 Redis Active (`{cstats['backend']}`) • TTL `{cstats['ttl_seconds']//3600}h`")
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Hits", cstats["hits"])
            rc2.metric("Misses", cstats["misses"])
            rc3.metric("Hit %", f"{round(cstats['hit_rate_percent'])}%")
        else:
            st.caption("⚪ Redis Cache: Off (fail-open). Set `UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN` or `REDIS_URL` to enable.")
    except Exception:
        pass

    # 📜 Persistent History Section from Supabase
    st.markdown("---")
    st.markdown("### 📜 Past Query History")
    try:
        sb_inst = SupabaseVectorStore()
        if sb_inst.is_configured():
            history_records = fetch_recent_history(limit=5)
            if history_records:
                for h in history_records:
                    q_text = h.get("question", "Query")
                    with st.expander(f"💬 {q_text[:30]}..."):
                        st.caption(f"📁 **Repo:** `{h.get('repo_url', 'Unknown')}`")
                        st.caption(f"🕒 **Time:** {h.get('created_at', '')[:16]}")
                        st.markdown(f"**Answer:**\n{h.get('answer', '')}")
            else:
                st.caption("No past questions logged yet.")
        else:
            st.caption("Connect Supabase to persist Q&A history.")
    except Exception:
        pass

if st.session_state.nav_page == "🏠 Welcome Hub":
    # Main Hero Header
    st.markdown('<div class="hero-title">The Codebase Archaeologist</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Uncover technical debt, architectural evolution, and historical context across entire Git repositories.</div>', unsafe_allow_html=True)

    # Feature Showcase (3 Columns)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="glass-card" style="height: 230px; border-top: 4px solid #38bdf8;">
            <div style="font-size: 2rem; margin-bottom: 8px;">🔬</div>
            <h4 style="margin: 0 0 8px 0; color: #f8fafc; font-family:'Space Grotesk', sans-serif;">AST-Aware Chunking</h4>
            <p style="font-size: 0.85rem; color: #94a3b8; line-height: 1.4; margin: 0;">
                Extracts codebases by logical functions, classes, and structs (Python, JS/TS, Go, Rust) rather than arbitrary text windows, preserving logical execution boundaries.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="glass-card" style="height: 230px; border-top: 4px solid #a855f7;">
            <div style="font-size: 2rem; margin-bottom: 8px;">⏳</div>
            <h4 style="margin: 0 0 8px 0; color: #f8fafc; font-family:'Space Grotesk', sans-serif;">Git Lineage Mining</h4>
            <p style="font-size: 0.85rem; color: #94a3b8; line-height: 1.4; margin: 0;">
                Automatically traces authors, dates, and diff history for every code snippet. Instantly maps current functions to their historical origin commits.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="glass-card" style="height: 230px; border-top: 4px solid #f43f5e;">
            <div style="font-size: 2rem; margin-bottom: 8px;">🤖</div>
            <h4 style="margin: 0 0 8px 0; color: #f8fafc; font-family:'Space Grotesk', sans-serif;">AI Code Reviewer</h4>
            <p style="font-size: 0.85rem; color: #94a3b8; line-height: 1.4; margin: 0;">
                Ask architectural questions about code evolution, technical debt, or select any file and two commits to get a natural-language semantic review.
            </p>
        </div>
        """, unsafe_allow_html=True)



    pass

elif st.session_state.nav_page == "⛏️ Excavation Workspace" and st.session_state.ingested:
    # Set up Tabs
    tab_search, tab_timeline, tab_diff, tab_analytics = st.tabs([
        "🏛️ Archaeological Search", 
        "⏳ Git Lineage Timeline", 
        "🔍 Semantic Diff Explainer",
        "📊 Codebase Analytics"
    ])
    
    # ------------------ TAB 1: SEARCH & CHAT ------------------
    with tab_search:
        if "briefing" in st.session_state:
            with st.expander("🏛️ View Excavation Briefing", expanded=True):
                st.markdown(st.session_state.briefing)
                
        # Query Interface
        query = st.chat_input("Ask an archaeological question (e.g. 'Why did we choose Redis or make architectural changes?')")
        
        # Display Chat History
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("telemetry"):
                    st.caption(msg["telemetry"])
                if "evidence" in msg and msg["evidence"]:
                    with st.expander("🔍 View Retrieved AST Evidence & Lineage"):
                        for ev in msg["evidence"]:
                            render_evidence_card(ev)
                            
        if query:
            # Add user query
            st.session_state.chat_history.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
                
            with st.chat_message("assistant"):
                qcache = st.session_state.query_cache
                rl = qcache.check_rate_limit(st.session_state.client_session_id)
                if not rl.allowed:
                    warn_msg = f"⏳ Rate limit reached ({rl.limit} queries per {rl.reset_in_sec}s window). Please wait a moment before asking again."
                    st.warning(warn_msg)
                    st.session_state.chat_history.append({"role": "assistant", "content": warn_msg})
                else:
                    t0 = time.perf_counter()
                    repo_id, commit_sha = _get_cache_context(st.session_state.retriever)
                    cached = qcache.get_cached_response(repo_id, commit_sha, query, top_k=4)

                    cache_hit = False
                    results = []
                    answer = ""
                    if cached is not None:
                        try:
                            results = [
                                SearchResult(**ev) if isinstance(ev, dict) else ev
                                for ev in cached.get("evidence", [])
                            ]
                            answer = cached["answer"]
                            cache_hit = True
                        except Exception:
                            cache_hit = False

                    if not cache_hit:
                        with st.spinner("Excavating evidence & synthesizing historical answer..."):
                            results = st.session_state.retriever.retrieve(query, top_k=4)
                            synthesizer = CodeArchaeologistSynthesizer()
                            answer = synthesizer.synthesize(query, results)
                            evidence_data = [
                                r.model_dump() if hasattr(r, "model_dump") else r
                                for r in results
                            ]
                            qcache.set_cached_response(repo_id, commit_sha, query, 4, answer, evidence_data)

                    st.session_state.last_results = results
                    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

                    if cache_hit:
                        telemetry = f"⚡ Redis Cache Hit ({qcache.backend}) • {latency_ms} ms • 0 LLM tokens • Commit `{commit_sha}`"
                    elif qcache.is_enabled():
                        telemetry = f"🔍 Live RAG Synthesis • {latency_ms} ms • Cached for commit `{commit_sha}`"
                    else:
                        telemetry = f"🔍 Live RAG Synthesis • {latency_ms} ms • Commit `{commit_sha}`"

                    st.markdown(answer)
                    st.caption(telemetry)

                    if results:
                        with st.expander("🔍 View Retrieved AST Evidence & Lineage", expanded=True):
                            for ev in results:
                                render_evidence_card(ev)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "telemetry": telemetry,
                        "evidence": results
                    })

                    # Save Q&A to Supabase persistent history
                    try:
                        sb_store = SupabaseVectorStore()
                        repo_target = st.session_state.get("repo_input_val", "Unknown")
                        if sb_store.save_query_history(repo_target, query, answer):
                            fetch_recent_history.clear()
                    except Exception:
                        pass
                
        # Side-by-Side Comparison of last search results
        if st.session_state.last_results:
            st.markdown("---")
            st.markdown("### ⚖️ Side-by-Side AST Comparison")
            res_names = [f"{r.name} ({r.chunk_type})" for r in st.session_state.last_results]
            
            comp_col1, comp_col2 = st.columns(2)
            with comp_col1:
                choice1 = st.selectbox("Select Left Chunk", res_names, index=0, key="left_choice")
            with comp_col2:
                choice2 = st.selectbox("Select Right Chunk", res_names, index=min(1, len(res_names)-1), key="right_choice")
                
            chunk1 = next(r for r in st.session_state.last_results if f"{r.name} ({r.chunk_type})" == choice1)
            chunk2 = next(r for r in st.session_state.last_results if f"{r.name} ({r.chunk_type})" == choice2)
            
            rating1 = "🔥 Strong Match" if chunk1.score >= 0.03 else "⚡ Relevant Match"
            rating2 = "🔥 Strong Match" if chunk2.score >= 0.03 else "⚡ Relevant Match"
            
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown(f"""
                <div class="glass-card" style="border-top: 4px solid #38bdf8;">
                    <span class="badge" style="background:#38bdf8;">{chunk1.chunk_type.upper()}</span>
                    <h4><code>{chunk1.name}</code></h4>
                    <p style="font-size:0.9rem; color:#94a3b8;"><strong>File</strong>: <code>{chunk1.file_path}</code> (L{chunk1.start_line}-{chunk1.end_line})</p>
                    <p style="font-size:0.9rem; color:#38bdf8; font-weight:bold;"><strong>Relevance</strong>: {rating1} (Score: {chunk1.score})</p>
                </div>
                """, unsafe_allow_html=True)
                st.code(chunk1.content, language=chunk1.language)
            with col_c2:
                st.markdown(f"""
                <div class="glass-card" style="border-top: 4px solid #a855f7;">
                    <span class="badge" style="background:#a855f7;">{chunk2.chunk_type.upper()}</span>
                    <h4><code>{chunk2.name}</code></h4>
                    <p style="font-size:0.9rem; color:#94a3b8;"><strong>File</strong>: <code>{chunk2.file_path}</code> (L{chunk2.start_line}-{chunk2.end_line})</p>
                    <p style="font-size:0.9rem; color:#a855f7; font-weight:bold;"><strong>Relevance</strong>: {rating2} (Score: {chunk2.score})</p>
                </div>
                """, unsafe_allow_html=True)
                st.code(chunk2.content, language=chunk2.language)
                
    # ------------------ TAB 2: GIT LINEAGE TIMELINE ------------------
    with tab_timeline:
        st.markdown("### ⏳ Repository Commit Timeline")
        st.markdown("Browse through the overall historical commits mined from the repository.")
        
        commits = []
        if st.session_state.retriever.extractor:
            try:
                commits = st.session_state.retriever.extractor.mine_commit_history(max_commits=100)
            except Exception:
                pass
                
        if not commits and st.session_state.retriever.store.lineage_map:
            # Fallback to cached lineage map
            unique_commits = {}
            for file_path, file_commits in st.session_state.retriever.store.lineage_map.items():
                for c in file_commits:
                    unique_commits[c["commit_hash"]] = c
            commits = sorted(unique_commits.values(), key=lambda x: x.get("date", ""), reverse=True)
            
        if commits:
            search_timeline = st.text_input("🔍 Filter commits by message or author...")
            
            st.markdown('<div class="timeline-container">', unsafe_allow_html=True)
            count = 0
            for c in commits:
                msg = c.message if hasattr(c, 'message') else c.get('message', '')
                author = c.author if hasattr(c, 'author') else c.get('author', '')
                commit_hash = c.commit_hash if hasattr(c, 'commit_hash') else c.get('commit_hash', '')
                date = c.date if hasattr(c, 'date') else c.get('date', '')
                files_changed = c.files_changed if hasattr(c, 'files_changed') else c.get('files_changed', [])
                
                if search_timeline:
                    if search_timeline.lower() not in msg.lower() and search_timeline.lower() not in author.lower():
                        continue
                        
                st.markdown(f"""
                <div class="timeline-item">
                    <div class="timeline-dot"></div>
                    <div style="font-weight:bold; color:#f8fafc; font-size:1.1rem; font-family:'Space Grotesk', sans-serif;">{msg}</div>
                    <div style="font-size:0.85rem; color:#94a3b8; margin: 4px 0;">
                        <code>{commit_hash}</code> • {date[:10]} • by <strong>{author}</strong>
                    </div>
                    <div style="font-size:0.8rem; color:#818cf8;">
                        📁 {len(files_changed)} files modified
                    </div>
                </div>
                """, unsafe_allow_html=True)
                count += 1
                if count >= 30:  # Display top 30
                    break
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("No commit lineage history is currently available. Excavate the repository first.")
            
    # ------------------ TAB 3: SEMANTIC DIFF EXPLAINER ------------------
    with tab_diff:
        st.markdown("### 🔍 Semantic Diff Explainer")
        st.markdown("Select a file and compare two historical commits to get a natural language AI explanation of what changed and why.")
        
        chunks = list(st.session_state.retriever.store.chunks.values())
        if chunks:
            unique_files = sorted(list(set(c.file_path for c in chunks)))
            selected_file = st.selectbox("Select File to Audit", unique_files, key="diff_file_select")
            
            # Fetch commits that modified this specific file
            commits = []
            if st.session_state.retriever.extractor:
                try:
                    commits = st.session_state.retriever.extractor.get_file_lineage(selected_file)
                except Exception:
                    pass
            if not commits and st.session_state.retriever.store.lineage_map:
                normalized = selected_file.replace("\\", "/")
                commits = st.session_state.retriever.store.lineage_map.get(normalized, [])
                
            # Fallback to general commit list if no file-specific lineage is found
            if not commits:
                if st.session_state.retriever.extractor:
                    try:
                        commits = st.session_state.retriever.extractor.mine_commit_history(max_commits=50)
                    except Exception:
                        pass
                if not commits and st.session_state.retriever.store.lineage_map:
                    unique_commits = {}
                    for file_path, file_commits in st.session_state.retriever.store.lineage_map.items():
                        for c in file_commits:
                            unique_commits[c["commit_hash"]] = c
                    commits = sorted(unique_commits.values(), key=lambda x: x.get("date", ""), reverse=True)
                
            if commits:
                commit_options = [f"{c.commit_hash if hasattr(c, 'commit_hash') else c.get('commit_hash', '')} - {c.message[:50] if hasattr(c, 'message') else c.get('message', '')[:50]}" for c in commits]
                
                col_a, col_b = st.columns(2)
                with col_a:
                    commit_a_choice = st.selectbox("Compare from (Commit A - Older)", commit_options, index=min(1, len(commit_options)-1), key="diff_commit_a")
                with col_b:
                    commit_b_choice = st.selectbox("Compare to (Commit B - Newer)", commit_options, index=0, key="diff_commit_b")
                    
                hash_a = commit_a_choice.split(" - ")[0]
                hash_b = commit_b_choice.split(" - ")[0]
                
                if st.button("🔍 Explain Differences", type="primary", width="stretch"):
                    with st.spinner("Extracting git diff..."):
                        diff_text = ""
                        if st.session_state.retriever.extractor:
                            diff_text = st.session_state.retriever.extractor.get_file_diff(selected_file, hash_a, hash_b)
                        else:
                            diff_text = "Error: Local git repository extractor is not available in cloud fallback."
                            
                    if diff_text and not diff_text.startswith("Error"):
                        st.markdown("#### 📝 AI Semantic Explanation")
                        synthesizer = CodeArchaeologistSynthesizer()
                        with st.spinner("Synthesizing code review..."):
                            explanation = synthesizer.explain_diff(selected_file, hash_a, hash_b, diff_text)
                        with st.container(border=True):
                            st.markdown(explanation)
                    else:
                        st.error(f"Could not retrieve diff or file was not present: {diff_text or 'No changes detected.'}")
            else:
                st.warning("No commits found to compare.")
        else:
            st.warning("No chunks available. Index a repository first.")

    # ------------------ TAB 4: CODEBASE ANALYTICS ------------------
    with tab_analytics:
        st.markdown("### 📊 Codebase Structure & Language Distribution")
        
        chunks = list(st.session_state.retriever.store.chunks.values())
        if chunks:
            # Compute distribution values
            lang_counts = {}
            type_counts = {}
            unique_files = set()
            total_lines = 0
            
            for chunk in chunks:
                lang_counts[chunk.language] = lang_counts.get(chunk.language, 0) + 1
                type_counts[chunk.chunk_type] = type_counts.get(chunk.chunk_type, 0) + 1
                unique_files.add(chunk.file_path)
                total_lines += (chunk.end_line - chunk.start_line + 1)
                
            # Row 1: Key Summary Stats
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{len(unique_files)}</div>
                    <div class="metric-label">Unique Files</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{len(chunks)}</div>
                    <div class="metric-label">AST Code Chunks</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{total_lines}</div>
                    <div class="metric-label">Lines of Code Indexed</div>
                </div>
                """, unsafe_allow_html=True)
            with col4:
                top_lang = max(lang_counts.items(), key=lambda x: x[1])[0] if lang_counts else "None"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="color: #c084fc; background: linear-gradient(90deg, #c084fc, #f472b6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{top_lang.upper()}</div>
                    <div class="metric-label">Primary Language</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("---")
            
            # Health & Technical Debt Scorecard
            from archaeologist.ingest.health_auditor import CodebaseHealthAuditor
            auditor = CodebaseHealthAuditor()
            health = auditor.analyze_health(chunks, st.session_state.retriever.store.lineage_map)
            
            st.markdown("#### 🏥 Codebase Health & Technical Debt Audit")
            h_col1, h_col2, h_col3, h_col4 = st.columns(4)
            with h_col1:
                st.metric("Health Index Score", f"{health['health_score']}/100")
            with h_col2:
                st.metric("Risk Assessment", health['risk_level'])
            with h_col3:
                st.metric("Avg Chunk Size", f"{health['avg_chunk_lines']} lines")
            with h_col4:
                st.metric("Oversized Chunks (>80L)", f"{health['oversized_chunks']} ({health['oversized_ratio_percent']}%)")
                
            st.markdown("---")
            
            # Row 2: Charts
            chart_col1, chart_col2 = st.columns(2)
            
            with chart_col1:
                st.markdown("#### 🌐 Languages Breakdown")
                lang_df = pd.DataFrame([{"Language": k.upper(), "Count": v} for k, v in lang_counts.items()])
                lang_chart = alt.Chart(lang_df).mark_arc(innerRadius=50, cornerRadius=4).encode(
                    theta=alt.Theta(field="Count", type="quantitative"),
                    color=alt.Color(field="Language", type="nominal", scale=alt.Scale(scheme="darkmulti")),
                    tooltip=["Language", "Count"]
                ).properties(height=280)
                st.altair_chart(lang_chart, use_container_width=True)
                
            with chart_col2:
                st.markdown("#### 🧩 Structural AST Node Types")
                type_df = pd.DataFrame([{"Type": k.upper(), "Count": v} for k, v in type_counts.items()])
                type_chart = alt.Chart(type_df).mark_bar(cornerRadius=4).encode(
                    x=alt.X("Count:Q", title="Chunk Count"),
                    y=alt.Y("Type:N", sort="-x", title="AST Chunk Type"),
                    color=alt.Color("Type:N", legend=None, scale=alt.Scale(scheme="purples")),
                    tooltip=["Type", "Count"]
                ).properties(height=280)
                st.altair_chart(type_chart, use_container_width=True)
                
            # Row 3: Leaderboard & Architecture Diagram
            st.markdown("---")
            col_l, col_d = st.columns([1, 1.2])
            
            with col_l:
                st.markdown("#### 🏆 Leaderboard: Top Files by AST Chunks")
                file_chunk_counts = {}
                for chunk in chunks:
                    file_chunk_counts[chunk.file_path] = file_chunk_counts.get(chunk.file_path, 0) + 1
                top_files = sorted(file_chunk_counts.items(), key=lambda x: x[1], reverse=True)[:6]
                
                leader_df = pd.DataFrame(top_files, columns=["File Path", "AST Chunks"])
                st.table(leader_df)
                
            with col_d:
                st.markdown("#### 🏛️ Codebase Component Architecture Map")
                synthesizer = CodeArchaeologistSynthesizer()
                dep_graph = getattr(st.session_state.retriever, 'dep_graph', None)
                diagram_code = synthesizer.generate_architecture_diagram(chunks, dep_graph)
                
                with st.container(border=True):
                    st.markdown("```mermaid\n" + diagram_code + "\n```")
                    
            # Row 4: Live RAG Benchmark & Ablation Evaluation Suite
            st.markdown("---")
            st.markdown("#### 📊 RAG Retrieval Benchmark & Ablation")
            if st.button("⚡ Run Live RAG Evaluation Benchmark", type="secondary"):
                with st.spinner("Running BM25 vs Dense vs Hybrid RRF + Rerank ablation benchmark..."):
                    from evals.evaluate_rag import RAGEvaluator
                    evaluator = RAGEvaluator(retriever=st.session_state.retriever)
                    ablation_report = evaluator.run_ablation(top_k=4, use_hyde=False)
                    eval_metrics = ablation_report["hybrid_rerank"]

                    st.caption(
                        f"Evaluated `{eval_metrics['eval_count']}` queries on dataset `{eval_metrics['dataset_name']}` (top-k=4)"
                    )
                    e_col1, e_col2, e_col3, e_col4 = st.columns(4)
                    with e_col1:
                        st.metric("HitRate@4", f"{eval_metrics['hit_rate_at_k']*100:.1f}%")
                    with e_col2:
                        st.metric("MRR", f"{eval_metrics['mrr']:.3f}")
                    with e_col3:
                        st.metric("Recall@4", f"{eval_metrics['context_recall']*100:.1f}%")
                    with e_col4:
                        st.metric("Precision@4", f"{eval_metrics['context_precision']*100:.1f}%")

                    with st.expander("📈 Baseline Ablation Comparison (BM25 vs Dense vs Hybrid RRF + Rerank)", expanded=True):
                        ablation_rows = [
                            {
                                "Retrieval Mode": mode,
                                "Queries": m["eval_count"],
                                "HitRate@4": f"{m['hit_rate_at_k']*100:.1f}%",
                                "Recall@4": f"{m['context_recall']*100:.1f}%",
                                "Precision@4": f"{m['context_precision']*100:.1f}%",
                                "MRR": f"{m['mrr']:.3f}",
                                "Avg Latency": f"{m['avg_latency_sec']*1000:.1f} ms",
                            }
                            for mode, m in ablation_report.items()
                        ]
                        st.table(pd.DataFrame(ablation_rows))
                        
            # Row 5: Report Exporter
            st.markdown("---")
            st.markdown("#### 📥 Export Archaeological Technical Report")
            from archaeologist.query.report_exporter import ArchaeologicalReportExporter
            exporter = ArchaeologicalReportExporter()
            
            stats_data = st.session_state.stats or {"repo_path": "Codebase", "commits_mined": 0, "chunks_indexed": len(chunks), "files_parsed": 0}
            md_report = exporter.generate_markdown_report(stats_data, chunks, health, diagram_code)
            html_report = exporter.generate_html_report(stats_data, chunks, health, diagram_code)
            
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                st.download_button(
                    label="📄 Download Markdown Report (.md)",
                    data=md_report,
                    file_name="archaeology_report.md",
                    mime="text/markdown"
                )
            with d_col2:
                st.download_button(
                    label="🌐 Download HTML Report (.html)",
                    data=html_report,
                    file_name="archaeology_report.html",
                    mime="text/html"
                )
        else:
            st.warning("No codebase chunks are currently loaded in the store cache. Excavate a repository to view analytics.")
