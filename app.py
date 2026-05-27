"""
app.py — Streamlit frontend for Agentic RAG demo.
Run with: streamlit run app.py
"""

import os
import tempfile
import time

import streamlit as st
from dotenv import load_dotenv

from agent import AgenticRAG
from ingestion import get_vector_store, ingest_documents, ingest_text

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Agentic RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

  :root {
    --bg: #0d0f14;
    --surface: #151820;
    --surface2: #1c2030;
    --accent: #6ee7b7;
    --accent2: #818cf8;
    --warn: #fbbf24;
    --text: #e2e8f0;
    --muted: #64748b;
    --border: #2d3748;
  }

  .stApp { background: var(--bg); color: var(--text); font-family: 'DM Sans', sans-serif; }

  h1, h2, h3 { font-family: 'Space Mono', monospace; }

  .hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
  }

  .hero-sub {
    color: var(--muted);
    font-size: 0.9rem;
    margin-bottom: 1.5rem;
    font-family: 'Space Mono', monospace;
  }

  .step-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    font-family: 'Space Mono', monospace;
    color: var(--text);
  }

  .answer-box {
    background: var(--surface2);
    border: 1px solid var(--accent);
    border-radius: 12px;
    padding: 1.5rem;
    font-size: 1rem;
    line-height: 1.7;
    color: var(--text);
    margin-top: 1rem;
  }

  .citation-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.82rem;
    color: var(--muted);
  }

  .citation-src {
    color: var(--accent2);
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    font-size: 0.8rem;
  }

  .badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-family: 'Space Mono', monospace;
    font-weight: 700;
    margin-right: 6px;
  }

  .badge-green { background: rgba(110,231,183,0.15); color: var(--accent); border: 1px solid var(--accent); }
  .badge-purple { background: rgba(129,140,248,0.15); color: var(--accent2); border: 1px solid var(--accent2); }
  .badge-yellow { background: rgba(251,191,36,0.15); color: var(--warn); border: 1px solid var(--warn); }

  .stTextInput input, .stTextArea textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    border-radius: 8px !important;
  }

  .stButton button {
    background: linear-gradient(135deg, #6ee7b7, #818cf8) !important;
    color: #0d0f14 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s !important;
  }

  .stButton button:hover { opacity: 0.85 !important; }

  .stSidebar { background: var(--surface) !important; }
  .stSidebar .stMarkdown { color: var(--muted); }

  div[data-testid="stFileUploader"] {
    background: var(--surface2);
    border: 1px dashed var(--border);
    border-radius: 8px;
    padding: 1rem;
  }

  .stSpinner { color: var(--accent) !important; }

  hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "agent" not in st.session_state:
    st.session_state.agent = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ingested_sources" not in st.session_state:
    st.session_state.ingested_sources = []


# ── Sidebar — Document ingestion ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🧠 Agentic RAG")
    st.markdown("---")

    st.markdown("**📂 Upload Documents**")
    uploaded_files = st.file_uploader(
        "PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    st.markdown("**✍️ Or paste text directly**")
    demo_text = st.text_area(
        "Paste text",
        placeholder="Paste any text to use as knowledge base...",
        height=120,
        label_visibility="collapsed",
    )
    demo_source_name = st.text_input(
        "Source name",
        value="pasted_text",
        label_visibility="visible",
    )

    if st.button("⚡ Ingest Documents", use_container_width=True):
        if not os.getenv("GEMINI_API_KEY"):
            st.error("❌ GEMINI_API_KEY not set in .env")
        elif not uploaded_files and not demo_text.strip():
            st.warning("⚠️ Upload files or paste text first.")
        else:
            with st.spinner("Chunking and embedding..."):
                try:
                    vs = get_vector_store()

                    if uploaded_files:
                        with tempfile.TemporaryDirectory() as tmpdir:
                            tmp_paths = []
                            for f in uploaded_files:
                                tmp_path = os.path.join(tmpdir, f.name)
                                with open(tmp_path, "wb") as out:
                                    out.write(f.read())
                                tmp_paths.append(tmp_path)
                            vs = ingest_documents(tmp_paths)
                            st.session_state.ingested_sources.extend([f.name for f in uploaded_files])

                    if demo_text.strip():
                        vs = ingest_text(demo_text.strip(), source_name=demo_source_name)
                        st.session_state.ingested_sources.append(demo_source_name)

                    st.session_state.vector_store = vs
                    st.session_state.agent = AgenticRAG(vector_store=vs)
                    st.success(f"✅ Indexed successfully!")
                except Exception as e:
                    st.error(f"❌ Ingestion failed: {e}")

    if st.session_state.ingested_sources:
        st.markdown("---")
        st.markdown("**📚 Ingested Sources**")
        for src in set(st.session_state.ingested_sources):
            st.markdown(f'<span class="badge badge-green">✓ {src}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**⚙️ Config**")
    st.caption(f"Model: `{os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')}`")
    st.caption(f"Chunk size: `{os.getenv('CHUNK_SIZE', 500)}` | Overlap: `{os.getenv('CHUNK_OVERLAP', 100)}`")
    st.caption(f"Top-K: `{os.getenv('TOP_K', 5)}` | Threshold: `{os.getenv('RELEVANCE_THRESHOLD', 0.4)}`")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────

st.markdown('<div class="hero-title">⟨ Agentic RAG ⟩</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Query Rewriting · Relevance Grading · Re-retrieval · Citation Tracking</div>', unsafe_allow_html=True)


# Chat history
for entry in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(entry["query"])
    with st.chat_message("assistant"):
        st.markdown(f'<div class="answer-box">{entry["answer"]}</div>', unsafe_allow_html=True)

        if entry.get("steps"):
            with st.expander(f"🔬 Agent Reasoning Trace ({len(entry['steps'])} steps)"):
                for step in entry["steps"]:
                    st.markdown(f'<div class="step-card">{step}</div>', unsafe_allow_html=True)

        if entry.get("citations"):
            with st.expander(f"📎 Citations ({len(entry['citations'])})"):
                for c in entry["citations"]:
                    st.markdown(
                        f'<div class="citation-card">'
                        f'<span class="citation-src">📄 {c["source"]} · Chunk #{c["chunk_index"]}</span><br>'
                        f'{c["snippet"]}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        if entry.get("retrieval_strategy"):
            strategy_colors = {"VECTOR": "badge-green", "KEYWORD": "badge-purple", "HYBRID": "badge-yellow"}
            cls = strategy_colors.get(entry["retrieval_strategy"], "badge-green")
            st.markdown(f'<span class="badge {cls}">🧭 {entry["retrieval_strategy"]}</span>', unsafe_allow_html=True)
        if entry.get("rewritten_query"):
            st.caption(f"🔍 Rewritten query: *{entry['rewritten_query']}*")
        if entry.get("used_fallback"):
            st.markdown('<span class="badge badge-yellow">⚠ Fallback used</span>', unsafe_allow_html=True)


# Query input
query = st.chat_input("Ask a question about your documents...")

if query:
    if st.session_state.agent is None:
        st.warning("⚠️ Please ingest documents first using the sidebar.")
    else:
        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("Agent is thinking..."):
                start = time.time()
                response = st.session_state.agent.run(query)
                elapsed = time.time() - start

            st.markdown(f'<div class="answer-box">{response.answer}</div>', unsafe_allow_html=True)

            with st.expander(f"🔬 Agent Reasoning Trace ({len(response.steps)} steps) — {elapsed:.1f}s"):
                for step in response.steps:
                    st.markdown(f'<div class="step-card">{step}</div>', unsafe_allow_html=True)

            if response.citations:
                with st.expander(f"📎 Citations ({len(response.citations)})"):
                    for c in response.citations:
                        st.markdown(
                            f'<div class="citation-card">'
                            f'<span class="citation-src">📄 {c.source} · Chunk #{c.chunk_index}</span><br>'
                            f'{c.snippet}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            if response.retrieval_strategy:
                strategy_colors = {"VECTOR": "badge-green", "KEYWORD": "badge-purple", "HYBRID": "badge-yellow"}
                cls = strategy_colors.get(response.retrieval_strategy, "badge-green")
                st.markdown(f'<span class="badge {cls}">🧭 {response.retrieval_strategy}</span>', unsafe_allow_html=True)
            if response.rewritten_query:
                st.caption(f"🔍 Rewritten query: *{response.rewritten_query}*")
            if response.used_fallback:
                st.markdown('<span class="badge badge-yellow">⚠ Fallback used</span>', unsafe_allow_html=True)

        # Save to history
        st.session_state.chat_history.append({
            "query": query,
            "answer": response.answer,
            "steps": response.steps,
            "citations": [
                {"source": c.source, "chunk_index": c.chunk_index, "snippet": c.snippet}
                for c in response.citations
            ],
            "rewritten_query": response.rewritten_query,
            "retrieval_strategy": response.retrieval_strategy,
            "used_fallback": response.used_fallback,
        })