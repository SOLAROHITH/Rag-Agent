"""
Streamlit chat UI for the RAG Agent Platform.

Features:
- Real-time streaming chat via SSE
- Document upload with ingestion status
- Sidebar with settings and metrics
- Citation display
- Dark theme
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
import streamlit as st

# ── Config ────────────────────────────────────────────────────────────────────

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="RAG Agent Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Base ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Main header ── */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }

    .main-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }

    .main-header p {
        margin: 0.25rem 0 0;
        opacity: 0.85;
        font-size: 0.9rem;
    }

    /* ── Chat messages ── */
    .user-message {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.5rem 0;
        max-width: 85%;
        float: right;
        clear: both;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
        font-weight: 500;
    }

    .assistant-message {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        color: #212529;
        padding: 0.9rem 1.2rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.5rem 0;
        max-width: 85%;
        float: left;
        clear: both;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    /* ── Citations ── */
    .citation-box {
        background: linear-gradient(135deg, #f0f7ff, #e8f4fd);
        border-left: 3px solid #667eea;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin-top: 0.5rem;
        font-size: 0.82rem;
        color: #4a5568;
    }

    .citation-tag {
        display: inline-block;
        background: #667eea;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        margin: 2px;
        font-weight: 500;
    }

    /* ── Status badges ── */
    .badge-ok {
        background: #d4edda;
        color: #155724;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .badge-error {
        background: #f8d7da;
        color: #721c24;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .badge-warning {
        background: #fff3cd;
        color: #856404;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* ── Metric cards ── */
    .metric-card {
        background: white;
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }

    .metric-label {
        font-size: 0.8rem;
        color: #6c757d;
        margin-top: 0.25rem;
    }

    /* ── Input area ── */
    .stTextInput > div > div > input {
        border-radius: 12px;
        border: 2px solid #e9ecef;
        padding: 0.7rem 1rem;
        font-size: 1rem;
        transition: border-color 0.2s;
    }

    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.15);
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: transform 0.1s, box-shadow 0.1s;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }

    /* ── Sidebar ── */
    .sidebar-section {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #e9ecef;
    }

    /* Clear floats */
    .clearfix::after {
        content: "";
        display: table;
        clear: both;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "collection_name" not in st.session_state:
    st.session_state.collection_name = "rag_documents"
if "use_streaming" not in st.session_state:
    st.session_state.use_streaming = True
if "api_status" not in st.session_state:
    st.session_state.api_status = None


# ── API helpers ───────────────────────────────────────────────────────────────

def check_api_health() -> dict:
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        return resp.json() if resp.status_code == 200 else {"status": "error"}
    except Exception:
        return {"status": "unreachable"}


def send_chat(query: str, collection: str) -> dict:
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json={"query": query, "collection_name": collection, "stream": False},
            timeout=300,  # Local LLMs can be slow
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.Timeout:
        return {"response": "⏱️ Request timed out. The local model is taking too long. Try a shorter question or switch to llama3.1.", "error": True}
    except Exception as e:
        return {"response": f"API error: {str(e)}", "error": True}


def send_chat_streaming(query: str, collection: str):
    """Generator that yields tokens from the streaming endpoint."""
    try:
        with requests.post(
            f"{API_BASE}/chat/stream",
            json={"query": query, "collection_name": collection, "stream": True},
            stream=True,
            timeout=300,  # Long timeout for local LLMs
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line and line.startswith(b"data: "):
                    try:
                        chunk = json.loads(line[6:])
                        yield chunk
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        yield {"type": "error", "content": str(e)}


def upload_file(file, collection: str) -> dict:
    try:
        resp = requests.post(
            f"{API_BASE}/ingest",
            files={"file": (file.name, file.getvalue(), file.type)},
            data={"collection_name": collection},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("**Collection**")
    st.session_state.collection_name = st.text_input(
        "Qdrant Collection",
        value=st.session_state.collection_name,
        label_visibility="collapsed",
    )
    st.session_state.use_streaming = st.toggle("⚡ Stream responses", value=st.session_state.use_streaming)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 📄 Upload Document")
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx", "txt", "md"],
        label_visibility="collapsed",
    )
    if uploaded_file and st.button("📤 Upload & Ingest"):
        with st.spinner("Uploading..."):
            result = upload_file(uploaded_file, st.session_state.collection_name)
        if result.get("status") in ("success", "processing"):
            st.success(f"✅ {result.get('message', 'Ingestion started!')}")
        else:
            st.error(f"❌ {result.get('message', 'Upload failed')}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 🔌 API Status")

    if st.button("🔄 Check Status"):
        st.session_state.api_status = check_api_health()

    if st.session_state.api_status:
        status = st.session_state.api_status.get("status", "unknown")
        badge_class = "badge-ok" if status == "ok" else "badge-error"
        st.markdown(f'<span class="{badge_class}">● {status.upper()}</span>', unsafe_allow_html=True)
        services = st.session_state.api_status.get("services", {})
        for svc, svc_status in services.items():
            icon = "✅" if svc_status == "ok" else "❌"
            st.markdown(f"{icon} **{svc}**: `{svc_status}`")

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# ── Main Content ──────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🤖 RAG Agent Platform</h1>
    <p>Multi-agent RAG chatbot · LangGraph + Qdrant + MCP + Langfuse</p>
</div>
""", unsafe_allow_html=True)

# Show feature badges
col1, col2, col3, col4, col5 = st.columns(5)
badges = [
    ("🔀", "LangGraph"),
    ("🗄️", "Qdrant"),
    ("🛠️", "MCP Tools"),
    ("📊", "Langfuse"),
    ("🛡️", "Guardrails"),
]
for col, (icon, label) in zip([col1, col2, col3, col4, col5], badges):
    col.markdown(
        f'<div style="text-align:center; padding:6px; background:#f0f4ff; border-radius:8px; font-size:0.85rem;">'
        f'{icon} <strong>{label}</strong></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Chat History ──────────────────────────────────────────────────────────────

chat_container = st.container()

with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg["content"])
                if msg.get("citations"):
                    st.markdown("**📚 Sources:**")
                    citation_html = " ".join(
                        f'<span class="citation-tag">{c}</span>'
                        for c in msg["citations"]
                    )
                    st.markdown(
                        f'<div class="citation-box">📎 {citation_html}</div>',
                        unsafe_allow_html=True,
                    )
                if msg.get("latency_ms"):
                    st.caption(f"⏱ {msg['latency_ms']:.0f}ms · {msg.get('query_type', 'factual')}")

# ── Chat Input ────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        if st.session_state.use_streaming:
            # Streaming response
            response_placeholder = st.empty()
            full_response = ""
            citations = []
            start_time = time.time()

            for chunk in send_chat_streaming(prompt, st.session_state.collection_name):
                chunk_type = chunk.get("type", "")
                if chunk_type == "token":
                    full_response += chunk.get("content", "")
                    response_placeholder.markdown(full_response + "▌")
                elif chunk_type == "citation":
                    citations = chunk.get("metadata", {}).get("citations", [])
                elif chunk_type == "error":
                    full_response = f"❌ Error: {chunk.get('content', 'Unknown error')}"
                    break

            response_placeholder.markdown(full_response)
            latency_ms = (time.time() - start_time) * 1000

        else:
            # Non-streaming
            with st.spinner("🤔 Thinking..."):
                start_time = time.time()
                result = send_chat(prompt, st.session_state.collection_name)
                latency_ms = (time.time() - start_time) * 1000

            full_response = result.get("response", "No response.")
            citations = [
                f"{c.get('source', 'unknown')}" + (f" p.{c.get('page')}" if c.get("page") else "")
                for c in result.get("citations", [])
            ]
            st.markdown(full_response)

        # Show citations
        if citations:
            st.markdown("**📚 Sources:**")
            citation_html = " ".join(
                f'<span class="citation-tag">{c}</span>' for c in citations[:5]
            )
            st.markdown(
                f'<div class="citation-box">📎 {citation_html}</div>',
                unsafe_allow_html=True,
            )

        st.caption(f"⏱ {latency_ms:.0f}ms")

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "citations": citations,
        "latency_ms": latency_ms,
    })
