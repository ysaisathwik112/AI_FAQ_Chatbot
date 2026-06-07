"""
AI FAQ Chatbot — Streamlit Application
Production-ready intelligent FAQ matching with NLP & analytics.
"""

import time
import logging
from pathlib import Path
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import (
    load_faq_dataframe,
    dataset_stats,
    export_chat_to_csv,
    export_chat_to_json,
    export_query_log,
    confidence_color,
    confidence_label,
)
from utils.similarity import (
    FAQMatcher,
    get_stats,
    reset_stats,
    METHOD_TFIDF,
    METHOD_COUNT,
    METHOD_SEMANTIC,
    AVAILABLE_METHODS,
)

# ─── Configuration ─────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_DATASET = Path(__file__).parent / "data" / "faq_dataset.csv"

EXAMPLE_QUESTIONS = [
    "What is artificial intelligence?",
    "How do I reset my password?",
    "What are your pricing plans?",
    "How do I contact support?",
    "Is my data secure?",
    "Do you have a mobile app?",
    "How do I cancel my subscription?",
    "What integrations do you support?",
]

# ─── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #0d0f14;
    --surface:   #141720;
    --surface2:  #1c2030;
    --accent:    #6c63ff;
    --accent2:   #ff6584;
    --accent3:   #43e97b;
    --text:      #e8eaf0;
    --muted:     #8892a4;
    --border:    #252a38;
    --radius:    14px;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Main container ── */
.main .block-container {
    padding: 1.5rem 2rem 3rem;
    max-width: 1200px;
}

/* ── Header banner ── */
.hero-header {
    background: linear-gradient(135deg, #1a1d2e 0%, #0d0f14 50%, #1a1228 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 250px; height: 250px;
    background: radial-gradient(circle, rgba(108,99,255,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-header::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 20px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(67,233,123,0.10) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #6c63ff, #a78bfa, #43e97b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem;
}
.hero-sub {
    color: var(--muted);
    font-size: 1rem;
    font-weight: 300;
}

/* ── Chat window ── */
.chat-window {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    min-height: 400px;
    max-height: 520px;
    overflow-y: auto;
    margin-bottom: 1rem;
    scroll-behavior: smooth;
}

/* ── Bubbles ── */
.bubble-wrap {
    display: flex;
    margin-bottom: 1.2rem;
    align-items: flex-start;
    gap: 0.6rem;
}
.bubble-wrap.user   { flex-direction: row-reverse; }
.avatar {
    width: 36px; height: 36px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
}
.avatar.bot  { background: linear-gradient(135deg, #6c63ff, #a78bfa); }
.avatar.user { background: linear-gradient(135deg, #43e97b, #38f9d7); }

.bubble {
    max-width: 72%;
    padding: 0.9rem 1.1rem;
    border-radius: var(--radius);
    font-size: 0.92rem;
    line-height: 1.55;
}
.bubble.bot {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-top-left-radius: 4px;
    color: var(--text);
}
.bubble.user {
    background: linear-gradient(135deg, #6c63ff22, #6c63ff44);
    border: 1px solid #6c63ff55;
    border-top-right-radius: 4px;
    color: var(--text);
}
.bubble .question-ref {
    font-size: 0.78rem;
    color: #a78bfa;
    margin-bottom: 0.4rem;
    font-style: italic;
}
.bubble .answer-text {
    color: var(--text);
}
.meta-row {
    display: flex;
    gap: 0.5rem;
    margin-top: 0.5rem;
    flex-wrap: wrap;
    align-items: center;
}
.badge {
    font-size: 0.7rem;
    padding: 0.15rem 0.55rem;
    border-radius: 20px;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.badge-cat   { background: #6c63ff22; color: #a78bfa; border: 1px solid #6c63ff44; }
.badge-conf  { border: 1px solid; }
.timestamp   { font-size: 0.7rem; color: var(--muted); margin-left: auto; }

/* ── Input row ── */
.stTextInput > div > div > input {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 1rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(108,99,255,0.25) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #a78bfa) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.4rem !important;
    transition: opacity 0.2s, transform 0.1s !important;
}
.stButton > button:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}

/* ── Example chips ── */
.chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem; }
.chip {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 0.3rem 0.85rem;
    font-size: 0.78rem;
    color: var(--muted);
    cursor: pointer;
    transition: all 0.2s;
    white-space: nowrap;
}
.chip:hover { border-color: var(--accent); color: #a78bfa; }

/* ── Metric cards ── */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.2rem 1.4rem;
    text-align: center;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6c63ff, #43e97b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label { font-size: 0.78rem; color: var(--muted); margin-top: 0.2rem; }

/* ── Section headers ── */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text);
    margin: 1.5rem 0 0.8rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }
.sidebar-logo {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #6c63ff, #43e97b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.sidebar-section {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.8rem;
    font-size: 0.85rem;
}
.sidebar-section h4 {
    font-family: 'Syne', sans-serif;
    font-size: 0.82rem;
    font-weight: 700;
    color: #a78bfa !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 0 0 0.5rem;
}
.sidebar-kv { display: flex; justify-content: space-between; margin-bottom: 0.25rem; }
.sidebar-kv span:last-child { color: #a78bfa !important; font-weight: 500; }

/* ── Plotly bg fix ── */
.js-plotly-plot { border-radius: 12px; overflow: hidden; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""",
    unsafe_allow_html=True,
)

# ─── Session State Init ────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "chat_history": [],
        "matcher": None,
        "df": None,
        "method": METHOD_TFIDF,
        "input_key": 0,
        "pending_chip": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ─── Data / Matcher Loading ────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _load_df(path_or_bytes, name: str) -> pd.DataFrame:
    return load_faq_dataframe(path_or_bytes)


@st.cache_resource(show_spinner=False)
def _build_matcher(df_hash: str, method: str):
    df = st.session_state["df"]
    return FAQMatcher(df, method=method)


def _ensure_matcher():
    if st.session_state["df"] is None:
        try:
            df = load_faq_dataframe(DEFAULT_DATASET)
            st.session_state["df"] = df
        except Exception as e:
            st.error(f"❌ Could not load default dataset: {e}")
            st.stop()

    df = st.session_state["df"]
    method = st.session_state["method"]

    if (
        st.session_state["matcher"] is None
        or st.session_state["matcher"].method != method
        or len(st.session_state["matcher"].df) != len(df)
    ):
        with st.spinner("🔧 Building matching engine…"):
            st.session_state["matcher"] = FAQMatcher(df, method=method)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="sidebar-logo">🤖 FAQ-Bot</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#8892a4;font-size:0.8rem;margin-bottom:1rem;">AI-Powered Support Assistant</div>', unsafe_allow_html=True)

        # ── NLP Method ──
        st.markdown("**NLP Method**")
        method = st.selectbox(
            "Matching algorithm",
            AVAILABLE_METHODS,
            index=AVAILABLE_METHODS.index(st.session_state["method"]),
            label_visibility="collapsed",
        )
        if method != st.session_state["method"]:
            st.session_state["method"] = method
            st.session_state["matcher"] = None
            st.rerun()

        st.markdown("---")

        # ── Custom Dataset Upload ──
        st.markdown("**Upload Custom Dataset**")
        uploaded = st.file_uploader(
            "CSV / Excel / JSON",
            type=["csv", "xlsx", "xls", "json"],
            label_visibility="collapsed",
        )
        if uploaded:
            try:
                df = load_faq_dataframe(uploaded)
                st.session_state["df"] = df
                st.session_state["matcher"] = None
                reset_stats()
                st.success(f"✅ Loaded {len(df)} FAQs")
            except Exception as e:
                st.error(f"❌ {e}")

        st.markdown("---")

        # ── Dataset Stats ──
        if st.session_state["df"] is not None:
            df = st.session_state["df"]
            stats = dataset_stats(df)
            st.markdown(
                f"""
<div class="sidebar-section">
<h4>Dataset Stats</h4>
<div class="sidebar-kv"><span>Total FAQs</span><span>{stats['total_faqs']}</span></div>
<div class="sidebar-kv"><span>Categories</span><span>{stats['unique_categories']}</span></div>
<div class="sidebar-kv"><span>Avg Q length</span><span>{stats['avg_question_length']} words</span></div>
<div class="sidebar-kv"><span>Avg A length</span><span>{stats['avg_answer_length']} words</span></div>
</div>
""",
                unsafe_allow_html=True,
            )

        # ── Session Stats ──
        eng_stats = get_stats()
        st.markdown(
            f"""
<div class="sidebar-section">
<h4>Session Stats</h4>
<div class="sidebar-kv"><span>Queries</span><span>{eng_stats.total_queries}</span></div>
<div class="sidebar-kv"><span>Avg Score</span><span>{"N/A" if not eng_stats.scores_log else f"{sum(eng_stats.scores_log)/len(eng_stats.scores_log)*100:.1f}%"}</span></div>
<div class="sidebar-kv"><span>Method</span><span>{"TF-IDF" if method==METHOD_TFIDF else "N-gram" if method==METHOD_COUNT else "Semantic"}</span></div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # ── Clear Chat ──
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["chat_history"] = []
            reset_stats()
            st.rerun()

        # ── Export ──
        if st.session_state["chat_history"]:
            csv_bytes = export_chat_to_csv(st.session_state["chat_history"])
            st.download_button(
                "📥 Export Chat (CSV)",
                data=csv_bytes,
                file_name=f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # ── About ──
        st.markdown("---")
        st.markdown(
            """
<div class="sidebar-section">
<h4>About</h4>
<span style="font-size:0.82rem;color:#8892a4;">
Industry-grade AI FAQ Chatbot built with NLP, TF-IDF, semantic search, and Streamlit.
<br><br>
Python 3.13 · Scikit-learn · NLTK · Plotly
</span>
</div>
""",
            unsafe_allow_html=True,
        )


# ─── Chat Tab ─────────────────────────────────────────────────────────────────

def render_chat():
    # Header
    st.markdown(
        """
<div class="hero-header">
  <div class="hero-title">AI FAQ Chatbot</div>
  <div class="hero-sub">Ask me anything · Powered by NLP & semantic similarity matching</div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Example chips (rendered as clickable buttons in a row)
    st.markdown('<div class="section-title">💡 Try an example</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        with cols[i % 4]:
            if st.button(q, key=f"chip_{i}", use_container_width=True):
                st.session_state["pending_chip"] = q

    # Chat window
    st.markdown('<div class="section-title">💬 Conversation</div>', unsafe_allow_html=True)

    chat_html = '<div class="chat-window" id="chat-window">'
    if not st.session_state["chat_history"]:
        chat_html += (
            '<div style="text-align:center;padding:3rem 1rem;color:#8892a4;">'
            '<div style="font-size:2.5rem;margin-bottom:0.5rem;">🤖</div>'
            '<div style="font-family:Syne,sans-serif;font-size:1rem;">Ask me anything!</div>'
            '<div style="font-size:0.82rem;margin-top:0.3rem;">I\'ll search the FAQ knowledge base for the best answer.</div>'
            "</div>"
        )
    else:
        for msg in st.session_state["chat_history"]:
            if msg["role"] == "user":
                chat_html += f"""
<div class="bubble-wrap user">
  <div class="avatar user">🧑</div>
  <div class="bubble user">{msg["content"]}</div>
</div>"""
            else:
                conf = msg.get("confidence", 0)
                c_color = confidence_color(conf)
                c_label = confidence_label(conf)
                q_ref = msg.get("matched_question", "")
                category = msg.get("category", "")
                ts = msg.get("timestamp", "")
                no_match = msg.get("no_match", False)

                inner = ""
                if no_match:
                    inner = f'<div class="answer-text">🤔 {msg["content"]}</div>'
                else:
                    inner = f"""
<div class="question-ref">📎 Matched: {q_ref}</div>
<div class="answer-text">{msg["content"]}</div>
<div class="meta-row">
  <span class="badge badge-cat">{category}</span>
  <span class="badge badge-conf" style="color:{c_color};border-color:{c_color}44;background:{c_color}11;">{c_label} · {conf:.1f}%</span>
  <span class="timestamp">{ts}</span>
</div>"""

                chat_html += f"""
<div class="bubble-wrap bot">
  <div class="avatar bot">🤖</div>
  <div class="bubble bot">{inner}</div>
</div>"""

    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)

    # Input row
    col_in, col_btn = st.columns([5, 1])
    with col_in:
        user_input = st.text_input(
            "Ask a question",
            value=st.session_state.get("pending_chip", ""),
            placeholder="Type your question here…",
            label_visibility="collapsed",
            key=f"user_input_{st.session_state['input_key']}",
        )
    with col_btn:
        send = st.button("Send ➤", use_container_width=True)

    # Clear chip after use
    if st.session_state.get("pending_chip"):
        st.session_state["pending_chip"] = None

    if send and user_input.strip():
        _process_query(user_input.strip())


def _process_query(query: str):
    """Run matching and append to chat history."""
    _ensure_matcher()
    matcher = st.session_state["matcher"]

    # Add user bubble
    st.session_state["chat_history"].append({"role": "user", "content": query})

    with st.spinner("🔍 Searching knowledge base…"):
        time.sleep(0.3)  # brief visual delay
        try:
            result = matcher.match(query)
        except Exception as e:
            st.session_state["chat_history"].append(
                {"role": "assistant", "content": f"An error occurred: {e}", "no_match": True, "confidence": 0}
            )
            st.session_state["input_key"] += 1
            st.rerun()

    ts = datetime.now().strftime("%H:%M")

    if matcher.is_confident(result):
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": result.answer,
                "matched_question": result.question,
                "category": result.category,
                "confidence": result.confidence_pct,
                "method": result.method,
                "timestamp": ts,
                "no_match": False,
            }
        )
    else:
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": "I couldn't find an appropriate answer for that. Please try rephrasing your question, or browse the example topics in the sidebar.",
                "no_match": True,
                "confidence": result.confidence_pct,
                "timestamp": ts,
            }
        )

    st.session_state["input_key"] += 1
    st.rerun()


# ─── Analytics Tab ────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#8892a4"),
    margin=dict(l=20, r=20, t=40, b=20),
)


def render_analytics():
    st.markdown(
        '<div class="hero-header"><div class="hero-title">Analytics Dashboard</div>'
        '<div class="hero-sub">Real-time insights from your chatbot session</div></div>',
        unsafe_allow_html=True,
    )

    eng_stats = get_stats()
    df = st.session_state.get("df")
    query_log = eng_stats.query_log
    scores = eng_stats.scores_log

    # ── Top metric cards ──
    total_faqs = len(df) if df is not None else 0
    total_queries = eng_stats.total_queries
    avg_score = (sum(scores) / len(scores) * 100) if scores else 0
    high_conf = sum(1 for s in scores if s >= 0.5) if scores else 0
    high_conf_pct = (high_conf / len(scores) * 100) if scores else 0

    m1, m2, m3, m4 = st.columns(4)
    for col, val, lbl in [
        (m1, total_faqs, "Total FAQs"),
        (m2, total_queries, "Total Queries"),
        (m3, f"{avg_score:.1f}%", "Avg Confidence"),
        (m4, f"{high_conf_pct:.0f}%", "High-Confidence Rate"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{val}</div>'
                f'<div class="metric-label">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    if not query_log:
        st.info("💬 Start chatting to generate analytics data.")
        return

    log_df = pd.DataFrame(query_log)

    col_l, col_r = st.columns(2)

    # ── Category distribution ──
    with col_l:
        st.markdown('<div class="section-title">📂 Queries by Category</div>', unsafe_allow_html=True)
        cat_counts = log_df["category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(
            cat_counts,
            x="Count",
            y="Category",
            orientation="h",
            color="Count",
            color_continuous_scale=["#6c63ff", "#a78bfa", "#43e97b"],
        )
        fig_cat.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=300)
        fig_cat.update_traces(marker_line_width=0)
        st.plotly_chart(fig_cat, use_container_width=True)

    # ── Confidence pie ──
    with col_r:
        st.markdown('<div class="section-title">🎯 Confidence Breakdown</div>', unsafe_allow_html=True)
        bins = {"High (≥75%)": 0, "Medium (50–74%)": 0, "Low (<50%)": 0}
        for s in scores:
            p = s * 100
            if p >= 75:
                bins["High (≥75%)"] += 1
            elif p >= 50:
                bins["Medium (50–74%)"] += 1
            else:
                bins["Low (<50%)"] += 1
        fig_pie = go.Figure(
            go.Pie(
                labels=list(bins.keys()),
                values=list(bins.values()),
                hole=0.55,
                marker_colors=["#43e97b", "#f59e0b", "#ef4444"],
            )
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=300, showlegend=True)
        fig_pie.update_traces(textfont_size=12)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Score distribution ──
    st.markdown('<div class="section-title">📊 Similarity Score Distribution</div>', unsafe_allow_html=True)
    fig_hist = go.Figure(
        go.Histogram(
            x=[s * 100 for s in scores],
            nbinsx=20,
            marker_color="#6c63ff",
            opacity=0.8,
        )
    )
    fig_hist.update_layout(
        **PLOTLY_LAYOUT,
        height=260,
        xaxis_title="Confidence %",
        yaxis_title="Count",
        bargap=0.05,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # ── Most asked questions ──
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title">🔥 Top Matched FAQs</div>', unsafe_allow_html=True)
        top_faqs = (
            log_df["matched_question"]
            .value_counts()
            .head(8)
            .reset_index()
        )
        top_faqs.columns = ["FAQ", "Count"]
        fig_top = px.bar(
            top_faqs,
            x="Count",
            y="FAQ",
            orientation="h",
            color="Count",
            color_continuous_scale=["#a78bfa", "#6c63ff"],
        )
        fig_top.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=350)
        st.plotly_chart(fig_top, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title">📋 Recent Query Log</div>', unsafe_allow_html=True)
        display_df = log_df[["query", "score", "category"]].tail(10).copy()
        display_df.columns = ["Query", "Confidence %", "Category"]
        display_df = display_df.iloc[::-1]
        st.dataframe(display_df, use_container_width=True, height=350)

    # ── Export query log ──
    if query_log:
        csv = export_query_log(query_log)
        st.download_button(
            "📥 Export Query Log (CSV)",
            data=csv,
            file_name=f"query_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )


# ─── FAQ Browser Tab ──────────────────────────────────────────────────────────

def render_faq_browser():
    st.markdown(
        '<div class="hero-header"><div class="hero-title">FAQ Knowledge Base</div>'
        '<div class="hero-sub">Browse and search the full FAQ dataset</div></div>',
        unsafe_allow_html=True,
    )

    df = st.session_state.get("df")
    if df is None:
        st.info("No dataset loaded.")
        return

    col_s, col_c = st.columns([3, 1])
    with col_s:
        search = st.text_input("🔎 Search FAQs", placeholder="Filter by keyword…")
    with col_c:
        cats = ["All"] + sorted(df["category"].unique().tolist())
        cat_filter = st.selectbox("Category", cats)

    filtered = df.copy()
    if search:
        mask = (
            filtered["question"].str.contains(search, case=False, na=False)
            | filtered["answer"].str.contains(search, case=False, na=False)
        )
        filtered = filtered[mask]
    if cat_filter != "All":
        filtered = filtered[filtered["category"] == cat_filter]

    st.markdown(f"**{len(filtered)}** FAQs found")
    st.dataframe(
        filtered[["question", "answer", "category"]].rename(
            columns={"question": "Question", "answer": "Answer", "category": "Category"}
        ),
        use_container_width=True,
        height=520,
    )


# ─── App Entry Point ──────────────────────────────────────────────────────────

def main():
    render_sidebar()
    _ensure_matcher()

    tabs = st.tabs(["💬  Chat", "📊  Analytics", "📚  FAQ Browser"])
    with tabs[0]:
        render_chat()
    with tabs[1]:
        render_analytics()
    with tabs[2]:
        render_faq_browser()


if __name__ == "__main__":
    main()
