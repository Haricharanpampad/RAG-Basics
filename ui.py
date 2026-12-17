import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

if "asked_questions" not in st.session_state:
    st.session_state.asked_questions = []
if "last_eval" not in st.session_state:
    st.session_state.last_eval = None

st.set_page_config(
    page_title="RAG Retrieval & Evaluation Studio",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Cool Dark Slate + Ice/Light-Blue Telemetry Template ---
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 12% 8%, #10243e 0%, #091322 48%, #060d18 100%);
        color: #e2f1ff;
    }
    .block-container {
        max-width: 1220px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    h1, h2, h3 {
        color: #bae6fd !important;
        letter-spacing: -0.01em;
    }
    p, label, .stMarkdown {
        color: #dbeafe;
    }
    .hero-banner {
        background: linear-gradient(125deg, rgba(14, 165, 233, 0.16) 0%, rgba(30, 58, 138, 0.22) 55%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px solid rgba(125, 211, 252, 0.28);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 12px 32px rgba(2, 8, 23, 0.55);
    }
    .hero-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(125, 211, 252, 0.35);
        color: #7dd3fc;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .section-shell {
        background: rgba(11, 23, 42, 0.78);
        border: 1px solid rgba(125, 211, 252, 0.18);
        border-radius: 16px;
        padding: 22px 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(2, 8, 23, 0.4);
    }
    .section-tag {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #38bdf8;
        margin-bottom: 4px;
    }
    .kpi-card {
        background: linear-gradient(160deg, rgba(15, 34, 60, 0.92) 0%, rgba(9, 20, 38, 0.96) 100%);
        border: 1px solid rgba(125, 211, 252, 0.24);
        border-top: 3px solid #38bdf8;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #7dd3fc;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f0f9ff;
        margin-top: 4px;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #93c5fd;
        margin-top: 4px;
    }
    .answer-panel {
        background: rgba(7, 19, 36, 0.9);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-left: 4px solid #7dd3fc;
        border-radius: 12px;
        padding: 16px 18px;
        color: #f0f9ff;
        line-height: 1.6;
        margin-top: 8px;
    }
    .rank-card {
        background: rgba(9, 21, 39, 0.85);
        border: 1px solid rgba(125, 211, 252, 0.16);
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 12px;
    }
    .stButton > button {
        background: linear-gradient(90deg, #0284c7 0%, #38bdf8 100%);
        color: #04101f !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #0369a1 0%, #7dd3fc 100%);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_pie_chart(title: str, labels: list[str], values: list[float], colors: list[str]):
    """Render an interactive pie/donut chart using Plotly with dark ice-blue styling."""
    safe_values = [max(0.0, float(v)) for v in values]
    if sum(safe_values) == 0:
        safe_values = [1.0 for _ in labels]

    try:
        import plotly.graph_objects as go

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=safe_values,
                    hole=0.42,
                    textinfo="label+percent+value",
                    textfont=dict(color="#f0f9ff", size=12),
                    marker=dict(
                        colors=colors,
                        line=dict(color="#091322", width=2),
                    ),
                    hovertemplate="<b>%{label}</b><br>Score: %{value}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            title=dict(text=title, font=dict(size=15, color="#bae6fd")),
            paper_bgcolor="rgba(9, 20, 38, 0.0)",
            plot_bgcolor="rgba(9, 20, 38, 0.0)",
            font=dict(color="#dbeafe"),
            margin=dict(t=46, b=24, l=16, r=16),
            height=305,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.2,
                xanchor="center",
                x=0.5,
                font=dict(color="#bae6fd"),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        import pandas as pd

        df = pd.DataFrame({"Method": labels, "Score": safe_values}).set_index("Method")
        st.caption(f"{title} (install `plotly` for interactive pie charts)")
        st.bar_chart(df, height=240)


def _render_method_comparison_bar(summary_rows: list[dict]):
    """Render a grouped comparison chart across Dense, BM25, and Hybrid."""
    if not summary_rows:
        return
    try:
        import pandas as pd
        import plotly.graph_objects as go

        df = pd.DataFrame(summary_rows)
        methods = df["Method"].tolist()
        metric_cols = [c for c in df.columns if c != "Method"]
        bar_palette = ["#38bdf8", "#7dd3fc", "#0284c7", "#bae6fd"]

        fig = go.Figure()
        for idx, col in enumerate(metric_cols):
            vals = [float(x) if x is not None else 0.0 for x in df[col].tolist()]
            fig.add_trace(
                go.Bar(
                    name=col,
                    x=methods,
                    y=vals,
                    marker_color=bar_palette[idx % len(bar_palette)],
                )
            )

        fig.update_layout(
            title=dict(text="All RAG Metrics Side-by-Side (0.0 – 1.0 Scale)", font=dict(color="#bae6fd")),
            barmode="group",
            paper_bgcolor="rgba(9, 20, 38, 0.0)",
            plot_bgcolor="rgba(11, 23, 42, 0.65)",
            font=dict(color="#dbeafe"),
            xaxis=dict(color="#bae6fd", gridcolor="rgba(125, 211, 252, 0.12)"),
            yaxis=dict(range=[0, 1.05], color="#bae6fd", gridcolor="rgba(125, 211, 252, 0.12)"),
            margin=dict(t=48, b=28, l=18, r=18),
            height=330,
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        pass


# --- Hero Header ---
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-pill">LOCAL RAG LAB · FASTAPI · CHROMADB · OLLAMA</div>
        <h1 style="margin: 0 0 6px 0;">RAG Document Assistant & Evaluation Studio</h1>
        <p style="margin: 0; color: #bae6fd;">
            Scroll down to upload PDFs, ask questions, compare Dense vs. BM25 vs. Hybrid (RRF) retrieval,
            and inspect interactive evaluation charts on your questions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# SECTION 1 & 2: UPLOAD PDFS + ASK A QUESTION (ONE SCROLL FLOW)
# ==============================================================================
st.markdown('<div class="section-shell">', unsafe_allow_html=True)
st.markdown('<div class="section-tag">Step 01 & 02 · Ingest & Query</div>', unsafe_allow_html=True)
st.subheader("Upload PDFs & Ask Questions")

left_col, right_col = st.columns([1.0, 1.35], gap="large")

with left_col:
    st.markdown("**Select & Upload PDF Documents**")
    uploaded_files = st.file_uploader(
        "Choose PDF file(s) from your device",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Upload & Process Selected PDFs", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one PDF file first.")
        else:
            with st.spinner("Uploading, chunking, and embedding PDFs locally..."):
                try:
                    multipart_files = [
                        ("files", (f.name, f.getvalue(), "application/pdf"))
                        for f in uploaded_files
                    ]
                    response = requests.post(f"{API_URL}/upload", files=multipart_files, timeout=600)
                    if response.ok:
                        data = response.json()
                        st.success(
                            f"Indexed {data['pdf_count']} PDF(s) into {data['total_chunks']} chunks."
                        )
                        for fname, count in data.get("chunk_counts", {}).items():
                            st.markdown(
                                f"""
                                <div class="kpi-card">
                                    <div class="kpi-label">Indexed PDF</div>
                                    <div class="kpi-value">{fname}</div>
                                    <div class="kpi-sub">{count} chunks stored in ChromaDB</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                    else:
                        st.error(response.text)
                except requests.RequestException as exc:
                    st.error(f"Could not reach FastAPI at {API_URL}: {exc}")

with right_col:
    st.markdown("**Ask a Question About Your PDFs**")
    question = st.text_input(
        "Your question",
        placeholder="e.g., Where is this delivery going and what is the vehicle number?",
    )
    method_label = st.selectbox(
        "Retrieval strategy",
        ["Hybrid (Dense + BM25)", "Dense only", "BM25 only"],
    )
    method = {
        "Hybrid (Dense + BM25)": "hybrid",
        "Dense only": "dense",
        "BM25 only": "bm25",
    }[method_label]

    if st.button("Generate Answer", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            clean_q = question.strip()
            if clean_q not in st.session_state.asked_questions:
                st.session_state.asked_questions.append(clean_q)

            with st.spinner("Retrieving context and generating response..."):
                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={"question": clean_q, "method": method},
                        timeout=300,
                    )
                    if response.ok:
                        data = response.json()
                        st.markdown("**Answer**")
                        st.markdown(
                            f"<div class='answer-panel'>{data.get('answer', 'No answer returned.')}</div>",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"Retrieval method: `{data.get('retrieval_method', method)}`")

                        with st.expander("Retrieved Source Chunks", expanded=False):
                            sources = data.get("sources", [])
                            if not sources:
                                st.write("No source chunks returned.")
                            for i, chunk in enumerate(sources, 1):
                                st.markdown(f"**Chunk {i}**")
                                st.info(chunk)
                    else:
                        st.error(response.text)
                except requests.RequestException as exc:
                    st.error(f"Could not reach FastAPI at {API_URL}: {exc}")

st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# SECTION 3: RETRIEVER COMPARISON (SIDE-BY-SIDE SCROLL BLOCK)
# ==============================================================================
st.markdown('<div class="section-shell">', unsafe_allow_html=True)
st.markdown('<div class="section-tag">Step 03 · Retrieval Diagnostics</div>', unsafe_allow_html=True)
st.subheader("Compare Dense vs. BM25 vs. Hybrid (RRF)")
st.caption("See how embeddings, keyword matching, and Reciprocal Rank Fusion rank top chunks for your question.")

cmp_question = st.text_input(
    "Question to compare across retrievers",
    value=st.session_state.asked_questions[-1] if st.session_state.asked_questions else "",
    placeholder="Enter a question or use the latest one you asked above...",
    key="cmp_question_input",
)

if st.button("Compare Retrieval Methods", type="primary"):
    if not cmp_question.strip():
        st.warning("Enter a question first.")
    else:
        clean_q = cmp_question.strip()
        if clean_q not in st.session_state.asked_questions:
            st.session_state.asked_questions.append(clean_q)

        with st.spinner("Running Dense, BM25, and Hybrid retrieval..."):
            try:
                response = requests.post(
                    f"{API_URL}/compare", json={"question": clean_q}, timeout=300
                )
                if response.ok:
                    results = response.json()
                    c1, c2, c3 = st.columns(3, gap="medium")
                    for col, key, heading in zip(
                        [c1, c2, c3],
                        ["dense", "bm25", "hybrid"],
                        ["Dense (Embeddings)", "BM25 (Keywords)", "Hybrid (RRF)"],
                    ):
                        with col:
                            st.markdown(f"#### {heading}")
                            chunks = results.get(key, [])
                            if not chunks:
                                st.info("No chunks retrieved.")
                            for rank_idx, item in enumerate(chunks, 1):
                                st.markdown(
                                    f"""
                                    <div class="rank-card">
                                        <div class="kpi-label">Rank #{rank_idx} · {item['source']}</div>
                                        <div style="margin-top: 6px; color: #e2f1ff; font-size: 0.9rem;">{item['text']}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Could not reach FastAPI at {API_URL}: {exc}")

st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# SECTION 4: INTERACTIVE EVALUATION WITH PIE CHARTS (SCROLL DOWN)
# ==============================================================================
st.markdown('<div class="section-shell">', unsafe_allow_html=True)
st.markdown('<div class="section-tag">Step 04 · RAG Evaluation & Pie Charts</div>', unsafe_allow_html=True)
st.subheader("Evaluate RAG on Your Asked Questions")
st.caption(
    "Automatically uses the question(s) you asked above—no hardcoded test bank. "
    "Pick an optional helper template if you want extra sample prompts, then run evaluation."
)

if question.strip() and question.strip() not in st.session_state.asked_questions:
    st.session_state.asked_questions.append(question.strip())

template_choice = st.selectbox(
    "Optional prompt template helper",
    [
        "Use only my asked questions",
        "Add: Delivery & invoice details (destination, recipient, product, vehicle, bill)",
        "Add: Out-of-scope check (question not in PDFs)",
        "Add: Exact IDs, codes, dates, and amounts",
    ],
)
template_map = {
    "Add: Delivery & invoice details (destination, recipient, product, vehicle, bill)": (
        "Where is the delivery going, whose name is on it, what is the product type, vehicle number, and bill number?"
    ),
    "Add: Out-of-scope check (question not in PDFs)": (
        "What is the recipe for a chocolate cake?"
    ),
    "Add: Exact IDs, codes, dates, and amounts": (
        "What are the exact reference numbers, codes, dates, and amounts mentioned?"
    ),
}

seed_lines = list(st.session_state.asked_questions)
if template_choice in template_map and template_map[template_choice] not in seed_lines:
    seed_lines.append(template_map[template_choice])

eval_questions_raw = st.text_area(
    "Questions to evaluate (one question per line)",
    value="\n".join(seed_lines),
    height=120,
    placeholder="Ask a question above or type one or more questions here...",
)

opt_col1, opt_col2, opt_col3 = st.columns([1.4, 1, 1])
with opt_col1:
    use_llm_judge = st.checkbox("Run LLM-as-a-Judge (Faithfulness & Relevance)", value=True)
with opt_col2:
    top_k_eval = st.slider("Top-K Chunks", min_value=1, max_value=5, value=3)
with opt_col3:
    chart_mode = st.selectbox("Chart Layout", ["Pie Charts (4 Metrics)", "Grouped Bar Overview"])

if st.button("Run RAG Evaluation", type="primary", use_container_width=True):
    questions_to_eval = [q.strip() for q in eval_questions_raw.splitlines() if q.strip()]
    if not questions_to_eval:
        st.warning("Enter at least one question to evaluate.")
    else:
        with st.spinner("Evaluating Dense, BM25, and Hybrid across your question(s)..."):
            try:
                response = requests.post(
                    f"{API_URL}/evaluate",
                    json={
                        "questions": questions_to_eval,
                        "top_k": top_k_eval,
                        "use_llm_judge": use_llm_judge,
                    },
                    timeout=600,
                )
                if response.ok:
                    st.session_state.last_eval = response.json()
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Could not reach FastAPI at {API_URL}: {exc}")

if st.session_state.last_eval:
    eval_data = st.session_state.last_eval
    summary_rows = eval_data.get("summary", [])
    by_method = eval_data.get("by_method", {})

    st.markdown("#### Method Scorecards")
    kpi_cols = st.columns(len(summary_rows) if summary_rows else 3, gap="medium")
    for col, row in zip(kpi_cols, summary_rows):
        hr_key = f"Hit Rate@{top_k_eval}"
        mrr_key = f"MRR@{top_k_eval}"
        faith = row.get("Avg Faithfulness")
        rel = row.get("Avg Answer Relevance")
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{row.get("Method", "METHOD")}</div>
                    <div class="kpi-value">Hit {row.get(hr_key, 0.0)} · MRR {row.get(mrr_key, 0.0)}</div>
                    <div class="kpi-sub">Faithfulness: {faith if faith is not None else "N/A"} | Relevance: {rel if rel is not None else "N/A"}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Interactive Evaluation Charts")
    labels = [r["Method"] for r in summary_rows]
    # Cool dark-mode ice/sky/cyan light-blue palette
    ice_blue_palette = ["#38bdf8", "#7dd3fc", "#0284c7"]

    if chart_mode == "Pie Charts (4 Metrics)":
        p1, p2 = st.columns(2, gap="medium")
        with p1:
            hr_vals = [float(r.get(f"Hit Rate@{top_k_eval}") or 0.0) for r in summary_rows]
            _render_pie_chart(
                f"Hit Rate@{top_k_eval} Distribution",
                labels,
                hr_vals,
                ice_blue_palette,
            )
        with p2:
            mrr_vals = [float(r.get(f"MRR@{top_k_eval}") or 0.0) for r in summary_rows]
            _render_pie_chart(
                f"MRR@{top_k_eval} Distribution",
                labels,
                mrr_vals,
                ice_blue_palette,
            )

        if use_llm_judge:
            p3, p4 = st.columns(2, gap="medium")
            with p3:
                faith_vals = [float(r.get("Avg Faithfulness") or 0.0) for r in summary_rows]
                _render_pie_chart(
                    "LLM Judge: Faithfulness Share",
                    labels,
                    faith_vals,
                    ice_blue_palette,
                )
            with p4:
                rel_vals = [float(r.get("Avg Answer Relevance") or 0.0) for r in summary_rows]
                _render_pie_chart(
                    "LLM Judge: Answer Relevance Share",
                    labels,
                    rel_vals,
                    ice_blue_palette,
                )
    else:
        _render_method_comparison_bar(summary_rows)

    with st.expander("Summary Table", expanded=False):
        st.table(summary_rows)

    st.markdown("#### Per-Question Breakdown & Judge Rationales")
    for key, title in [("dense", "Dense"), ("bm25", "BM25"), ("hybrid", "Hybrid")]:
        st.markdown(f"**{title} Results**")
        rows = by_method.get(key, {}).get("details", [])
        if not rows:
            st.write("No detailed results.")
        for idx, r in enumerate(rows, 1):
            terms = ", ".join(r.get("extracted_terms") or []) or "none"
            st.markdown(
                f"""
                <div class="rank-card">
                    <div class="kpi-label">Q{idx}: {r['question']}</div>
                    <div class="kpi-sub">Extracted terms: <code>{terms}</code> · Matched Rank: <code>{r.get('matched_rank')}</code> · Faithfulness: <code>{r.get('faithfulness')}</code> · Relevance: <code>{r.get('answer_relevance')}</code></div>
                    <div style="margin-top: 8px; color: #f0f9ff;"><strong>Answer:</strong> {r.get('answer', '')}</div>
                    <div class="kpi-sub" style="margin-top: 6px;">Faithfulness note: {r.get('faithfulness_reason', '')}</div>
                    <div class="kpi-sub">Relevance note: {r.get('relevance_reason', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.markdown("</div>", unsafe_allow_html=True)