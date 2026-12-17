import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Retrieval Lab", page_icon="📄", layout="wide")
st.title("RAG Document Assistant")
st.caption("Ingest your PDFs, ask questions, and compare dense, BM25, and hybrid retrieval.")

st.header("1. Document ingestion")
st.info("Put your PDF files in the project's files/ folder, then process them here.")
if st.button("Process / Refresh PDFs", type="primary"):
    with st.spinner("Extracting, chunking, embedding and storing PDFs..."):
        try:
            response = requests.post(f"{API_URL}/ingest", timeout=600)
            if response.ok:
                data = response.json()
                st.success(f"Processed {data['pdf_count']} PDFs and stored {data['total_chunks']} chunks.")
                for filename, count in data.get("chunk_counts", {}).items():
                    st.write(f"📄 {filename}: {count} chunks")
            else:
                st.error(response.text)
        except requests.RequestException as exc:
            st.error(f"Backend connection failed: {exc}")

st.divider()
st.header("2. Ask a question")
question = st.text_input("Your question", placeholder="Ask something from your PDFs...")
method_label = st.selectbox("Retrieval method", ["Hybrid (Dense + BM25)", "Dense only", "BM25 only"])
method = {
    "Hybrid (Dense + BM25)": "hybrid",
    "Dense only": "dense",
    "BM25 only": "bm25",
}[method_label]

if st.button("Ask question"):
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Retrieving context and generating an answer..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask", json={"question": question, "method": method}, timeout=300
                )
                if response.ok:
                    data = response.json()
                    st.subheader("Answer")
                    st.write(data.get("answer", "No answer returned."))
                    with st.expander("Retrieved source chunks"):
                        for i, chunk in enumerate(data.get("sources", []), 1):
                            st.markdown(f"**Chunk {i}**")
                            st.info(chunk)
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Backend connection failed: {exc}")

st.divider()
st.header("3. Compare retrieval methods")
st.caption("This compares the retrieved chunks only; it does not generate three separate answers.")
if st.button("Compare Dense vs BM25 vs Hybrid"):
    if not question.strip():
        st.warning("Enter a question above first.")
    else:
        with st.spinner("Running all three retrieval methods..."):
            try:
                response = requests.post(
                    f"{API_URL}/compare", json={"question": question}, timeout=300
                )
                if response.ok:
                    results = response.json()
                    tabs = st.tabs(["Dense", "BM25", "Hybrid"])
                    for tab, key in zip(tabs, ["dense", "bm25", "hybrid"]):
                        with tab:
                            chunks = results.get(key, [])
                            if not chunks:
                                st.write("No chunks returned.")
                            for i, item in enumerate(chunks, 1):
                                st.markdown(f"**Rank {i} · {item['source']}**")
                                st.info(item["text"])
                else:
                    st.error(response.text)
            except requests.RequestException as exc:
                st.error(f"Backend connection failed: {exc}")
