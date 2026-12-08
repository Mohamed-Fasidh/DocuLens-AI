import json
import os
import time
import hashlib
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag import RAG, REFUSAL, ROOT, chunks
from reliability import ProviderUnavailable

load_dotenv(ROOT / ".env")

st.set_page_config(
    page_title="DocuLens AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {
    max-width: 1250px;
    padding-top: 4rem;
    padding-bottom: 4rem;
}
[data-testid="stSidebar"] {
    border-right: 1px solid #263449;
}
[data-testid="stMetric"] {
    background: #111B2D;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 14px;
}
[data-testid="stChatMessage"] {
    border: 1px solid #263449;
    border-radius: 16px;
    padding: 14px;
    margin-bottom: 12px;
}
[data-testid="stExpander"] {
    border-radius: 12px;
}
.stButton button {
    border-radius: 10px;
    min-height: 42px;
}
.hero {
    background: linear-gradient(120deg,#14263B,#102A30);
    border: 1px solid #294652;
    border-radius: 20px;
    padding: 20px 26px;
    margin-bottom: 14px;
}
.eyebrow {
    color: #5EEAD4;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
}
.hero h1 {
    color: #F8FAFC;
    font-size: 32px;
    margin: 10px 0;
}
.hero p {
    color: #94A3B8;
    margin-bottom: 0;
}
</style>
""", unsafe_allow_html=True)


def engine(size):
    if "engines" not in st.session_state:
        st.session_state.engines = {}

    if size not in st.session_state.engines:
        started = time.perf_counter()
        instance = RAG(size)
        instance.retrieve("Document initialization", "dense")
        instance.startup_seconds = time.perf_counter() - started
        st.session_state.engines[size] = instance

    return st.session_state.engines[size]


def read_json(name, default):
    path = ROOT / "docs" / name

    if not path.exists():
        return default

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return default


documents = sorted((ROOT / "data").glob("*.txt"))
manifest = read_json("sources.json", [])
evaluation = read_json("evaluation_summary.json", {})
best = evaluation.get("best", {})

if "history" not in st.session_state:
    st.session_state.history = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "failed_question" not in st.session_state:
    st.session_state.failed_question = None


with st.sidebar:
    st.title("◈ DocuLens AI")
    st.caption("DOCUMENT INTELLIGENCE WORKSPACE")
    st.divider()

    page = st.radio(
        "Workspace",
        [
            "Ask documents",
            "Document library",
            "Evaluation & performance",
            "System health",
        ],
    )

    st.divider()
    st.caption("RETRIEVAL CONFIGURATION")

    size = st.selectbox(
        "Chunk size",
        [800, 300],
        index=0 if best.get("size", 800) == 800 else 1,
        format_func=lambda x: f"{x} characters",
    )

    mode = st.selectbox(
        "Retrieval strategy",
        ["hybrid", "dense"],
        index=0 if best.get("mode", "hybrid") == "hybrid" else 1,
        format_func=lambda x: (
            "Hybrid search" if x == "hybrid"
            else "Semantic search"
        ),
    )

    st.caption("ONNX INT8 · FAISS · BM25")

    if st.button(
        "New conversation",
        use_container_width=True,
    ):
        st.session_state.history = []
        st.session_state.pending_question = None
        st.session_state.failed_question = None
        st.session_state.engines = {}
        st.rerun()

    if st.session_state.history:
        export = json.dumps(
            st.session_state.history,
            ensure_ascii=False,
            indent=2,
        )

        st.download_button(
            "Export conversation",
            export,
            "doculens_conversation.json",
            mime="application/json",
            use_container_width=True,
        )

    st.divider()
    st.caption("English / தமிழ்")
    st.caption("Grounded answers · Top 3 evidence chunks")


def render_answer(record):
    with st.chat_message("user"):
        st.text(record["question"])

    with st.chat_message("assistant"):
        st.text(record["answer"])

        if record["answer"] == REFUSAL:
            st.info("No answer with verified supporting evidence was produced.")

        st.caption(
            f'{record["seconds"]:.2f} seconds · '
            f'{len(record["sources"])} citations · '
            f'{record["size"]} characters · '
            f'{record["mode"]} retrieval'
        )

        for i, source in enumerate(record["sources"], 1):
            with st.expander(
                f'[{i}] {source["document"]} · '
                f'Offset {source["offset"]}'
            ):
                st.caption("EXACT SUPPORTING QUOTE")
                st.text(source["quote"])

                st.caption("COMPLETE RETRIEVED CHUNK")
                st.text(source["text"])

                st.caption(
                    f'Dense similarity: {source["score"]:.3f}'
                )


if page == "Ask documents":
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">EVIDENCE-FIRST INTELLIGENCE</div>
        <h1>Knowledge, with evidence.</h1>
        <p>Explore Earth, Mars and the Moon using
        document-grounded AI in English or Tamil.</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c, d = st.columns(4)

    a.metric("Documents", len(documents))
    b.metric("Evidence limit", 3)

    recall = best.get("recall_at_3")
    latency = best.get("mean_ms")

    c.metric(
        "Benchmark Recall@3",
        f"{recall:.0%}" if recall is not None else "N/A",
    )

    d.metric(
        "Benchmark retrieval",
        f"{latency:.2f} ms" if latency is not None else "N/A",
    )

    st.caption(
        f"Offline benchmark: {best.get('size', 'N/A')} characters / {best.get('mode', 'N/A')}. Not live answer accuracy."
    )

    try:
        with st.spinner("Preparing document intelligence..."):
            active_engine = engine(size)

        st.caption(
            f"Retrieval engine ready · "
            f"{len(active_engine.rows)} indexed chunks · "
            f"Initialization {active_engine.startup_seconds:.2f}s"
        )

    except Exception as exc:
        st.error("Document initialization failed.")
        st.caption(type(exc).__name__)
        st.stop()

    if not st.session_state.history:
        st.subheader("Explore your knowledge base")

        examples = [
            "Why does Mars appear red?",
            "How long does Earth take to orbit the Sun?",
            "How does lunar gravity compare with Earth's?",
            "செவ்வாயின் நிலவுகளின் பெயர்கள் என்ன?",
        ]

        columns = st.columns(2)

        for i, example in enumerate(examples):
            with columns[i % 2]:
                if st.button(
                    example,
                    key=f"example_{i}",
                    use_container_width=True,
                ):
                    st.session_state.pending_question = example

    for record in st.session_state.history:
        render_answer(record)

    failed = st.session_state.failed_question

    if failed:
        st.warning("The previous question could not be completed.")
        st.text(failed["question"])
        st.caption("Error category: " + failed["category"])

        retry_col, dismiss_col = st.columns(2)

        if retry_col.button("Retry question", key="retry_failed"):
            st.session_state.pending_question = failed["question"]
            st.session_state.failed_question = None
            st.rerun()

        if dismiss_col.button("Dismiss", key="dismiss_failed"):
            st.session_state.failed_question = None
            st.rerun()

    typed = st.chat_input(
        "Ask a question in English or Tamil...",
        max_chars=1000,
    )

    question = typed or st.session_state.pending_question
    st.session_state.pending_question = None

    if question and question.strip():
        try:
            with st.spinner(
                "Retrieving evidence and generating an answer..."
            ):
                started = time.perf_counter()

                answer, sources = active_engine.ask(
                    question,
                    mode,
                )

                elapsed = time.perf_counter() - started
                st.session_state.failed_question = None

                st.session_state.history.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                    "seconds": elapsed,
                    "size": size,
                    "mode": mode,
                })

            st.rerun()


        except ProviderUnavailable:
            st.session_state.failed_question = {
                "question": question,
                "category": "Provider temporarily unavailable",
            }
            st.rerun()

        except Exception as exc:
            st.session_state.failed_question = {
                "question": question,
                "category": type(exc).__name__,
            }
            st.rerun()


elif page == "Document library":
    st.title("Document library")
    st.caption("Explore source material and provenance.")

    a, b, c = st.columns(3)

    a.metric("Documents", len(documents))
    b.metric("Characters", sum(
        len(p.read_text(encoding="utf-8"))
        for p in documents
    ))
    c.metric("Indexed chunks", len(chunks(size)))

    search = st.text_input(
        "Search documents",
        placeholder="Search titles or document content...",
    )

    for path in documents:
        content = path.read_text(encoding="utf-8")

        if search and search.casefold() not in (
            path.name + content
        ).casefold():
            continue

        metadata = next(
            (m for m in manifest
             if m["document"] == path.name),
            {},
        )

        with st.container(border=True):
            st.subheader(path.stem.title() + " Facts")
            st.caption(
                f'NASA Science · {len(content):,} characters'
            )

            if metadata.get("source_url"):
                st.link_button(
                    "Original source",
                    metadata["source_url"],
                )

            with st.expander("Read document"):
                st.text(content)

            st.download_button(
                "Download document",
                path.read_bytes(),
                path.name,
                key=f"download_{path.name}",
            )


elif page == "Evaluation & performance":
    st.title("Evaluation & performance")
    st.caption("Measured retrieval quality and runtime evidence.")

    if best:
        a, b, c, d = st.columns(4)

        a.metric("Recall@3", f'{best["recall_at_3"]:.0%}')
        b.metric("Top-1", f'{best["top1"]:.0%}')
        c.metric("Mean latency", f'{best["mean_ms"]:.2f} ms')
        d.metric("P95 latency", f'{best["p95_ms"]:.2f} ms')

        st.subheader("Retrieval configuration comparison")

        configurations = evaluation.get("configurations", [])

        table = [
            {
                "Configuration": f'{r["size"]} / {r["mode"]}',
                "Top-1 (%)": round(r["top1"] * 100, 2),
                "Recall@3 (%)": round(r["recall_at_3"] * 100, 2),
                "MRR": round(r["mrr"], 3),
                "Mean latency (ms)": round(r["mean_ms"], 3),
            }
            for r in configurations
        ]

        st.dataframe(table, use_container_width=True)

        st.subheader("Multilingual retrieval")

        st.bar_chart({
            "Language": ["English", "Tamil"],
            "Recall@3 (%)": [
                best["EN_recall_at_3"] * 100,
                best["TA_recall_at_3"] * 100,
            ],
        }, x="Language", y="Recall@3 (%)")

        st.download_button(
            "Download evaluation report",
            json.dumps(evaluation, indent=2),
            "evaluation_summary.json",
            mime="application/json",
        )

    else:
        st.info("Run evaluate.py to generate benchmark results.")

    if st.session_state.history:
        st.subheader("Current session performance")

        times = [
            r["seconds"]
            for r in st.session_state.history
        ]

        st.metric(
            "Mean answer latency",
            f"{sum(times) / len(times):.2f} s",
        )

        st.line_chart(times)

    st.caption(
        "Retrieval accuracy does not establish answer correctness."
    )


elif page == "System health":
    st.title("System health")
    st.caption("Local runtime and document integrity.")

    a, b, c = st.columns(3)

    a.metric("Embedding backend",
             os.getenv("EMBEDDING_BACKEND", "onnx"))
    b.metric("Vector dimensions", 384)
    c.metric("Documents", len(documents))

    st.subheader("Source integrity")

    for item in manifest:
        path = ROOT / "data" / item["document"]

        passed = path.exists() and (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == item["sha256"]
        )

        if passed:
            st.success(f'{item["document"]}: SHA-256 verified')
        else:
            st.error(f'{item["document"]}: integrity failure')

    st.subheader("Answer provider")

    provider = os.getenv("LLM_PROVIDER", "ollama")

    st.write("Configured provider:", provider)

    if provider == "gemini":
        st.write("Model:", os.getenv("GEMINI_MODEL", "Not set"))
        st.write(
            "Credential configured:",
            bool(os.getenv("GEMINI_API_KEY")),
        )
    else:
        st.write("Model:", os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))

    st.info(
        "Configuration is displayed without exposing credentials. "
        "Provider connectivity has not been verified by this page."
    )

    st.subheader("Retrieval runtime")

    if st.button("Check retrieval engine"):
        try:
            instance = engine(size)

            st.success("Retrieval engine initialized successfully.")
            st.write("Indexed vectors:", instance.index.ntotal)
            st.write("Vector dimensions:", instance.index.d)
            st.write("Runtime:", type(instance.model).__name__)

        except Exception as exc:
            st.error(type(exc).__name__)
