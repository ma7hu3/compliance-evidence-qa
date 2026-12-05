"""Streamlit UI: upload compliance documents, ask a question, read the answer
with citations.

Run from the project root:

    streamlit run app.py
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.batch import (
    DEFAULT_WORKERS,
    answer_batch,
    fill_workbook,
    load_questions,
    write_results,
)
from src.ingestion import LOADERS, load_document
from src.providers import PROVIDERS, get_provider
from src.retrieval import FETCH_K, MMR_LAMBDA, TOP_K, DocumentIndex
from src.usage import summarise

load_dotenv()

st.set_page_config(page_title="Compliance Document Q&A", layout="wide")

def _files_key(files) -> str:
    """Identify the uploaded set for the index cache by file names and contents."""

    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        # Contents, not size: an edited policy with the same name and size must not reuse the old index.
        h.update(f.getvalue())
    return h.hexdigest()[:16]

@st.cache_resource(show_spinner=False)
def build_index(files_key: str, _payloads: list[tuple[str, bytes]]):
    """Parse and embed once per upload. Prevent re-embed every keystroke.
    Write files to a temp directory for loader and source_file to find
    """
    _payloads = sorted(_payloads, key=lambda p: p[0])
    tmp = Path(tempfile.mkdtemp(prefix="cd_docs_"))
    chunks, skipped = [], []
    for name, data in _payloads:
        path = tmp / name
        path.write_bytes(data)
        try:
            chunks.extend(load_document(path))
        except Exception as e:
            skipped.append(f"{name}: {e}")

    index = DocumentIndex(chunks) if chunks else None
    return index, chunks, skipped

with st.sidebar:
    st.header("Model")
    options = list(PROVIDERS)
    configured = os.environ.get("LLM_PROVIDER", "ollama").lower()
    provider_name = st.selectbox(
        "Provider",
        options,
        index=options.index(configured) if configured in options else 0,
        help="ollama runs locally for free while anthropic is the hosted model.",
    )
    model =st.text_input(
        "Model (blank = default)",
        value="",
        placeholder="llama3.1:8b / claude-haiku-5-5",  
    ).strip() or None

    if provider_name == "anthropic":
        cite_mode = st.radio(
            "Citation mechanism",
            ["native", "prompt"],
            help=(
                "native: the Citations API reports which span was used. "
                "prompt: the model writes [n] markers, same as a local model"
            ),
        )
    else:
        cite_mode = "prompt"
        st.caption("Local models have no native citation API, hence requires [n] markers")

    st.header("Retrieval")
    st.caption(
        f"k={TOP_K}, fetch_k={FETCH_K}, lambda={MMR_LAMBDA}, "
        f"granularity=chunk. Tuned with a parameter sweep."
    )
    # Optional and paid, so it is offered only when its key is configured.
    use_jev = bool(os.environ.get("TYPESAFE_API_KEY")) and st.checkbox(
        "Rerank with Jev (TypeSafe, paid)",
        value=False,
        help=(
            "Reranks the top 50 passages from embedding + keyword search with "
            "TypeSafe's Jev. In evaluation it raised correct-and-cited answers "
            "from 0.583 to 0.733 with Claude Haiku 5.5, for about $0.0007 per question. "
            "Those 50 passages of your documents are sent to TypeSafe for each "
            "question, even when the answering model runs locally."
        ),
    )
    setup = {"retriever": "hybrid", "rerank": "jev"} if use_jev else {}

    st.divider()
    st.caption("Session Usage")
    usage_box = st.empty()
    usage_box.json(summarise(provider=provider_name), expanded=False)

st.title("Compliance Document Q&A")
st.caption(
    "Upload policy documents and ask a question. Every answer cites the page, "
    "section or cell it came from, or says that the documents do not cover it."
)

uploads = st.file_uploader(
    "Documents",
    type=[ext.lstrip(".") for ext in sorted(LOADERS)],
    accept_multiple_files=True,
)

if not uploads:
    st.info("Upload one or more PDF, DOCX or XLSX files to begin. "
            "Once loaded you can ask a single question or answer a whole "
            "questionnaire in the Batch tab."
        )
    st.stop()

with st.spinner("Parsing and embedding..."):
    index, chunks, skipped = build_index(
        _files_key(uploads), [(f.name, f.getvalue()) for f in uploads]
    )

if skipped:
    st.warning(f"{len(skipped)} file(s) could not be read:\n\n" + "\n\n".join(skipped))

if index is None: 
    st.error("Nothing could be parsed from those files.")
    st.stop()

n_files = len({c.source_file for c in chunks})
st.success(f"{len(chunks)} chunks from {n_files} file(s), {index.n_windows} embedding windows")

tab_ask, tab_batch = st.tabs(["Ask a question", "Batch questionnaire"])

# Tab 1: one question
with tab_ask:
    question = st.text_input(
        "Question",
        placeholder="What must be done when a password is compromised?",
    )
    ask = st.button("Ask", type="primary", disabled=not question)

    if ask:
        hits = index.search(question, **setup)
        provider= get_provider(
            provider_name, model=model, cite_mode=cite_mode
        )
        try:
            with st.spinner(f"Asking {provider_name}..."):
                answer = provider.answer(question, hits)
        except RuntimeError as e:
            st.error(str(e))
            st.stop()

        st.session_state["last"] = (question, answer, hits)

    if "last" in st.session_state:
        question, answer, hits = st.session_state["last"]

        st.subheader("Answer:")
        if answer.abstained:
            st.warning(answer.text)
            st.caption("No citeable answer was found. Abstain from answering.")
        elif not answer.citations:
            st.error("Answered with no citation. Treat as ungrounded and do not trust without performing checks.")
            st.write(answer.text)
        else:
            st.write(answer.text)

        if answer.citations:
            st.subheader("Citations")
            for c in answer.citations:
                with st.expander(c.citation(), expanded=False):
                    if c.quoted_text:
                        st.markdown("**Span used:**")
                        st.info(c.quoted_text)
                    st.markdown("**Full chunk:**")
                    st.text(c.chunk.text)

        with st.expander(f"All {len(hits)} retrieved chunks (including uncited)"):
            cited_ids = {c.chunk.chunk_id for c in answer.citations}
            for rank, h in enumerate(hits, start=1):
                mark = "cited" if h.chunk.chunk_id in cited_ids else "not cited"
                st.markdown(
                    f"**{rank}. {h.chunk.source_file} - {h.chunk.citation()}** "
                    f"(score {h.score:.3f}, {h.chunk.chunk_type}, {mark})"
                )
                st.text(h.text[:600] + ("..." if len(h.text)> 600 else""))

        u = answer.usage
        label = {"api": "live call", "cache": "cache hit", "skipped": "no sources"}.get(
            u.source, u.source
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Latency", f"{u.latency_s:.2f}s", label)
        m2.metric("Input tokens", u.input_tokens)
        m3.metric("Output tokens", u.output_tokens)
        m4.metric("Cost", f"${u.cost_usd:.5f}")
        st.caption(f"{u.provider} / {u.model}, cite_mode={answer.cite_mode}")

# Tab 2: multiple question
with tab_batch:
    st.caption(
        "Upload a questionnaire and every question is answered with citations. " 
        "Answer sheet can be downloaded below."
    )

    q_upload = st.file_uploader(
        "Questions (CSV or XLSX with a 'Question' column)",
        type=["csv", "xlsx"],
        key="questions_upload",
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        workers = st.number_input(
            "Concurrent requests",
            min_value=1, max_value=32, value=DEFAULT_WORKERS,
        )
    with c2:
        use_cache = st.checkbox(
            "Reuse cached answers",
            value=False,
        )

    if q_upload is not None:
        suffix = Path(q_upload.name).suffix
        tmp_q = Path(tempfile.mkdtemp(prefix="cd_q_")) / f"questions{suffix}"
        tmp_q.write_bytes(q_upload.getvalue())

        try:
            questions = load_questions(tmp_q)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        n_multi = sum(1 for q in questions if q.is_multi)
        sheets = len({q.sheet for q in questions if q.sheet})
        detail = f"{len(questions)} questions found in {q_upload.name}"
        if sheets > 1:
            detail += f" across {sheets} sheets"
        if n_multi:
            detail += f", {n_multi} select-all"
        st.info(detail)
        with st.expander("Preview the questions"):
            for i, q in enumerate(questions[:20], start=1):
                tag = f"  _(select all — {len(q.options)} options)_" if q.is_multi else ""
                st.markdown(f"{i}. {q.text}{tag}")
            if len(questions) > 20:
                st.caption(f"... and {len(questions) - 20} more")

        if st.button("Answer all", type="primary", key="run_batch"):
            provider = get_provider(
                provider_name, model=model, cite_mode=cite_mode, use_cache=use_cache
            )

            bar = st.progress(0.0, text=f"0 / {len(questions)}")

            def on_progress(done: int, total: int) -> None:
                bar.progress(done / total, text=f"{done} / {total}")

            try:
                result = answer_batch(
                    index, questions, provider,
                    workers=int(workers), on_progress=on_progress, **setup,
                )
            except RuntimeError as e:
                st.error(str(e))
                st.stop()

            bar.empty()
            st.session_state["batch"] = result
            st.session_state["batch_src"] = str(tmp_q)
            st.session_state["batch_name"] = q_upload.name

    if "batch" in st.session_state:
        result = st.session_state["batch"]
        s = result.stats

        st.subheader("Results")
        st.dataframe(
            [{k: v for k, v in asdict(r).items() if k != "option_verdicts"}
            for r in result.rows],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Performance")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Wall clock", f"{s['wall_clock_s']:.1f}s",
                  f"{s['questions_per_second']:.2f} q/s")
        m2.metric("Median latency", f"{s['latency_p50_s']:.2f}s",
                  f"p95 {s['latency_p95_s']:.2f}s")
        # Sum of per-call latencies against wall clock: what the thread pool bought.
        concurrency = s["serial_call_time_s"] / s["generation_s"] if s["generation_s"] else 0
        m3.metric("Workers in flight", f"{concurrency:.1f}",
                  f"of {s['workers']} configured")
        m4.metric("Cost", f"${s['total_usd']:.4f}",
                  f"{s['input_tokens'] + s['output_tokens']} tokens")

        st.caption(
            f"retrieval {s['retrieval_s']}s (one batched embedding pass) + "
            f"generation {s['generation_s']}s  |  "
            f"{s['abstained']} abstained, {s['uncited_answers']} answered without a citation"
        )
        if s["cache_hits"]:
            st.warning(
                f"{s['cache_hits']} of {s['n_questions']} answers came from cache, "
                f"so these timings understate a cold run."
            )

        outdir = Path(tempfile.mkdtemp(prefix="cd_out_"))
        src = st.session_state.get("batch_src")
        name = st.session_state.get("batch_name", "questions.xlsx")
        if src and Path(src).suffix.lower() in (".xlsx", ".xlsm"):
            # Their workbook, filled in: sheets, formatting and columns intact.
            out = fill_workbook(src, result,
                                outdir / f"{Path(name).stem}_answered.xlsx")
        else:
            out = write_results(result, outdir / "answers.xlsx")
        st.download_button(
            f"Download {out.name}",
            data=out.read_bytes(),
            file_name=out.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )
        if s.get("select_all_unparsed"):
            st.warning(
                f"{s['select_all_unparsed']} select-all question(s) could not be "
                f"split per option; the full answer is on the question row."
            )

        with st.expander("Run details"):
            st.json(s)


usage_box.json(summarise(provider=provider_name), expanded=False)