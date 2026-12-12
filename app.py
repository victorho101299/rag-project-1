from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import get_settings, load_manifest
from src.generator import generate_answer
from src.llm import LLMClient
from src.retriever import ABLATION_PRESETS, BrewOpsRetriever, PipelineConfig

st.set_page_config(
    page_title="BrewOps RAG — Espresso Equipment Copilot",
    page_icon="☕",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading local Qdrant index & ONNX models...")
def get_services() -> tuple[BrewOpsRetriever, LLMClient]:
    settings = get_settings()
    llm = LLMClient(settings)
    retriever = BrewOpsRetriever(settings=settings, llm=llm)
    return retriever, llm


SAMPLE_QUERIES = [
    ("Exact Part Lookup", "What is La Marzocco Linea Classic S part number C.1.580.2?"),
    ("Safety & Electrical", "What fuse rating and water supply pressure are required for the La Marzocco Linea PB?"),
    ("Troubleshooting (GS3)", "My La Marzocco GS3 shows Water Tank Empty while filling boilers — what should I check?"),
    ("Rancilio Operation", "How do I put a Rancilio Classe 7 into standby mode and wake it back up?"),
    ("Cross-Model Comparison", "Compare the safety valve or boiler pressure requirements between La Marzocco Linea PB and Nuova Simonelli Appia Life."),
    ("Out-of-Scope Abstention", "What is the group gasket part number for a Slayer Steam EP?"),
]


def main() -> None:
    settings = get_settings()
    manifest = load_manifest()
    retriever, llm = get_services()

    st.title("☕ BrewOps RAG — Commercial Espresso Equipment Copilot")
    st.caption(
        "Multi-model technical troubleshooting & OEM parts assistant across **8 models / 3 OEMs / 16 public PDFs** — "
        "featuring **Hybrid Search (Dense + BM25 RRF)**, **Contextual Retrieval**, **Multi-Query Expansion**, and **Cross-Encoder Reranking**."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Pipeline Controls")

        model_options = {"auto": "Auto-Detect Model (Recommended)"}
        for m in manifest.models:
            model_options[m.model_id] = f"{m.manufacturer} — {m.model_name}"

        selected_model = st.selectbox(
            "Equipment Filter",
            options=list(model_options.keys()),
            format_func=lambda k: model_options[k],
            index=0,
        )

        preset_key = st.selectbox(
            "RAG Pipeline Stage (Live Ablation)",
            options=list(ABLATION_PRESETS.keys()),
            format_func=lambda k: ABLATION_PRESETS[k].name,
            index=len(ABLATION_PRESETS) - 1,
            help="Compare Naive Dense RAG against the full Hybrid + Contextual + Multi-Query + Reranker pipeline.",
        )

        top_k = st.slider("Top-K Context Chunks", min_value=3, max_value=8, value=5)

        st.divider()
        st.subheader("Quick-Try Prompts")
        for label, sample_q in SAMPLE_QUERIES:
            if st.button(f"{label}", use_container_width=True, key=f"sample_{label}"):
                st.session_state["active_query"] = sample_q

        st.divider()
        stats_path = settings.processed_dir / "corpus_stats.json"
        if stats_path.exists():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            st.metric("Indexed OEM Chunks", stats.get("total_chunks", 0))
        st.caption(
            f"**Synthesis Mode**: {'LLM (' + settings.llm_model + ')' if llm.enabled else 'Local Extractive (set LLM_API_KEY in .env for LLM)'}"
        )

    tab_chat, tab_eval, tab_corpus = st.tabs(
        ["🔧 Troubleshoot & Pipeline Trace", "📊 5-Stage Ablation Benchmark", "📚 Indexed OEM Fleet"]
    )

    with tab_chat:
        default_q = st.session_state.get("active_query", "")
        with st.form("query_form", clear_on_submit=False):
            query = st.text_input(
                "Ask a troubleshooting, spec, or OEM part-number question:",
                value=default_q,
                placeholder="e.g., What fuse rating does the La Marzocco Linea PB require? Or look up part C.1.580.2...",
            )
            submitted = st.form_submit_button("Run RAG Pipeline", type="primary")

        if submitted and query.strip():
            st.session_state["active_query"] = query.strip()
            base_cfg = ABLATION_PRESETS[preset_key]
            cfg = PipelineConfig(
                name=base_cfg.name,
                use_hybrid=base_cfg.use_hybrid,
                use_contextual=base_cfg.use_contextual,
                use_routing=base_cfg.use_routing,
                use_multi_query=base_cfg.use_multi_query,
                use_reranker=base_cfg.use_reranker,
                candidate_limit=base_cfg.candidate_limit,
                top_k=top_k,
                capture_channel_ranks=True,
            )
            with st.spinner("Running retrieval, reranking & grounded synthesis..."):
                trace = retriever.retrieve(query.strip(), config=cfg, model_override=selected_model)
                answer_resp = generate_answer(query.strip(), trace, llm)
            st.session_state["last_response"] = answer_resp

        answer_resp = st.session_state.get("last_response")
        if answer_resp:
            trace = answer_resp.trace
            # Top telemetry bar
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pipeline", trace.config_name.split(". ", 1)[-1])
            c2.metric("Routing Scope", trace.routing.scope)
            c3.metric("Sub-Queries", len(trace.sub_queries))
            c4.metric("Latency", f"{trace.latency_ms:.0f} ms")

            if trace.abstained:
                st.warning(answer_resp.answer)
            else:
                st.markdown(answer_resp.answer)

            # Live RAG Pipeline Inspector
            with st.expander("🔍 Live RAG Pipeline Inspector (Routing → Multi-Query → Hybrid RRF → Reranker → Context)", expanded=True):
                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown("**1. Equipment Router & SKU Detector**")
                    st.json(
                        {
                            "scope": trace.routing.scope,
                            "target_models": trace.routing.target_models or ["all (unfiltered)"],
                            "detected_skus": trace.routing.detected_skus,
                            "out_of_fleet_mention": trace.routing.out_of_fleet_mention,
                            "stage_timings_ms": {k: round(v, 1) for k, v in trace.stage_timings_ms.items()},
                        }
                    )
                with col_r:
                    st.markdown("**2. Multi-Query Expansion**")
                    for idx, sq in enumerate(trace.sub_queries, start=1):
                        tag = "Original (1.5x)" if idx == 1 else f"Expansion #{idx - 1}"
                        st.markdown(f"- **{tag}**: `{sq}`")

                if trace.results:
                    st.markdown(f"**3. Hybrid Search & Cross-Encoder Reranking** *(pooled {trace.candidates_before_rerank} → kept {len(trace.results)})*")
                    rows = []
                    for ch in trace.results:
                        delta = ch.rank_delta
                        delta_str = f"↑ +{delta}" if delta > 0 else (f"↓ {delta}" if delta < 0 else "—")
                        rows.append(
                            {
                                "Rank": ch.post_rerank_rank,
                                "Pre-Rerank": ch.pre_rerank_rank,
                                "Delta": delta_str,
                                "Dense #": ch.dense_rank if ch.dense_rank else "—",
                                "BM25 #": ch.bm25_rank if ch.bm25_rank else "—",
                                "SKU Match": "✓" if ch.exact_sku_match else "",
                                "Rerank Score": round(ch.rerank_score, 3) if ch.rerank_score is not None else "—",
                                "Equipment": f"{ch.manufacturer} {ch.model_name}",
                                "Source": f"{'Parts' if ch.doc_type == 'parts_catalog' else 'Manual'} p.{ch.page_number}",
                                "Section": ch.section_title[:42],
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                    st.markdown("**4. Contextual Retrieval Chunk Inspector**")
                    for ch in trace.results:
                        with st.expander(
                            f"#{ch.post_rerank_rank} | {ch.manufacturer} {ch.model_name} — {ch.section_title} (p. {ch.page_number})"
                        ):
                            st.info(ch.context_header or "(No contextual header in Naive mode)")
                            st.code(ch.raw_text, language=None)
                            if ch.part_numbers:
                                st.caption("Extracted OEM Part Codes: " + ", ".join(f"`{p}`" for p in ch.part_numbers[:15]))

    with tab_eval:
        if not settings.eval_results_path.exists():
            st.info("No evaluation results found yet. Run `uv run python -m eval.evaluate` to generate the 5-stage ablation report.")
        else:
            eval_data = json.loads(settings.eval_results_path.read_text(encoding="utf-8"))
            summary = eval_data["summary"]
            df_sum = pd.DataFrame(summary)

            naive_row = summary[0]
            full_row = summary[-1]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Hit@5 (Full vs Naive)",
                f"{full_row['hit_at_5']*100:.1f}%",
                f"{(full_row['hit_at_5'] - naive_row['hit_at_5'])*100:+.1f}%",
            )
            k2.metric(
                "MRR@5 (Full vs Naive)",
                f"{full_row['mrr_at_5']:.3f}",
                f"{full_row['mrr_at_5'] - naive_row['mrr_at_5']:+.3f}",
            )
            k3.metric(
                "Wrong-Model Rate",
                f"{full_row['wrong_model_rate']*100:.1f}%",
                f"{(full_row['wrong_model_rate'] - naive_row['wrong_model_rate'])*100:+.1f}%",
                delta_color="inverse",
            )
            k4.metric(
                "Out-of-Scope Abstention",
                f"{full_row['abstention_accuracy']*100:.1f}%",
                f"{(full_row['abstention_accuracy'] - naive_row['abstention_accuracy'])*100:+.1f}%",
            )

            st.subheader("5-Stage Ablation Summary")
            display_df = df_sum.copy()
            display_df["Hit@5"] = (display_df["hit_at_5"] * 100).map("{:.1f}%".format)
            display_df["Part Lookup Hit@5"] = (display_df["part_lookup_hit_at_5"] * 100).map("{:.1f}%".format)
            display_df["MRR@5"] = display_df["mrr_at_5"].map("{:.3f}".format)
            display_df["Wrong-Model Rate"] = (display_df["wrong_model_rate"] * 100).map("{:.1f}%".format)
            display_df["Abstention Acc"] = (display_df["abstention_accuracy"] * 100).map("{:.1f}%".format)
            display_df["Avg Latency (ms)"] = display_df["avg_latency_ms"].map("{:.0f}".format)
            st.dataframe(
                display_df[["stage", "Hit@5", "Part Lookup Hit@5", "MRR@5", "Wrong-Model Rate", "Abstention Acc", "Avg Latency (ms)"]],
                use_container_width=True,
                hide_index=True,
            )

            short_labels = {
                "1. Naive Dense": "1. Naive",
                "2. + Hybrid (Dense + BM25)": "2. +Hybrid",
                "3. + Contextual Retrieval": "3. +Context",
                "4. + Multi-Query & Routing": "4. +MQ+Route",
                "5. + Cross-Encoder Rerank (Full)": "5. +Rerank",
            }
            chart_base = df_sum.copy()
            chart_base["short_stage"] = chart_base["stage"].map(lambda s: short_labels.get(s, s))

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Retrieval Quality Progression (Hit@5, MRR@5, Part Lookup)**")
                chart_df = chart_base.set_index("short_stage")[["hit_at_5", "mrr_at_5", "part_lookup_hit_at_5"]]
                chart_df.columns = ["Hit@5", "MRR@5", "Part Lookup Hit@5"]
                st.bar_chart(chart_df, stack=False)
            with c_right:
                st.markdown("**Cross-Model Contamination (Lower is Better)**")
                contam_df = chart_base.set_index("short_stage")[["wrong_model_rate"]]
                contam_df.columns = ["Wrong-Model Rate"]
                st.bar_chart(contam_df)

            st.subheader("Per-Query Comparison: Naive Dense vs. Full Pipeline")
            per_q = eval_data.get("per_query_comparison", [])
            if per_q:
                st.dataframe(pd.DataFrame(per_q), use_container_width=True, hide_index=True)

    with tab_corpus:
        st.subheader("Ingested Commercial Espresso Machine Fleet (8 Models / 16 Public OEM PDFs)")
        stats_path = settings.processed_dir / "corpus_stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        m_stats = stats.get("models", {})
        fleet_rows = []
        for m in manifest.models:
            ms = m_stats.get(m.model_id, {})
            fleet_rows.append(
                {
                    "OEM": m.manufacturer,
                    "Model": m.model_name,
                    "Total Chunks": ms.get("chunks", 0),
                    "Manual": ms.get("manual_chunks", 0),
                    "Parts": ms.get("parts_chunks", 0),
                    "Unique SKUs": ms.get("unique_skus", 0),
                    "Architecture": m.architecture,
                }
            )
        st.dataframe(pd.DataFrame(fleet_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
