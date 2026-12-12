# BrewOps RAG — Multi-Model Hardware & Equipment Troubleshooting Assistant

A clean, pure-Python **Retrieval-Augmented Generation (RAG)** portfolio project that ingests **16 public OEM service manuals and spare parts catalogs across 8 commercial espresso machine models (3 manufacturers)** and solves the four core failure modes of technical documentation search:

1. **Exact OEM SKU & Error-Code Retrieval** → **Hybrid Search** (Dense `BAAI/bge-small-en-v1.5` + Sparse `Qdrant/bm25` + Reciprocal Rank Fusion + Exact SKU payload boost)
2. **Cross-Model Context Collapse** → **Contextual Retrieval** (Anthropic-style situating headers prepended before *both* dense and BM25 indexing, cached to JSON)
3. **Technician-to-OEM Vocabulary Gap** → **Equipment Routing & Multi-Query Expansion** (auto-detecting models/SKUs + generating 3 complementary manual & parts sub-queries)
4. **Top-K Precision & Hallucination Control** → **Local ONNX Cross-Encoder Reranking** (`Xenova/ms-marco-MiniLM-L-6-v2`) + strict out-of-fleet and missing-SKU abstention guardrails

Runs **100% locally with zero API keys** (embedded Qdrant + FastEmbed ONNX models + extractive grounded fallback), and upgrades to full LLM contextualization, query rewriting, and diagnostic synthesis by adding any OpenAI-compatible `LLM_API_KEY` (OpenAI, Gemini, OpenRouter, or Ollama) to `.env`.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["1. Ingestion Pipeline (src/ingest.py)"]
        PDF["16 Public OEM PDFs"] --> PARSE["PyMuPDF Parse + EN Filter + Chunk"]
        PARSE --> CTX["Contextual Header (LLM or Template)"]
        CTX --> QDB[("Local Qdrant: Dense + BM25")]
    end

    subgraph Online["2. Online Retrieval & Synthesis (src/retriever.py + src/generator.py)"]
        Q["Technician Query"] --> ROUTE["Model Router & SKU Detector"]
        ROUTE --> MQ["Multi-Query Expansion (3 Queries)"]
        MQ --> HYB["Qdrant Hybrid Search (Dense + BM25 -> RRF)"]
        QDB --> HYB
        HYB --> RR["Cross-Encoder Rerank (Top 20 -> Top 5)"]
        RR --> GUARD["Abstention Guardrail"]
        GUARD --> ANS["Grounded Answer + Page Citations"]
    end
```

---

## 5-Stage Ablation Benchmark (`eval/golden_set.jsonl`)

Evaluated across **30 hand-verified queries** grounded directly in the ingested OEM manuals and parts catalogs (9 exact OEM part-number lookups, 10 single-model troubleshooting questions, 4 cross-model comparisons, 3 colloquial symptom queries, and 4 out-of-scope / fabricated-SKU abstention tests). Each stage isolates one change on the exact same 1,450 chunks:

| Pipeline Stage | Hit@5 | Part Lookup Hit@5 | MRR@5 | Wrong-Model Rate | Out-of-Scope Abstention | Avg Latency (CPU) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Naive Dense** | 30.8% | 11.1% | 0.231 | 43.9% | 0.0% | 44 ms |
| **2. + Hybrid (Dense + BM25)** | 69.2% | 88.9% | 0.599 | 45.4% | 0.0% | 155 ms |
| **3. + Contextual Retrieval** | 92.3% | 100.0% | 0.790 | 25.4% | 0.0% | 155 ms |
| **4. + Multi-Query & Routing** | 92.3% | 100.0% | 0.806 | **0.0%** | 75.0% | 690 ms |
| **5. + Cross-Encoder Rerank (Full)** | **96.2%** | **100.0%** | **0.864** | **0.0%** | **100.0%** | 3,525 ms |

### Key Takeaways (Interview Discussion Points)
- **Why Hybrid Search matters for hardware docs**: Dense embeddings score only **11.1% Hit@5** on OEM part numbers (`C.1.580.2`, `LAD070/V`, `04100027`, `10701245`), because cosine similarity blurs neighboring alphanumeric SKUs. Adding BM25 + RRF + exact SKU matching jumps Part Lookup Hit@5 to **88.9% (+77.8%)**.
- **Why Contextual Retrieval matters**: Parts catalogs and manuals rarely repeat the machine name inside every table or paragraph. Prepending a situating header before embedding & BM25 indexing raises overall Hit@5 from **69.2% → 92.3%** and cuts Wrong-Model contamination nearly in half (**45.4% → 25.4%**) *before* any metadata filtering.
- **Why Equipment Routing + Multi-Query matters**: Auto-routing queries to target `model_id` payload filters eliminates cross-model leakage (**25.4% → 0.0%**) across sibling models (`Linea Classic S` vs `Linea PB`, `Classe 5` vs `Classe 7`), and splits cross-model comparisons into balanced per-model retrievals.
- **Why Cross-Encoder Reranking + Eval-Driven Guardrails matter**: Reranking top-20 candidates down to top-5 lifts Hit@5 to **96.2%** and MRR@5 to **0.864**. During evaluation, a fabricated SKU test (`Z.9.999` on Linea PB) initially scored positively because the catalog header matched "La Marzocco Linea PB"—leading to a strict missing-SKU abstention check that brought Out-of-Scope Abstention to **100%**.
- **Latency tradeoff**: On a 2-vCPU CPU-only machine, ONNX cross-encoder reranking adds ~2.8s over 20 candidates. In production, deploying the reranker on GPU or reducing the rerank pool from 20 → 12 cuts p95 latency substantially with minimal MRR loss.

---

## Indexed OEM Fleet (8 Models, 3 OEMs, 16 PDFs, 1,450 Chunks)

| OEM | Model | Operating Manual | Spare Parts Catalog | Indexed Chunks | Unique SKUs |
|---|---|---|---|---:|---:|
| **La Marzocco** | Linea Classic S | `MAN.29.1 V1.0` | `Parts Catalog V1.0` | 131 | 349 |
| **La Marzocco** | Linea PB | `MAN.10.1.03 V4.1` | `Parts Catalog V3.4` | 258 | 399 |
| **La Marzocco** | GS3 (AV / MP) | `MAN.2.1.02 V2.0` | `Parts Catalog V3.4` | 176 | 345 |
| **La Marzocco** | Strada S | `MAN.32.1 V1.1` | `Parts Catalog V1.0` | 232 | 269 |
| **Nuova Simonelli** | Appia Life | `2-3GR User Manual` | `2-3GR Spare Parts` | 213 | 447 |
| **Nuova Simonelli** | Aurelia Wave | `Wave S-V Manual` | `Wave Spare Parts` | 204 | 563 |
| **Rancilio** | Classe 5 USB | `User Manual 2022-04` | `Parts Catalog v.99` | 105 | 183 |
| **Rancilio** | Classe 7 USB | `User Manual 2025-02` | `Parts Catalog 2021-05` | 131 | 186 |

---

## Project Structure

```text
brewops-rag/
├── pyproject.toml            # Python 3.12 dependencies (uv)
├── Makefile                  # One-command install, ingest, eval, api, ui, test
├── .env.example              # Optional OpenAI / Gemini / OpenRouter / Ollama LLM config
├── data/
│   └── manifest.yaml         # 8 models / 16 verified public OEM PDF URLs & aliases
├── src/
│   ├── config.py             # Pydantic settings & manifest loader
│   ├── llm.py                # Thin OpenAI-compatible client with keyless fallback
│   ├── ingest.py             # Download -> PyMuPDF parse + EN filter -> Contextualize -> Qdrant
│   ├── retriever.py          # Router, Multi-Query, Qdrant Hybrid RRF, Cross-Encoder Reranker
│   ├── generator.py          # Grounded answer synthesis + inline citations + abstention
│   └── api.py                # Lean FastAPI service (/health, /models, /ask, /eval/results)
├── eval/
│   ├── golden_set.jsonl      # 30 verified queries across 5 categories
│   ├── evaluate.py           # 5-stage ablation benchmark runner
│   └── results.json          # Saved benchmark results rendered in Streamlit
├── app.py                    # Single-file Streamlit UI (Chat + Pipeline Trace + Eval Charts)
└── tests/
    └── test_rag.py           # Unit tests + live FastAPI smoke test
```

---

## Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Download all 16 public OEM PDFs, parse/chunk, add contextual headers & index local Qdrant
uv run python -m src.ingest

# 3. Launch the interactive Streamlit UI (Troubleshoot + Pipeline Inspector + Eval Dashboard)
uv run streamlit run app.py
```

### Optional: Run the FastAPI Service, Benchmark, or Tests

```bash
# Run the 5-stage ablation benchmark (writes eval/results.json)
uv run python -m eval.evaluate

# Start the FastAPI REST server (http://localhost:8000/docs)
uv run uvicorn src.api:app --reload

# Run linter & test suite
uv run ruff check src eval tests app.py
uv run pytest -v
```

> **Note on local Qdrant locking**: Embedded Qdrant (`./qdrant_data`) allows one local process at a time. Run either `app.py` or `src.api` locally, or point `QDRANT_URL=http://localhost:6333` in `.env` if running a shared Qdrant server.

### Optional: Enable Live LLM Generation (OpenAI / Gemini / OpenRouter / Ollama)

Copy `.env.example` to `.env` and set your credentials:

```bash
cp .env.example .env
# Edit .env with LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL
```

With `LLM_API_KEY` set:
- `src/ingest.py --contextual-mode llm` generates LLM-written Contextual Retrieval headers (cached in `data/processed/context_cache.json`).
- `src/retriever.py` uses the LLM for structured Multi-Query Expansion.
- `src/generator.py` synthesizes conversational, cited troubleshooting guides with safety callouts and OEM parts tables.
