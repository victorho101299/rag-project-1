from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_settings, load_manifest
from src.generator import generate_answer
from src.llm import LLMClient
from src.retriever import ABLATION_PRESETS, BrewOpsRetriever, PipelineConfig


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600, description="Technician troubleshooting or parts query")
    model_filter: str = Field(
        default="auto",
        description="Optional model_id to force filtering, or 'auto' for automatic equipment routing",
    )
    preset: str = Field(
        default="v5_full",
        description="Ablation preset: v1_naive_dense, v2_hybrid, v3_contextual, v4_multi_query, or v5_full",
    )
    top_k: int = Field(default=5, ge=1, le=10)
    include_channel_ranks: bool = Field(
        default=True,
        description="Capture separate Dense vs BM25 ranks for pipeline inspection",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    llm = LLMClient(settings)
    retriever = BrewOpsRetriever(settings=settings, llm=llm)
    app.state.settings = settings
    app.state.llm = llm
    app.state.retriever = retriever
    yield
    retriever.client.close()


app = FastAPI(
    title="BrewOps RAG API",
    description="Multi-Model Commercial Espresso Equipment Troubleshooting & Parts Assistant",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    settings = app.state.settings
    retriever: BrewOpsRetriever = app.state.retriever
    llm: LLMClient = app.state.llm
    ctx_exists = retriever.client.collection_exists(settings.collection_contextual)
    naive_exists = retriever.client.collection_exists(settings.collection_naive)
    ctx_count = retriever.client.count(settings.collection_contextual).count if ctx_exists else 0
    naive_count = retriever.client.count(settings.collection_naive).count if naive_exists else 0
    return {
        "status": "ok" if ctx_count > 0 else "not_indexed",
        "llm_mode": "llm" if llm.enabled else "extractive_fallback",
        "llm_model": settings.llm_model if llm.enabled else None,
        "collections": {
            settings.collection_contextual: ctx_count,
            settings.collection_naive: naive_count,
        },
        "models_config": {
            "dense": settings.dense_model,
            "sparse": settings.sparse_model,
            "reranker": settings.reranker_model,
        },
    }


@app.get("/models")
def list_models() -> dict[str, Any]:
    settings = app.state.settings
    manifest = load_manifest()
    stats_path = settings.processed_dir / "corpus_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    model_stats = stats.get("models", {})

    items = []
    for m in manifest.models:
        ms = model_stats.get(m.model_id, {})
        items.append(
            {
                "model_id": m.model_id,
                "manufacturer": m.manufacturer,
                "model_name": m.model_name,
                "architecture": m.architecture,
                "documents": [d.model_dump() for d in m.documents],
                "indexed_chunks": ms.get("chunks", 0),
                "unique_skus": ms.get("unique_skus", 0),
            }
        )
    return {"total_models": len(items), "total_chunks": stats.get("total_chunks", 0), "models": items}


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    if req.preset not in ABLATION_PRESETS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown preset '{req.preset}'. Choose from: {list(ABLATION_PRESETS.keys())}",
        )
    base_cfg = ABLATION_PRESETS[req.preset]
    cfg = PipelineConfig(
        name=base_cfg.name,
        use_hybrid=base_cfg.use_hybrid,
        use_contextual=base_cfg.use_contextual,
        use_routing=base_cfg.use_routing,
        use_multi_query=base_cfg.use_multi_query,
        use_reranker=base_cfg.use_reranker,
        candidate_limit=base_cfg.candidate_limit,
        top_k=req.top_k,
        capture_channel_ranks=req.include_channel_ranks,
    )
    retriever: BrewOpsRetriever = app.state.retriever
    llm: LLMClient = app.state.llm
    trace = retriever.retrieve(req.query, config=cfg, model_override=req.model_filter)
    response = generate_answer(req.query, trace, llm)
    return response.to_dict()


@app.get("/eval/results")
def eval_results() -> dict[str, Any]:
    settings = app.state.settings
    if not settings.eval_results_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation results not found. Run `python -m eval.evaluate`.")
    return json.loads(settings.eval_results_path.read_text(encoding="utf-8"))
