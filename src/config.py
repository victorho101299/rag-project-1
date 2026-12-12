from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Optional OpenAI-compatible LLM config
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # Qdrant storage (embedded local disk by default; optional remote URL)
    qdrant_url: str = ""
    qdrant_path: str = str(PROJECT_ROOT / "qdrant_data")
    collection_contextual: str = "espresso_contextual"
    collection_naive: str = "espresso_naive"

    # Local ONNX retrieval & reranking models (FastEmbed)
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Chunking & retrieval defaults
    chunk_max_chars: int = 1600
    chunk_overlap_chars: int = 220
    candidate_limit: int = 20
    final_top_k: int = 5
    rerank_min_score: float = -4.5  # Cross-encoder logit cutoff for out-of-scope abstention

    # Paths
    manifest_path: Path = PROJECT_ROOT / "data" / "manifest.yaml"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    context_cache_path: Path = PROJECT_ROOT / "data" / "processed" / "context_cache.json"
    eval_golden_path: Path = PROJECT_ROOT / "eval" / "golden_set.jsonl"
    eval_results_path: Path = PROJECT_ROOT / "eval" / "results.json"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key.strip())


class DocumentSpec(BaseModel):
    doc_id: str
    doc_type: Literal["operating_manual", "parts_catalog"]
    title: str
    url: str


class EquipmentModelSpec(BaseModel):
    model_id: str
    manufacturer: str
    model_name: str
    aliases: list[str]
    architecture: str
    documents: list[DocumentSpec]


class FleetManifest(BaseModel):
    models: list[EquipmentModelSpec]

    def by_id(self) -> dict[str, EquipmentModelSpec]:
        return {m.model_id: m for m in self.models}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def load_manifest() -> FleetManifest:
    settings = get_settings()
    with open(settings.manifest_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return FleetManifest.model_validate(raw)
