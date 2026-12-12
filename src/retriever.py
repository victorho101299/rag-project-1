from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from src.config import Settings, get_settings, load_manifest
from src.ingest import extract_part_numbers, get_qdrant_client
from src.llm import LLMClient

logger = logging.getLogger(__name__)

# Out-of-corpus espresso machine brands/models to trigger safe abstention
OUT_OF_FLEET_BRANDS = (
    "slayer", "synesso", "kees van der westen", "victoria arduino", "sanremo",
    "faema", "breville", "rocket espresso", "bezzera", "lelit", "profitec",
    "ecm synchronika", "decent espresso", "modbar", "linea micra", "linea mini",
    "kb90", "gb5", "fb80", "fb70", "classe 9", "classe 11", "epoca",
)

# Domain synonym rules for zero-key Multi-Query Expansion fallback
DOMAIN_EXPANSIONS: list[tuple[str, str, str]] = [
    (
        r"leak|drip|ooz|wet|seep|spray",
        "group head gasket O-ring diffuser screen dispersion seal leak replacement",
        "spare parts catalog gasket O-ring valve seal kit part number",
    ),
    (
        r"cold|not heat|heat|temp|pid|overheat|scald",
        "boiler heating element temperature probe PT1000 PID thermostat thermal cut-out",
        "spare parts heating element temperature probe sensor thermostat relay part number",
    ),
    (
        r"low pressure|pressure|weak|pump|bar|flow",
        "water supply pressure rotary pump bypass expansion valve pressure gauge 9 bar",
        "spare parts pump motor pressure gauge expansion valve flowmeter part number",
    ),
    (
        r"steam|wand|milk|froth|vapor",
        "steam boiler pressure safety valve anti-vacuum valve steam tap wand assembly",
        "spare parts steam tap wand gasket anti-vacuum safety valve part number",
    ),
    (
        r"fill|autofill|auto-fill|tank|reservoir|empty|level",
        "steam boiler water level probe autofill solenoid valve water reservoir empty error",
        "spare parts level probe solenoid valve water tank sensor part number",
    ),
    (
        r"error|alarm|message|display|flash|blink|fault|code",
        "machine function messages display alarm error troubleshooting reset procedure",
        "spare parts control board PCB keypad display sensor wiring part number",
    ),
    (
        r"clean|backflush|back flush|descal|maint|daily|weekly|standby|stand-by",
        "periodic maintenance cleaning backflush blind filter detergent standby mode",
        "spare parts blind filter diffuser screen group gasket cleaning accessories",
    ),
    (
        r"fuse|power|breaker|rcd|electric|voltage|wire|switch|turn on|dead",
        "main switch fuse rating circuit breaker RCD hazardous voltage electrical installation",
        "spare parts main switch fuse panel relay cable wiring electrical system part number",
    ),
    (
        r"part|sku|code|catalog|replace|number|order|spare",
        "component assembly replacement procedure installation specifications",
        "spare parts catalog assembly table OEM part code description",
    ),
]


@dataclass
class PipelineConfig:
    """Toggleable RAG stages used both in production UI and 4-stage ablation benchmarks."""

    name: str = "full"
    use_hybrid: bool = True
    use_routing: bool = True
    use_multi_query: bool = True
    use_reranker: bool = True
    candidate_limit: int = 20
    top_k: int = 5
    capture_channel_ranks: bool = False


ABLATION_PRESETS: dict[str, PipelineConfig] = {
    "v1_naive_dense": PipelineConfig(
        name="1. Naive Dense",
        use_hybrid=False,
        use_routing=False,
        use_multi_query=False,
        use_reranker=False,
    ),
    "v2_hybrid": PipelineConfig(
        name="2. + Hybrid (Dense + BM25)",
        use_hybrid=True,
        use_routing=False,
        use_multi_query=False,
        use_reranker=False,
    ),
    "v3_multi_query": PipelineConfig(
        name="3. + Multi-Query & Routing",
        use_hybrid=True,
        use_routing=True,
        use_multi_query=True,
        use_reranker=False,
    ),
    "v4_full": PipelineConfig(
        name="4. + Cross-Encoder Rerank (Full)",
        use_hybrid=True,
        use_routing=True,
        use_multi_query=True,
        use_reranker=True,
    ),
}


@dataclass
class RoutingDecision:
    scope: str  # single_model | multi_model | fleet_wide
    target_models: list[str]
    detected_skus: list[str]
    out_of_fleet_mention: str | None = None
    override_applied: bool = False


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_type: str
    model_id: str
    manufacturer: str
    model_name: str
    page_number: int
    section_title: str
    subsystem: str
    part_numbers: list[str]
    has_safety_warning: bool
    raw_text: str
    rrf_score: float = 0.0
    rerank_score: float | None = None
    pre_rerank_rank: int = 0
    post_rerank_rank: int = 0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    exact_sku_match: bool = False
    matched_subqueries: list[int] = field(default_factory=list)

    @property
    def rank_delta(self) -> int:
        if self.pre_rerank_rank and self.post_rerank_rank:
            return self.pre_rerank_rank - self.post_rerank_rank
        return 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rank_delta"] = self.rank_delta
        return d


@dataclass
class RetrievalTrace:
    query: str
    config_name: str
    routing: RoutingDecision
    sub_queries: list[str]
    candidates_before_rerank: int
    results: list[RetrievedChunk]
    abstained: bool = False
    abstention_reason: str = ""
    latency_ms: float = 0.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "config_name": self.config_name,
            "routing": asdict(self.routing),
            "sub_queries": self.sub_queries,
            "candidates_before_rerank": self.candidates_before_rerank,
            "results": [r.to_dict() for r in self.results],
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "latency_ms": round(self.latency_ms, 1),
            "stage_timings_ms": {k: round(v, 1) for k, v in self.stage_timings_ms.items()},
        }


def route_query(query: str, model_override: str | None = None) -> RoutingDecision:
    """Detect equipment model(s), exact OEM part numbers, and out-of-fleet mentions."""
    manifest = load_manifest()
    lower_q = query.lower()
    detected_skus = extract_part_numbers(query)

    if model_override and model_override != "auto":
        return RoutingDecision(
            scope="single_model",
            target_models=[model_override],
            detected_skus=detected_skus,
            override_applied=True,
        )

    # Match aliases longest-first to avoid "linea classic" shadowing "linea classic s"
    alias_pairs: list[tuple[str, str]] = []
    for m in manifest.models:
        for alias in m.aliases:
            alias_pairs.append((alias.lower(), m.model_id))
    alias_pairs.sort(key=lambda item: len(item[0]), reverse=True)

    matched_models: list[str] = []
    masked_q = lower_q
    for alias, model_id in alias_pairs:
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, masked_q):
            if model_id not in matched_models:
                matched_models.append(model_id)
            masked_q = re.sub(pattern, " ", masked_q)

    # Check if user explicitly asked about an unindexed machine
    out_of_fleet: str | None = None
    if not matched_models:
        for brand in OUT_OF_FLEET_BRANDS:
            pattern = r"(?<![a-z0-9])" + re.escape(brand) + r"(?![a-z0-9])"
            if re.search(pattern, lower_q):
                out_of_fleet = brand.title()
                break

    if len(matched_models) == 1:
        scope = "single_model"
    elif len(matched_models) > 1:
        scope = "multi_model"
    else:
        scope = "fleet_wide"

    return RoutingDecision(
        scope=scope,
        target_models=matched_models,
        detected_skus=detected_skus,
        out_of_fleet_mention=out_of_fleet,
    )


def expand_queries_rule_based(query: str, routing: RoutingDecision) -> list[str]:
    """Generate 3 targeted sub-queries (original + technical manual + parts catalog)."""
    lower_q = query.lower()
    tech_terms: list[str] = []
    parts_terms: list[str] = []

    for pattern, tech_exp, parts_exp in DOMAIN_EXPANSIONS:
        if re.search(pattern, lower_q):
            tech_terms.append(tech_exp)
            parts_terms.append(parts_exp)

    if not tech_terms:
        tech_terms.append("operating manual troubleshooting procedure specifications safety")
        parts_terms.append("spare parts catalog assembly OEM part code component")

    # Strip already-routed brand/model names from expansion queries so BM25/dense
    # focus on technical terms rather than cover/title pages (model_id filter scopes models).
    core_q = query.strip()
    if routing.target_models:
        manifest_map = load_manifest().by_id()
        for mid in routing.target_models:
            if mid in manifest_map:
                m = manifest_map[mid]
                for token in sorted([m.manufacturer, m.model_name, *m.aliases], key=len, reverse=True):
                    core_q = re.sub(r"(?i)(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])", " ", core_q)
    core_q = re.sub(r"\s+", " ", core_q).strip() or query.strip()

    q_tech = f"{core_q} {tech_terms[0]}".strip()
    q_parts = f"{' '.join(routing.detected_skus)} {core_q} {parts_terms[0]}".strip()

    # Deduplicate while preserving order
    sub_queries: list[str] = []
    for candidate in (query.strip(), re.sub(r"\s+", " ", q_tech), re.sub(r"\s+", " ", q_parts)):
        if candidate and candidate not in sub_queries:
            sub_queries.append(candidate)
    return sub_queries[:3]


# Compact function-word sets for cleaning inline multilingual manuals (DE/FR/IT/ES/PT)
# before scoring with an English-only cross-encoder reranker.
_EN_FUNC_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "not", "use", "can",
    "to", "of", "in", "on", "by", "or", "is", "be", "at", "as", "if", "when", "any",
    "press", "hold", "switch", "button", "machine", "water", "steam", "boiler", "group",
    "coffee", "clean", "wake", "stand", "warning", "note", "check", "verify", "remove",
}
_FOREIGN_FUNC_WORDS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "und", "nicht", "mit", "für",
    "bei", "von", "zu", "zum", "zur", "oder", "wenn", "als", "nach", "vor", "aus", "auf",
    "ist", "sind", "werden", "kann", "können", "taste", "drücken", "maschine", "brühgruppe",
    "pour", "avec", "dans", "les", "une", "pas", "sur", "par", "est", "sont", "plus",
    "tout", "toute", "nous", "vous", "bouton", "appuyer", "groupe", "tenir", "poussé",
    "della", "delle", "degli", "per", "con", "non", "nel", "nella", "sul", "sulla",
    "macchina", "acqua", "caldaia", "vapore", "para", "las", "los", "del", "una", "por",
    "não", "uma", "com", "dos", "obwohl", "même",
}


def strip_non_english_lines(text: str) -> str:
    """Remove clearly non-English lines from inline multilingual manual chunks for reranking."""
    kept: list[str] = []
    for line in text.splitlines():
        words = re.findall(r"[a-zA-Zà-üÀ-Ü]{2,}", line.lower())
        if len(words) < 3:
            kept.append(line)
            continue
        en_hits = sum(1 for w in words if w in _EN_FUNC_WORDS)
        foreign_hits = sum(1 for w in words if w in _FOREIGN_FUNC_WORDS)
        if foreign_hits >= 2 and foreign_hits > en_hits:
            continue
        if en_hits == 0 and foreign_hits >= 1 and re.search(r"[äöüßéèêëàâùûçôîïñ]", line.lower()):
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    return cleaned if len(cleaned) >= 40 else text


def expand_queries(query: str, routing: RoutingDecision, llm: LLMClient) -> list[str]:
    """Use LLM for Multi-Query Expansion when configured; otherwise use domain rules."""
    if llm.enabled:
        manifest_map = load_manifest().by_id()
        model_context = ", ".join(
            f"{manifest_map[m].manufacturer} {manifest_map[m].model_name}"
            for m in routing.target_models
            if m in manifest_map
        ) or "commercial espresso machine fleet"
        omit_rule = (
            "- Do NOT repeat the manufacturer or model name inside the queries (the search index is already filtered to that model).\n"
            if routing.target_models
            else ""
        )
        system_prompt = (
            "Expand a technician question into 2 short keyword search queries for a RAG system "
            "over OEM espresso machine manuals and spare parts catalogs.\n"
            "Return valid JSON ONLY: {\"manual_query\": \"...\", \"parts_query\": \"...\"}\n"
            "Rules:\n"
            "- Keep each query concise (8 to 15 words of focused keywords; no full sentences or inner quotes).\n"
            f"{omit_rule}"
            "- manual_query: formal OEM manual terms (subsystems, alarms, pressure/temp specs, standby/cleaning/safety).\n"
            "- parts_query: spare-parts catalog assembly names, component names, and any OEM part codes."
        )
        user_prompt = f"Equipment: {model_context}\nTechnician query: {query}"
        parsed = llm.complete_json(system_prompt, user_prompt, temperature=0.1, max_tokens=2048)
        if parsed:
            sub_queries = [query.strip()]
            for key in ("manual_query", "parts_query"):
                val = str(parsed.get(key, "")).strip()
                if val and val not in sub_queries:
                    sub_queries.append(val)
            if len(sub_queries) >= 2:
                return sub_queries[:3]

    return expand_queries_rule_based(query, routing)


class BrewOpsRetriever:
    """Composable RAG retriever supporting Hybrid Search, Multi-Query Expansion, Routing, and Reranking."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or get_qdrant_client(self.settings)
        self.llm = llm or LLMClient(self.settings)

        logger.info("Initializing FastEmbed models (%s, %s, %s)...",
                    self.settings.dense_model, self.settings.sparse_model, self.settings.reranker_model)
        self.dense_embedder = TextEmbedding(model_name=self.settings.dense_model)
        self.sparse_embedder = SparseTextEmbedding(model_name=self.settings.sparse_model)
        self.reranker = TextCrossEncoder(model_name=self.settings.reranker_model)

    def _embed_dense(self, text: str) -> list[float]:
        return next(self.dense_embedder.embed([text])).tolist()

    def _embed_sparse(self, text: str) -> models.SparseVector:
        vec = next(self.sparse_embedder.embed([text]))
        return models.SparseVector(indices=vec.indices.tolist(), values=vec.values.tolist())

    def _build_model_filter(self, model_ids: list[str]) -> models.Filter | None:
        if not model_ids:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="model_id",
                    match=models.MatchAny(any=model_ids),
                )
            ]
        )

    def _search_qdrant(
        self,
        collection: str,
        query_text: str,
        use_hybrid: bool,
        qfilter: models.Filter | None,
        limit: int,
    ) -> list[models.ScoredPoint]:
        dense_vec = self._embed_dense(query_text)
        if not use_hybrid:
            res = self.client.query_points(
                collection_name=collection,
                query=dense_vec,
                using="dense",
                query_filter=qfilter,
                limit=limit,
                with_payload=True,
            )
            return list(res.points)

        sparse_vec = self._embed_sparse(query_text)
        res = self.client.query_points(
            collection_name=collection,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=qfilter,
                    limit=max(limit, 25),
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="bm25",
                    filter=qfilter,
                    limit=max(limit, 25),
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return list(res.points)

    def _capture_single_channel_ranks(
        self,
        collection: str,
        query_text: str,
        qfilter: models.Filter | None,
        limit: int = 25,
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Diagnostic helper for UI Pipeline Inspector showing Dense vs BM25 ranks separately."""
        dense_res = self.client.query_points(
            collection_name=collection,
            query=self._embed_dense(query_text),
            using="dense",
            query_filter=qfilter,
            limit=limit,
            with_payload=False,
        )
        sparse_res = self.client.query_points(
            collection_name=collection,
            query=self._embed_sparse(query_text),
            using="bm25",
            query_filter=qfilter,
            limit=limit,
            with_payload=False,
        )
        dense_ranks = {str(p.id): idx + 1 for idx, p in enumerate(dense_res.points)}
        bm25_ranks = {str(p.id): idx + 1 for idx, p in enumerate(sparse_res.points)}
        return dense_ranks, bm25_ranks

    def _exact_sku_lookup(
        self,
        collection: str,
        skus: list[str],
        qfilter: models.Filter | None,
        limit: int = 8,
    ) -> list[models.Record]:
        if not skus:
            return []
        must_conds: list[models.Condition] = [
            models.FieldCondition(
                key="part_numbers",
                match=models.MatchAny(any=skus),
            )
        ]
        if qfilter and qfilter.must:
            must_conds.extend(qfilter.must)
        records, _ = self.client.scroll(
            collection_name=collection,
            scroll_filter=models.Filter(must=must_conds),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return list(records)

    @staticmethod
    def _point_to_chunk(point_id: Any, payload: dict[str, Any]) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=str(point_id),
            doc_id=payload.get("doc_id", ""),
            doc_title=payload.get("doc_title", ""),
            doc_type=payload.get("doc_type", ""),
            model_id=payload.get("model_id", ""),
            manufacturer=payload.get("manufacturer", ""),
            model_name=payload.get("model_name", ""),
            page_number=int(payload.get("page_number", 0)),
            section_title=payload.get("section_title", ""),
            subsystem=payload.get("subsystem", "general"),
            part_numbers=list(payload.get("part_numbers", [])),
            has_safety_warning=bool(payload.get("has_safety_warning", False)),
            raw_text=payload.get("raw_text", ""),
        )

    def retrieve(
        self,
        query: str,
        config: PipelineConfig | None = None,
        model_override: str | None = None,
    ) -> RetrievalTrace:
        t0 = time.perf_counter()
        cfg = config or ABLATION_PRESETS["v4_full"]
        timings: dict[str, float] = {}

        # Stage 1: Equipment Routing & SKU Detection
        t_stage = time.perf_counter()
        routing = route_query(query, model_override=model_override)
        timings["routing"] = (time.perf_counter() - t_stage) * 1000

        # Early abstention if user asks specifically about an out-of-fleet brand/model
        if cfg.use_routing and routing.out_of_fleet_mention and not routing.detected_skus:
            return RetrievalTrace(
                query=query,
                config_name=cfg.name,
                routing=routing,
                sub_queries=[query],
                candidates_before_rerank=0,
                results=[],
                abstained=True,
                abstention_reason=(
                    f"'{routing.out_of_fleet_mention}' is not in the ingested 8-model OEM corpus. "
                    "Supported models: La Marzocco (Linea Classic S, Linea PB, GS3, Strada S), "
                    "Nuova Simonelli (Appia Life, Aurelia Wave), and Rancilio (Classe 5 USB, Classe 7 USB)."
                ),
                latency_ms=(time.perf_counter() - t0) * 1000,
                stage_timings_ms=timings,
            )

        collection = self.settings.collection_name

        # Stage 2: Multi-Query Expansion
        t_stage = time.perf_counter()
        if cfg.use_multi_query:
            sub_queries = expand_queries(query, routing, self.llm)
        else:
            sub_queries = [query.strip()]
        timings["multi_query"] = (time.perf_counter() - t_stage) * 1000

        # Stage 3: Hybrid Search + Multi-Query RRF + Exact SKU Boost
        t_stage = time.perf_counter()
        if cfg.use_routing and routing.scope == "multi_model":
            # Split searches per target model so neither model starves the other in top-K
            filter_slices = [[m] for m in routing.target_models]
        elif cfg.use_routing and routing.scope == "single_model":
            filter_slices = [routing.target_models]
        else:
            filter_slices = [[]]

        fused_scores: dict[str, float] = {}
        chunks_by_id: dict[str, RetrievedChunk] = {}
        matched_sq_map: dict[str, set[int]] = {}
        exact_sku_ids: set[str] = set()
        rrf_k = 60.0

        for model_slice in filter_slices:
            qfilter = self._build_model_filter(model_slice)

            # Exact OEM part-number safety net (enabled in hybrid modes)
            if cfg.use_hybrid and routing.detected_skus:
                sku_hits = self._exact_sku_lookup(collection, routing.detected_skus, qfilter)
                for rank_idx, rec in enumerate(sku_hits):
                    cid = str(rec.id)
                    if cid not in chunks_by_id:
                        chunks_by_id[cid] = self._point_to_chunk(cid, rec.payload or {})
                    # Strong lexical boost for exact OEM SKU payload match
                    fused_scores[cid] = fused_scores.get(cid, 0.0) + 0.05 / (1.0 + 0.2 * rank_idx)
                    exact_sku_ids.add(cid)

            for sq_idx, sq in enumerate(sub_queries):
                # Anchor original query with higher weight
                weight = 1.5 if sq_idx == 0 else 1.0
                points = self._search_qdrant(
                    collection=collection,
                    query_text=sq,
                    use_hybrid=cfg.use_hybrid,
                    qfilter=qfilter,
                    limit=cfg.candidate_limit,
                )
                for rank_idx, pt in enumerate(points):
                    cid = str(pt.id)
                    payload = pt.payload or {}
                    if cid not in chunks_by_id:
                        chunks_by_id[cid] = self._point_to_chunk(cid, payload)
                    is_boilerplate = bool(payload.get("is_boilerplate", False))
                    bp_factor = 0.65 if is_boilerplate else 1.0
                    fused_scores[cid] = fused_scores.get(cid, 0.0) + (
                        weight * bp_factor / (rrf_k + rank_idx + 1)
                    )
                    matched_sq_map.setdefault(cid, set()).add(sq_idx)

        # Optional per-channel rank capture for interactive Pipeline Inspector UI
        dense_ranks: dict[str, int] = {}
        bm25_ranks: dict[str, int] = {}
        if cfg.capture_channel_ranks and cfg.use_hybrid:
            diag_filter = (
                self._build_model_filter(routing.target_models)
                if cfg.use_routing and routing.target_models
                else None
            )
            dense_ranks, bm25_ranks = self._capture_single_channel_ranks(
                collection, query, diag_filter, limit=25
            )

        ranked_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)
        pool_limit = max(cfg.candidate_limit, cfg.top_k)
        candidates: list[RetrievedChunk] = []
        for idx, cid in enumerate(ranked_ids[:pool_limit], start=1):
            ch = chunks_by_id[cid]
            ch.rrf_score = round(fused_scores[cid], 5)
            ch.pre_rerank_rank = idx
            ch.dense_rank = dense_ranks.get(cid)
            ch.bm25_rank = bm25_ranks.get(cid)
            ch.exact_sku_match = cid in exact_sku_ids
            ch.matched_subqueries = sorted(matched_sq_map.get(cid, set()))
            candidates.append(ch)
        timings["hybrid_search"] = (time.perf_counter() - t_stage) * 1000

        # Stage 4: Cross-Encoder Reranking + Diversity + Abstention Check
        t_stage = time.perf_counter()
        if cfg.use_reranker and candidates:
            rerank_query = query
            if cfg.use_routing and routing.scope == "single_model" and routing.target_models:
                manifest_map = load_manifest().by_id()
                m = manifest_map.get(routing.target_models[0])
                if m:
                    stripped = query
                    for token in sorted([m.manufacturer, m.model_name, *m.aliases], key=len, reverse=True):
                        stripped = re.sub(r"(?i)(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])", " ", stripped)
                    stripped = re.sub(r"\s+", " ", stripped).strip(" ?,.-:")
                    if len(stripped) >= 8:
                        rerank_query = stripped
            docs_for_rerank = [strip_non_english_lines(c.raw_text) for c in candidates]
            raw_scores = list(self.reranker.rerank(rerank_query, docs_for_rerank))
            for ch, score in zip(candidates, raw_scores, strict=True):
                # Give exact SKU matches a strong lift so exact part tables stay on top
                sku_lift = 4.0 if ch.exact_sku_match else 0.0
                ch.rerank_score = round(float(score) + sku_lift, 4)

            candidates.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else -999.0, reverse=True)

        # Apply light page diversity (max 2 chunks from same doc+page) and select top_k
        final_results: list[RetrievedChunk] = []
        page_counts: dict[tuple[str, int], int] = {}
        for ch in candidates:
            key = (ch.doc_id, ch.page_number)
            if page_counts.get(key, 0) >= 2:
                continue
            page_counts[key] = page_counts.get(key, 0) + 1
            ch.post_rerank_rank = len(final_results) + 1
            final_results.append(ch)
            if len(final_results) >= cfg.top_k:
                break
        timings["rerank"] = (time.perf_counter() - t_stage) * 1000

        # Abstention guardrail for fabricated part numbers or low-confidence matches
        abstained = False
        abstention_reason = ""
        if cfg.use_reranker:
            if not final_results:
                abstained = True
                abstention_reason = "No matching passages found in the ingested OEM manuals or parts catalogs."
            elif routing.detected_skus and not any(c.exact_sku_match for c in final_results):
                # Check if any detected SKU appears literally in top results
                sku_present = any(
                    sku.lower() in c.raw_text.lower()
                    for sku in routing.detected_skus
                    for c in final_results
                )
                if not sku_present:
                    abstained = True
                    abstention_reason = (
                        f"OEM part code(s) {', '.join(routing.detected_skus)} were not found in the "
                        "ingested parts catalogs. Refusing to guess a part specification."
                    )
            elif (final_results[0].rerank_score or -999.0) < self.settings.rerank_min_score:
                abstained = True
                abstention_reason = (
                    f"Top cross-encoder relevance score ({final_results[0].rerank_score:.2f}) fell below "
                    f"the safety cutoff ({self.settings.rerank_min_score:.2f}). Insufficient OEM documentation."
                )

        return RetrievalTrace(
            query=query,
            config_name=cfg.name,
            routing=routing,
            sub_queries=sub_queries,
            candidates_before_rerank=len(candidates),
            results=final_results,
            abstained=abstained,
            abstention_reason=abstention_reason,
            latency_ms=(time.perf_counter() - t0) * 1000,
            stage_timings_ms=timings,
        )
