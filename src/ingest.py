from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import pymupdf as fitz  # PyMuPDF
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from src.config import DocumentSpec, EquipmentModelSpec, Settings, get_settings, load_manifest
from src.llm import LLMClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Stopwords for distinguishing English vs non-English pages in multilingual OEM manuals
EN_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "not", "use",
    "water", "steam", "boiler", "coffee", "machine", "group", "pressure", "switch",
    "power", "warning", "maintenance", "cleaning", "valve", "filter", "button",
}
NON_EN_WORDS = {
    "der", "die", "das", "und", "nicht", "mit", "für", "bitte", "maschine",
    "pour", "avec", "dans", "les", "des", "une", "pas", "nettoyage", "vapeur",
    "para", "con", "las", "los", "del", "una", "agua", "máquina", "limpieza",
    "della", "delle", "degli", "macchina", "acqua", "vapore", "caldaia", "pulizia",
    "não", "uma", "com", "dos", "limpeza",
}

SUBSYSTEM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "brew_group": (
        "group", "portafilter", "gasket", "diffuser", "shower screen", "dispersion",
        "paddle", "saturated", "brewing", "infusion", "sis", "solenoid", "flowmeter",
    ),
    "steam_boiler": (
        "steam boiler", "safety valve", "vacuum breaker", "anti-vacuum", "antivacuum",
        "autofill", "auto-fill", "level probe", "pressurestat", "steam pressure",
    ),
    "coffee_boiler": (
        "coffee boiler", "brew boiler", "pid", "pt1000", "temperature probe",
        "brew temperature", "xcelsius", "thermal", "heat exchanger",
    ),
    "hydraulics_pump": (
        "pump", "bypass", "expansion valve", "water supply", "inlet", "drain",
        "plumbing", "reservoir", "water tank", "hose", "tube", "fitting", "nipple",
    ),
    "electrical_controls": (
        "fuse", "pcb", "board", "relay", "ssr", "switch", "wiring", "cable",
        "voltage", "rcd", "circuit breaker", "keypad", "display", "led", "sensor",
        "heating element", "heater", "power supply", "alarm", "error", "message",
    ),
    "steam_hot_water": (
        "steam wand", "steam tap", "steam valve", "hot water", "tea", "isteam",
        "easycream", "c-lever", "cool touch", "milk",
    ),
    "maintenance_cleaning": (
        "backflush", "back flush", "cleaning", "detergent", "blind filter",
        "descal", "preventative", "periodic", "daily", "weekly", "monthly",
        "lubricat", "rinse", "flush", "stand-by", "standby",
    ),
    "cabinet_frame": (
        "panel", "frame", "body", "cover", "drip tray", "grille", "foot", "leg",
        "screw", "logo", "trim", "cabinet", "cup warmer",
    ),
}

# Manufacturer-aware OEM part-code patterns
PART_CODE_PATTERNS = [
    # La Marzocco dotted alphanumeric codes: C.1.580.2, H.3.001, T.1.314.DX, F.2.014.01
    re.compile(r"\b[A-Z]\.\d\.\d{3}(?:\.[A-Z0-9]{1,3})?\b"),
    # La Marzocco legacy slash/short codes: L105/B9, L105/A, SA/600K, CL24/2N, UT107
    re.compile(r"\b(?:[A-Z]{1,3}\d{2,4}/[A-Z0-9]{1,4}|UT\d{3}|SA/\d{3}[A-Z]?)\b"),
    # Nuova Simonelli / Rancilio 8-digit SKUs and prefixed kit codes: 03003140, 34200288, KRIC0001, R07300800
    re.compile(r"\b(?:K[A-Z]{2,4}\d{3,4}|R\d{8}|(?:0[0-9]|1[0-9]|3[0-9]|4[0-9]|98)\d{6})\b"),
]

BOILERPLATE_HINTS = (
    "declaration of conformity",
    "ce marking",
    "printed on recycled paper",
    "unpackaging",
    "disposal of the appliance",
    "weee",
    "ec directive",
    "de-commissioning and demolition",
    "authorized representative",
)

SAFETY_HINTS = (
    "warning",
    "caution",
    "danger",
    "hazardous voltage",
    "disconnect from power",
    "disconnect the appliance",
    "scalding",
    "burn",
    "qualified personnel",
    "circuit breaker",
)


@dataclass
class ChunkRecord:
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
    is_boilerplate: bool
    raw_text: str
    context_header: str = ""

    @property
    def contextual_text(self) -> str:
        if not self.context_header:
            return self.raw_text
        return f"{self.context_header}\n\n{self.raw_text}"

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


def extract_part_numbers(text: str) -> list[str]:
    """Extract unique OEM part codes while filtering out dates/years/noise."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern in PART_CODE_PATTERNS:
        for match in pattern.findall(text):
            code = match.strip()
            # Filter out obvious date stamps like 20210508 or 01022023
            if code.isdigit() and (code.startswith(("19", "20")) or len(code) != 8):
                continue
            if code not in seen:
                seen.add(code)
                found.append(code)
    return found


def detect_subsystem(text: str, section_title: str = "") -> str:
    combined = f"{section_title} {text}".lower()
    best_sub = "general"
    best_hits = 0
    for subsystem, keywords in SUBSYSTEM_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in combined)
        if hits > best_hits:
            best_hits = hits
            best_sub = subsystem
    return best_sub


def is_likely_english_page(text: str, doc_type: str) -> bool:
    """Keep all parts-catalog pages (often bilingual EN/IT) and filter pure non-EN manual pages."""
    if doc_type == "parts_catalog":
        return True
    words = re.findall(r"[a-zA-Zà-üÀ-Ü]{2,}", text.lower())
    if len(words) < 35:
        return True
    en_hits = sum(1 for w in words if w in EN_WORDS)
    non_en_hits = sum(1 for w in words if w in NON_EN_WORDS)
    # Keep mixed bilingual pages (e.g. EN + DE/FR on same page) as long as English is present
    if en_hits < 5 and non_en_hits > max(8, en_hits * 2):
        return False
    return True


def clean_page_text(raw: str) -> str:
    # Fix soft hyphens and join words split across line breaks
    text = raw.replace("\u00ad", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse excessive blank lines and trailing spaces
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def detect_page_heading(lines: list[str], doc_type: str, fallback: str) -> str:
    """Heuristically identify the section or assembly heading on a PDF page."""
    for line in lines[:8]:
        s = line.strip()
        if len(s) < 4 or len(s) > 90:
            continue
        lower = s.lower()
        if any(skip in lower for skip in ("la marzocco", "handmade in florence", "page ", "pag.", "rancilio group", "nuova simonelli", "www.")):
            continue
        if doc_type == "parts_catalog":
            if any(
                kw in lower
                for kw in (
                    "assembly", "boiler", "group", "panel", "hydraulic", "electrical",
                    "electric", "steam", "valve", "table ", "tab ", "cabinet", "frame",
                    "pump", "portafilter", "heating", "scales", "wiring", "control",
                    "specifications", "pouring", "flowmeter", "hose", "accessories",
                )
            ):
                return s
        else:
            # Numbered chapter/section or ALL-CAPS heading
            if re.match(r"^(?:chapter\s+)?\d+(?:\.\d+)*[\.\)\s]+[A-Za-z]", s) or (
                s.isupper() and len(s.split()) <= 10 and not s.replace(".", "").isdigit()
            ):
                return s
    return fallback


def split_text_chunks(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split text along line/sentence boundaries with overlap."""
    if len(text) <= max_chars:
        return [text]

    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunk_str = "\n".join(current).strip()
            if chunk_str:
                chunks.append(chunk_str)
            # Carry trailing lines as overlap
            overlap: list[str] = []
            ov_len = 0
            for prev_line in reversed(current):
                if ov_len + len(prev_line) + 1 > overlap_chars:
                    break
                overlap.insert(0, prev_line)
                ov_len += len(prev_line) + 1
            current = overlap
            current_len = ov_len
        current.append(line)
        current_len += line_len

    if current:
        chunk_str = "\n".join(current).strip()
        if chunk_str:
            chunks.append(chunk_str)
    return chunks


def download_pdfs(settings: Settings, models_filter: set[str] | None = None) -> dict[str, Path]:
    """Download all manifest OEM PDFs into data/raw/ if not already present."""
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    downloaded: dict[str, Path] = {}

    headers = {"User-Agent": "Mozilla/5.0 (compatible; BrewOpsRAG/1.0)"}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=60.0) as client:
        for model in manifest.models:
            if models_filter and model.model_id not in models_filter:
                continue
            for doc in model.documents:
                target = settings.raw_dir / f"{doc.doc_id}.pdf"
                if target.exists() and target.stat().st_size > 10_000:
                    with open(target, "rb") as f:
                        if f.read(4) == b"%PDF":
                            downloaded[doc.doc_id] = target
                            continue
                logger.info("Downloading %s -> %s", doc.title, target.name)
                resp = client.get(doc.url)
                resp.raise_for_status()
                if not resp.content.startswith(b"%PDF"):
                    raise ValueError(f"URL did not return a valid PDF: {doc.url}")
                target.write_bytes(resp.content)
                downloaded[doc.doc_id] = target
                logger.info("Saved %s (%.2f MB)", target.name, len(resp.content) / 1e6)

    return downloaded


def parse_and_chunk_document(
    pdf_path: Path,
    model: EquipmentModelSpec,
    doc: DocumentSpec,
    settings: Settings,
) -> list[ChunkRecord]:
    """Parse one OEM PDF via PyMuPDF into structured ChunkRecords."""
    pdf = fitz.open(pdf_path)
    records: list[ChunkRecord] = []
    current_section = "Overview & Specifications"
    skipped_non_en = 0

    for page_idx in range(len(pdf)):
        page_num = page_idx + 1
        raw_page = pdf[page_idx].get_text("text") or ""
        cleaned = clean_page_text(raw_page)
        if len(cleaned) < 40:
            continue
        if not is_likely_english_page(cleaned, doc.doc_type):
            skipped_non_en += 1
            continue

        lines = cleaned.splitlines()
        current_section = detect_page_heading(lines, doc.doc_type, fallback=current_section)

        # Slightly tighter chunks for dense parts-catalog tables
        max_chars = 1350 if doc.doc_type == "parts_catalog" else settings.chunk_max_chars
        overlap = 140 if doc.doc_type == "parts_catalog" else settings.chunk_overlap_chars

        sub_chunks = split_text_chunks(cleaned, max_chars=max_chars, overlap_chars=overlap)
        for sub_idx, text_block in enumerate(sub_chunks):
            if len(text_block.strip()) < 40:
                continue
            part_nums = extract_part_numbers(text_block)
            lower = text_block.lower()
            has_safety = any(h in lower for h in SAFETY_HINTS)
            is_boilerplate = (
                doc.doc_type == "operating_manual"
                and any(h in lower for h in BOILERPLATE_HINTS)
                and len(part_nums) == 0
            )
            subsystem = detect_subsystem(text_block, current_section)

            # Deterministic UUIDv5 so chunk_ids match across naive & contextual collections
            chunk_key = f"{doc.doc_id}:p{page_num}:c{sub_idx}"
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_key))

            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    doc_type=doc.doc_type,
                    model_id=model.model_id,
                    manufacturer=model.manufacturer,
                    model_name=model.model_name,
                    page_number=page_num,
                    section_title=current_section,
                    subsystem=subsystem,
                    part_numbers=part_nums,
                    has_safety_warning=has_safety,
                    is_boilerplate=is_boilerplate,
                    raw_text=text_block,
                )
            )

    pdf.close()
    logger.info(
        "Parsed %-32s | pages=%3d | skipped_non_en=%2d | chunks=%3d | unique_skus=%3d",
        doc.doc_id,
        page_idx + 1 if "page_idx" in locals() else 0,
        skipped_non_en,
        len(records),
        len({sku for r in records for sku in r.part_numbers}),
    )
    return records


def build_template_context_header(chunk: ChunkRecord, model: EquipmentModelSpec) -> str:
    """Deterministic Anthropic-style situating header (zero API cost fallback)."""
    doc_label = "Spare Parts Catalog" if chunk.doc_type == "parts_catalog" else "Operating & Service Manual"
    parts_note = ""
    if chunk.part_numbers:
        sample = ", ".join(chunk.part_numbers[:8])
        parts_note = f" OEM part numbers listed: {sample}."
    safety_note = " Contains technician safety/lockout warnings." if chunk.has_safety_warning else ""
    return (
        f"[Context: {model.manufacturer} {model.model_name} — {doc_label} ({chunk.doc_title}, p. {chunk.page_number}). "
        f"Section: {chunk.section_title} | Subsystem: {chunk.subsystem.replace('_', ' ')}. "
        f"Architecture: {model.architecture}.{parts_note}{safety_note}]"
    )


def enrich_with_contextual_headers(
    chunks: list[ChunkRecord],
    settings: Settings,
    mode: str = "auto",
) -> list[ChunkRecord]:
    """Attach Anthropic-style Contextual Retrieval headers with JSON disk caching.

    mode:
      - "template": fast deterministic situating headers (zero API calls)
      - "llm": use configured LLM (requires LLM_API_KEY)
      - "auto": use LLM when LLM_API_KEY is set, otherwise template
    """
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = settings.context_cache_path
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    manifest_map = load_manifest().by_id()
    llm = LLMClient(settings)
    use_llm = (mode == "llm" or (mode == "auto" and llm.enabled)) and llm.enabled
    effective_mode = "llm" if use_llm else "template"
    logger.info("Contextual Retrieval mode: %s (cache entries: %d)", effective_mode, len(cache))

    cache_dirty = False
    for chunk in chunks:
        digest = hashlib.sha256(
            f"{effective_mode}:{chunk.chunk_id}:{chunk.raw_text}".encode()
        ).hexdigest()[:24]
        if digest in cache:
            chunk.context_header = cache[digest]
            continue

        model = manifest_map[chunk.model_id]
        header: str | None = None
        if use_llm:
            system_prompt = (
                "You create concise Contextual Retrieval headers for commercial espresso equipment documentation. "
                "Return 2 crisp sentences situating the excerpt: exact manufacturer, model, document type, "
                "subsystem/assembly, and any critical part numbers or procedures. Do not add bullet points."
            )
            user_prompt = (
                f"Document: {chunk.doc_title} (page {chunk.page_number})\n"
                f"Equipment: {model.manufacturer} {model.model_name} ({model.architecture})\n"
                f"Section: {chunk.section_title}\n"
                f"Excerpt:\n{chunk.raw_text[:1200]}"
            )
            llm_out = llm.complete(system_prompt, user_prompt, temperature=0.0, max_tokens=140)
            if llm_out:
                header = f"[Context: {llm_out}]"

        if not header:
            header = build_template_context_header(chunk, model)

        chunk.context_header = header
        cache[digest] = header
        cache_dirty = True

    if cache_dirty:
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    return chunks


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    cfg = settings or get_settings()
    if cfg.qdrant_url:
        return QdrantClient(url=cfg.qdrant_url)
    Path(cfg.qdrant_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=cfg.qdrant_path)


def _recreate_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    dense_dim: int,
) -> None:
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(size=dense_dim, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )


def index_chunks_to_qdrant(
    chunks: list[ChunkRecord],
    settings: Settings,
    build_naive_baseline: bool = True,
) -> None:
    """Embed and upsert chunks into local Qdrant (both contextual & naive ablation collections)."""
    logger.info("Loading local FastEmbed ONNX models (%s + %s)...", settings.dense_model, settings.sparse_model)
    dense_embedder = TextEmbedding(model_name=settings.dense_model)
    sparse_embedder = SparseTextEmbedding(model_name=settings.sparse_model)

    # Probe dense vector dimension
    probe_vec = next(dense_embedder.embed(["probe"]))
    dense_dim = len(probe_vec)

    client = get_qdrant_client(settings)

    def _upsert_collection(collection_name: str, texts: list[str]) -> None:
        logger.info("Embedding & indexing %d chunks into '%s'...", len(chunks), collection_name)
        _recreate_hybrid_collection(client, collection_name, dense_dim)

        batch_size = 32
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_texts = texts[start : start + batch_size]

            dense_vecs = list(dense_embedder.embed(batch_texts, batch_size=batch_size))
            sparse_vecs = list(sparse_embedder.embed(batch_texts, batch_size=batch_size))

            points = []
            for chunk, d_vec, s_vec in zip(batch_chunks, dense_vecs, sparse_vecs, strict=True):
                points.append(
                    models.PointStruct(
                        id=chunk.chunk_id,
                        vector={
                            "dense": d_vec.tolist(),
                            "bm25": models.SparseVector(
                                indices=s_vec.indices.tolist(),
                                values=s_vec.values.tolist(),
                            ),
                        },
                        payload=chunk.to_payload(),
                    )
                )
            client.upsert(collection_name=collection_name, points=points)
            if (start + batch_size) % 256 == 0 or start + batch_size >= len(chunks):
                logger.info("  Upserted %d / %d into %s", min(start + batch_size, len(chunks)), len(chunks), collection_name)

    # 1. Contextual collection (Contextual Retrieval headers prepended before Dense & BM25)
    _upsert_collection(settings.collection_contextual, [c.contextual_text for c in chunks])

    # 2. Naive baseline collection (exact same chunk IDs, raw text only, for clean ablation)
    if build_naive_baseline:
        _upsert_collection(settings.collection_naive, [c.raw_text for c in chunks])

    # Persist lightweight corpus stats for UI & API
    stats = {
        "total_chunks": len(chunks),
        "models": {},
    }
    for c in chunks:
        m = stats["models"].setdefault(
            c.model_id,
            {
                "manufacturer": c.manufacturer,
                "model_name": c.model_name,
                "chunks": 0,
                "manual_chunks": 0,
                "parts_chunks": 0,
                "unique_skus": set(),
            },
        )
        m["chunks"] += 1
        if c.doc_type == "parts_catalog":
            m["parts_chunks"] += 1
        else:
            m["manual_chunks"] += 1
        m["unique_skus"].update(c.part_numbers)

    for m in stats["models"].values():
        m["unique_skus"] = len(m["unique_skus"])

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    (settings.processed_dir / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    client.close()
    logger.info("Ingestion complete! Indexed %d chunks across %d models.", len(chunks), len(stats["models"]))


def run_ingestion(
    contextual_mode: str = "auto",
    models_filter: set[str] | None = None,
    build_naive_baseline: bool = True,
) -> list[ChunkRecord]:
    settings = get_settings()
    manifest = load_manifest()
    pdf_paths = download_pdfs(settings, models_filter=models_filter)

    all_chunks: list[ChunkRecord] = []
    for model in manifest.models:
        if models_filter and model.model_id not in models_filter:
            continue
        for doc in model.documents:
            chunks = parse_and_chunk_document(pdf_paths[doc.doc_id], model, doc, settings)
            all_chunks.extend(chunks)

    all_chunks = enrich_with_contextual_headers(all_chunks, settings, mode=contextual_mode)

    # Save parsed chunks summary for fast inspection/debugging
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.processed_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c.to_payload()) + "\n")

    index_chunks_to_qdrant(all_chunks, settings, build_naive_baseline=build_naive_baseline)
    return all_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest OEM espresso manuals & parts catalogs into Qdrant.")
    parser.add_argument(
        "--contextual-mode",
        choices=["auto", "template", "llm"],
        default="auto",
        help="Contextual Retrieval header strategy (default: auto)",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of model_ids to ingest (default: all 8 models)",
    )
    parser.add_argument(
        "--skip-naive",
        action="store_true",
        help="Skip building the naive baseline collection used by eval/evaluate.py",
    )
    args = parser.parse_args()
    models_filter = set(args.models) if args.models else None
    run_ingestion(
        contextual_mode=args.contextual_mode,
        models_filter=models_filter,
        build_naive_baseline=not args.skip_naive,
    )


if __name__ == "__main__":
    main()
