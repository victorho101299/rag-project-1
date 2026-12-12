from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from src.llm import LLMClient
from src.retriever import RetrievalTrace, RetrievedChunk


@dataclass
class Citation:
    doc_title: str
    model_name: str
    manufacturer: str
    page_number: int
    section_title: str
    doc_type: str
    part_numbers: list[str]
    excerpt: str


@dataclass
class AnswerResponse:
    answer: str
    mode: str  # "llm" | "extractive" | "abstained"
    citations: list[Citation]
    safety_warning: bool
    trace: RetrievalTrace

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "mode": self.mode,
            "safety_warning": self.safety_warning,
            "citations": [asdict(c) for c in self.citations],
            "trace": self.trace.to_dict(),
        }


SYSTEM_PROMPT = """You are BrewOps Copilot, a senior commercial espresso equipment field technician assistant.
Answer strictly from the provided OEM service manual and spare parts catalog excerpts.

Rules:
1. Ground EVERY technical specification, procedure, and OEM part number in the retrieved sources and cite inline as [Model — Doc Type, p. X].
2. NEVER invent or guess an OEM part number, voltage, pressure, or torque spec that is not explicitly in the sources.
3. If the excerpts include electrical/boiler/pressurized steam safety warnings relevant to the repair, place a concise **Safety First** callout at the top.
4. Keep troubleshooting steps clear, numbered, and actionable.
5. When OEM part numbers are relevant, include a clean Markdown table: `| OEM Part Code | Component / Notes | Model | Source |`.
6. If the retrieved excerpts do not fully answer part of the question, explicitly state what is missing.
"""


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(
            doc_title=c.doc_title,
            model_name=c.model_name,
            manufacturer=c.manufacturer,
            page_number=c.page_number,
            section_title=c.section_title,
            doc_type=c.doc_type,
            part_numbers=c.part_numbers[:10],
            excerpt=c.raw_text[:400],
        )
        for c in chunks
    ]


def _extract_part_rows(chunks: list[RetrievedChunk], detected_skus: list[str]) -> list[tuple[str, str, str, str]]:
    """Extract clean (part_code, description, model, source) rows for extractive mode."""
    rows: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    target_set = {s.upper() for s in detected_skus}

    for c in chunks:
        if not c.part_numbers:
            continue
        lines = c.raw_text.splitlines()
        prioritized = [s for s in c.part_numbers if s.upper() in target_set] + [
            s for s in c.part_numbers if s.upper() not in target_set
        ]
        for sku in prioritized[:5]:
            key = (sku, c.model_name)
            if key in seen:
                continue
            desc = ""
            for idx, line in enumerate(lines):
                if sku in line:
                    # Grab same line and optionally next line if catalog wraps description
                    snippet = line.replace(sku, "").strip(" -|:\t~")
                    if len(re.sub(r"[^A-Za-z0-9]", "", snippet)) < 4 and idx + 1 < len(lines):
                        snippet = lines[idx + 1].strip(" -|:\t~")
                    if len(re.sub(r"[^A-Za-z0-9]", "", snippet)) < 4:
                        snippet = c.section_title
                    desc = re.sub(r"\s+", " ", snippet)[:90]
                    break
            if not desc:
                desc = c.section_title
            rows.append((sku, desc, f"{c.manufacturer} {c.model_name}", f"p. {c.page_number}"))
            seen.add(key)
            if len(rows) >= 8:
                return rows
    return rows


def _extractive_fallback(query: str, trace: RetrievalTrace) -> str:
    """Clean, structured grounded response when LLM_API_KEY is not configured."""
    chunks = trace.results
    has_safety = any(c.has_safety_warning for c in chunks)
    lines: list[str] = []

    if has_safety:
        lines.append(
            "> **Safety Notice**: Referenced OEM manual sections contain high-voltage or high-temperature "
            "boiler warnings. Disconnect electrical power and relieve boiler pressure before servicing."
        )
        lines.append("")

    models_hit = sorted({f"{c.manufacturer} {c.model_name}" for c in chunks})
    lines.append(f"### Grounded OEM Findings ({', '.join(models_hit)})")
    lines.append("")

    for idx, c in enumerate(chunks[:4], start=1):
        doc_tag = "Parts Catalog" if c.doc_type == "parts_catalog" else "Operating Manual"
        score_str = f"rerank `{c.rerank_score:.2f}`" if c.rerank_score is not None else f"RRF `{c.rrf_score:.4f}`"
        excerpt = re.sub(r"\s+", " ", c.raw_text).strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rsplit(" ", 1)[0] + "..."
        lines.append(
            f"**{idx}. {c.manufacturer} {c.model_name} — {c.section_title}** "
            f"`[{doc_tag}, p. {c.page_number}]` *({score_str})*"
        )
        lines.append(f"> {excerpt}")
        lines.append("")

    part_rows = _extract_part_rows(chunks, trace.routing.detected_skus)
    if part_rows:
        lines.append("### Referenced OEM Part Numbers")
        lines.append("")
        lines.append("| OEM Part Code | Component / Excerpt | Model | Page |")
        lines.append("|---|---|---|---|")
        for sku, desc, model, pg in part_rows:
            safe_desc = desc.replace("|", "/")
            lines.append(f"| `{sku}` | {safe_desc} | {model} | {pg} |")
        lines.append("")

    lines.append(
        "*Running in local extractive synthesis mode (no `LLM_API_KEY` set). "
        "Add an OpenAI, Gemini, or OpenRouter key in `.env` for full conversational diagnostic synthesis.*"
    )
    return "\n".join(lines)


def generate_answer(query: str, trace: RetrievalTrace, llm: LLMClient) -> AnswerResponse:
    """Generate a grounded troubleshooting answer from a RetrievalTrace."""
    if trace.abstained or not trace.results:
        reason = trace.abstention_reason or "Insufficient OEM documentation found for this request."
        answer = (
            f"### Insufficient OEM Documentation\n\n"
            f"{reason}\n\n"
            "Please verify the equipment model or OEM part number against the 8 indexed commercial models."
        )
        return AnswerResponse(
            answer=answer,
            mode="abstained",
            citations=[],
            safety_warning=False,
            trace=trace,
        )

    citations = _build_citations(trace.results)
    has_safety = any(c.has_safety_warning for c in trace.results)

    if llm.enabled:
        context_blocks: list[str] = []
        for idx, c in enumerate(trace.results, start=1):
            doc_tag = "Parts Catalog" if c.doc_type == "parts_catalog" else "Manual"
            header = f"--- Source {idx}: [{c.manufacturer} {c.model_name} — {doc_tag}, p. {c.page_number}] ({c.section_title}) ---"
            body = f"{c.context_header}\n{c.raw_text}" if c.context_header else c.raw_text
            context_blocks.append(f"{header}\n{body}")

        user_prompt = (
            f"Technician Question: {query}\n\n"
            f"Retrieved OEM Excerpts:\n\n" + "\n\n".join(context_blocks)
        )
        llm_answer = llm.complete(SYSTEM_PROMPT, user_prompt, temperature=0.1, max_tokens=950)
        if llm_answer:
            return AnswerResponse(
                answer=llm_answer,
                mode="llm",
                citations=citations,
                safety_warning=has_safety,
                trace=trace,
            )

    return AnswerResponse(
        answer=_extractive_fallback(query, trace),
        mode="extractive",
        citations=citations,
        safety_warning=has_safety,
        trace=trace,
    )
