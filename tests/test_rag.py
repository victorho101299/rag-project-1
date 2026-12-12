from __future__ import annotations

from fastapi.testclient import TestClient

from eval.evaluate import compute_metrics_for_case
from src.config import get_settings, load_manifest
from src.ingest import (
    detect_subsystem,
    extract_part_numbers,
    is_likely_english_page,
    split_text_chunks,
)
from src.retriever import RetrievedChunk, expand_queries_rule_based, route_query


def test_manifest_has_eight_models_and_sixteen_docs() -> None:
    manifest = load_manifest()
    assert len(manifest.models) == 8
    total_docs = sum(len(m.documents) for m in manifest.models)
    assert total_docs == 16
    manufacturers = {m.manufacturer for m in manifest.models}
    assert manufacturers == {"La Marzocco", "Nuova Simonelli", "Rancilio"}


def test_extract_part_numbers_multi_oem() -> None:
    sample = (
        "Replace gasket H.3.001 or L105/B9, switch panel C.1.580.2, wrench UT107, "
        "Simonelli part 03003140 / KRIC0001, Rancilio sensor 34200288. Date: 20210508."
    )
    skus = extract_part_numbers(sample)
    for expected in ("H.3.001", "L105/B9", "C.1.580.2", "UT107", "03003140", "KRIC0001", "34200288"):
        assert expected in skus
    assert "20210508" not in skus


def test_english_page_filter() -> None:
    en_text = (
        "WARNING: Disconnect the espresso machine from the power supply before cleaning "
        "or performing maintenance on the steam boiler, coffee boiler, and group pressure valve. "
        "Turn the main switch to OFF and close the water supply tap before servicing the machine."
    )
    it_text = (
        "ATTENZIONE: Prima di effettuare qualsiasi operazione di manutenzione della macchina "
        "per caffè espresso, spegnere l'interruttore della caldaia vapore e chiudere il rubinetto "
        "dell'acqua. La pulizia della macchina deve essere eseguita non con getti d'acqua ma con panno."
    )
    mixed_text = (
        "Taste D der linken Brühgruppe drücken um Maschine in Standby zu schalten. "
        "Hold button D of the left group for 5 sec to switch the coffee machine to stand-by "
        "and press any button to wake the machine with water and steam ready."
    )
    assert is_likely_english_page(en_text, "operating_manual") is True
    assert is_likely_english_page(it_text, "operating_manual") is False
    assert is_likely_english_page(mixed_text, "operating_manual") is True
    # Parts catalogs are always kept even when bilingual EN/IT
    assert is_likely_english_page(it_text, "parts_catalog") is True


def test_chunk_splitting_and_subsystem_detection() -> None:
    text = "\n".join([f"Line {i}: Inspect boiler pressure gauge and autofill probe." for i in range(40)])
    chunks = split_text_chunks(text, max_chars=400, overlap_chars=80)
    assert len(chunks) >= 3
    assert all(len(c) <= 450 for c in chunks)
    assert detect_subsystem("Check steam boiler level probe and safety valve") == "steam_boiler"
    assert detect_subsystem("Replace fuse F1 2A 250V on main power circuit breaker") == "electrical_controls"


def test_equipment_router_scopes() -> None:
    r1 = route_query("What is La Marzocco Linea Classic S part C.1.580.2?")
    assert r1.scope == "single_model"
    assert r1.target_models == ["lm_linea_classic_s"]
    assert "C.1.580.2" in r1.detected_skus

    r2 = route_query("Compare boiler pressure between Linea PB and Appia Life")
    assert r2.scope == "multi_model"
    assert set(r2.target_models) == {"lm_linea_pb", "ns_appia_life"}

    r3 = route_query("What gasket fits a Slayer Steam EP?")
    assert r3.out_of_fleet_mention == "Slayer"

    r4 = route_query("How do I backflush?", model_override="rancilio_classe_7")
    assert r4.scope == "single_model"
    assert r4.target_models == ["rancilio_classe_7"]
    assert r4.override_applied is True


def test_rule_based_multi_query_expansion() -> None:
    routing = route_query("My Linea PB group is leaking water from the portafilter")
    sub_qs = expand_queries_rule_based("My Linea PB group is leaking water from the portafilter", routing)
    assert len(sub_qs) == 3
    assert sub_qs[0] == "My Linea PB group is leaking water from the portafilter"
    assert any("gasket" in q.lower() for q in sub_qs[1:])


def test_eval_metrics_calculation() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="1", doc_id="lm_linea_classic_s_parts", doc_title="Linea S Parts",
            doc_type="parts_catalog", model_id="lm_linea_classic_s", manufacturer="La Marzocco",
            model_name="Linea Classic S", page_number=4, section_title="Panel",
            subsystem="cabinet_frame", part_numbers=["C.1.580.2"], has_safety_warning=False,
            raw_text="C.1.580.2 PANEL MAIN SWITCH LINEA S 2GR",
        ),
        RetrievedChunk(
            chunk_id="2", doc_id="lm_linea_pb_parts", doc_title="Linea PB Parts",
            doc_type="parts_catalog", model_id="lm_linea_pb", manufacturer="La Marzocco",
            model_name="Linea PB", page_number=5, section_title="Panel",
            subsystem="cabinet_frame", part_numbers=["C.1.218.2"], has_safety_warning=False,
            raw_text="C.1.218.2 PANEL SWITCH LINEA PB",
        ),
    ]
    case = {
        "expected_models": ["lm_linea_pb"],
        "expected_doc_ids": ["lm_linea_pb_parts"],
        "expected_keywords": ["C.1.218.2"],
        "expect_abstention": False,
    }
    m = compute_metrics_for_case(chunks, abstained=False, case=case)
    assert m["hit_at_5"] == 1.0
    assert m["rr_at_5"] == 0.5
    assert m["wrong_model_ratio"] == 0.5

    oos_case = {"expect_abstention": True}
    m_oos = compute_metrics_for_case([], abstained=True, case=oos_case)
    assert m_oos["abstention_correct"] is True


def test_llm_extract_json_object() -> None:
    from src.llm import LLMClient

    assert LLMClient._extract_json_object('{"manual_query": "a", "parts_query": "b"}') == {
        "manual_query": "a",
        "parts_query": "b",
    }
    messy = (
        "<think>Thinking about espresso valves...</think>\n"
        'Here is the JSON:\n```json\n{"manual_query": "steam boiler", "parts_query": "safety valve"}\n```'
    )
    assert LLMClient._extract_json_object(messy) == {
        "manual_query": "steam boiler",
        "parts_query": "safety valve",
    }
    prose = 'Sure! {"manual_query": "fuse rating", "parts_query": "F1 2A"} Hope this helps.'
    assert LLMClient._extract_json_object(prose) == {
        "manual_query": "fuse rating",
        "parts_query": "F1 2A",
    }
    assert LLMClient._extract_json_object("not json at all") is None


def test_strip_non_english_lines_for_reranking() -> None:
    from src.retriever import strip_non_english_lines

    trilingual = (
        "Taste D der linken Brühgruppe für ca. 5 Sek. drücken um Maschine in Standby zu schalten.\n"
        "Tenir poussé le bouton D du groupe a gauche pour mettre la machine en Stand By.\n"
        "Hold button D of the left group for 5 sec. to switch machine to stand-by. Wake up machine by pressing any button."
    )
    cleaned = strip_non_english_lines(trilingual)
    assert "Hold button D of the left group" in cleaned
    assert "Taste D der linken" not in cleaned
    assert "Tenir poussé le bouton" not in cleaned


def test_fastapi_endpoints_smoke() -> None:
    settings = get_settings()
    if not (settings.processed_dir / "corpus_stats.json").exists():
        return  # Skip live Qdrant test if corpus has not been indexed yet

    from src.api import app

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_models = client.get("/models")
        assert r_models.status_code == 200
        assert r_models.json()["total_models"] == 8

        r_ask = client.post(
            "/ask",
            json={
                "query": "What is La Marzocco Linea Classic S part number C.1.580.2?",
                "preset": "v4_full",
            },
        )
        assert r_ask.status_code == 200
        body = r_ask.json()
        assert body["mode"] in ("llm", "extractive")
        assert len(body["citations"]) > 0
        assert len(body["trace"]["sub_queries"]) == 3
