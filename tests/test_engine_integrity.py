"""Regression tests for VLM triage, missing sensors, exporter safety, DB locking, frontier sampling, ledger, and validation."""
import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from terra_engine.vlm_triage import triage_candidate, validate_vlm_response
from terra_engine.export_gis import export_geojson, export_kml, export_csv
from terra_engine.db import SpatialRegistryDB
from terra_engine.frontier_queue import load_scan_state, generate_stratified_sectors, summarize_sampling_balance
from terra_engine.ledger import record_run, summarize_ledger
from terra_engine.validation import compute_binary_metrics, check_spatial_leakage
from terra_engine.fusion_engine_v5 import decode_civ_distance_m, validate_tile_coords, analyze_tile_v5, latlng_to_tile


def test_vlm_missing_api_key_never_accepts():
    with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
        tmp.write(b"\xff\xd8\xff\xe0TESTJPEG")
        tmp.flush()
        res = triage_candidate(tmp.name, {"id": "TI-TEST-001", "score": 95, "slope_deg": 2.0, "elev_m": 100.0}, api_key="")
        assert res["verdict"] == "REVIEW_REQUIRED"
        assert res["vlm_reviewed"] is False
        assert res["api_outcome"] == "MISSING_API_KEY"
        assert "heuristic_assessment" in res


def test_vlm_missing_image_returns_review_required():
    res = triage_candidate("/nonexistent/image.jpg", {"id": "TI-TEST-002", "score": 90}, api_key="dummy-key")
    assert res["verdict"] == "REVIEW_REQUIRED"
    assert res["api_outcome"] == "MISSING_IMAGE"


def test_vlm_schema_validation_rejects_bad_payloads():
    try:
        validate_vlm_response({"verdict": "ACCEPT", "grade": "Z", "category": "Prehistoric Archaeology", "confidence": 0.9, "rationale": "x", "candidate_id": "A", "image_id": "B"})
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    try:
        validate_vlm_response({"verdict": "ACCEPT", "grade": "A", "category": "Prehistoric Archaeology", "confidence": 0.9, "rationale": "x", "candidate_id": "WRONG", "image_id": "B"}, expected_candidate_id="A")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_missing_civ_mask_never_returns_9999():
    grid, status = decode_civ_distance_m(None, 25.0)
    assert grid is None
    assert status == "TILE_UNAVAILABLE"

    # Transparent 256x256 RGBA PNG = no mapped features (NOT 9999m wilderness proof)
    empty_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", empty_rgba)
    assert ok
    grid2, status2 = decode_civ_distance_m(buf.tobytes(), 25.0)
    assert grid2 is None
    assert status2 == "NO_MAPPED_FEATURES"


def test_missing_dem_returns_none_not_zero():
    img = np.full((256, 256, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    tx, ty = latlng_to_tile(25.0, 40.0, 17)
    res = analyze_tile_v5(("test_sec", "cave", 17, tx, ty, buf.tobytes(), None, None, 14))
    assert res["elev_m"] is None
    assert res["slope_deg"] is None
    assert res["tpi_m"] is None
    assert res["dem_status"] == "UNAVAILABLE"
    assert res["civ_dist_m"] is None
    assert res["civ_status"] == "TILE_UNAVAILABLE"
    assert res["hit"] is None  # Cave detector must NOT fire without DEM


def test_tile_coordinate_bounds_validation():
    assert validate_tile_coords(17, 0, 0) is True
    assert validate_tile_coords(2, 4, 0) is False
    assert validate_tile_coords(-1, 0, 0) is False


def test_exporter_escapes_cdata_and_supports_canonical_schema():
    sample = [{
        "id": "TI-TEST-001",
        "batch_id": "TEST",
        "name": "Test & Site ]]> Injection",
        "priority_grade": "A",
        "category": "Ring Cairn",
        "region": "Saudi Arabia",
        "coordinates": {"lon": 40.123456, "lat": 25.654321, "crs": "EPSG:4326"},
        "verification_status": "HUMAN_REVIEW_PENDING",
        "notes": "Contains ]]> sequence and <tag> & quote",
        "data_quality_flags": ["TEST_FLAG"],
    }]
    with tempfile.TemporaryDirectory() as td:
        gj_p = os.path.join(td, "out.geojson")
        kml_p = os.path.join(td, "out.kml")
        csv_p = os.path.join(td, "out.csv")
        export_geojson(sample, gj_p)
        export_kml(sample, kml_p)
        export_csv(sample, csv_p)
        ET.parse(kml_p)  # Must parse cleanly as valid XML
        gj = json.load(open(gj_p, encoding="utf-8"))
        assert gj["features"][0]["geometry"]["coordinates"] == [40.123456, 25.654321]
        assert os.path.getsize(csv_p) > 0


def test_db_failed_tiles_are_retryable_and_review_history_works():
    with tempfile.TemporaryDirectory() as td:
        db = SpatialRegistryDB(os.path.join(td, "state.db"))
        try:
            db.mark_tiles([("arcgis", 17, 1, 2, "v1", "S1", "FAILED", None, "timeout")])
            assert (17, 1, 2) in db.filter_unscanned([(17, 1, 2)], source="arcgis", dataset_version="v1")
            db.mark_tiles([("arcgis", 17, 1, 2, "v1", "S1", "SUCCESS", "abc123", None)])
            assert (17, 1, 2) not in db.filter_unscanned([(17, 1, 2)], source="arcgis", dataset_version="v1")
            db.upsert_candidate("TI-DB-001", "B1", "S1", "Sec1", "arch", 25.0, 40.0)
            db.add_review("TI-DB-001", "reviewer_1", "HUMAN_REVIEWED", "Checked optical")
            assert db.stats()["reviews_in_db"] == 1
            assert db.integrity_check() == ["ok"]
        finally:
            db.close()


def test_frontier_queue_rejects_malformed_state_and_balances_sampling():
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        tf.write("{not valid json")
        bad_path = tf.name
    try:
        try:
            load_scan_state(bad_path)
            assert False, "Should raise ValueError on malformed state"
        except ValueError:
            pass
    finally:
        os.unlink(bad_path)

    sectors = generate_stratified_sectors(seed=123, per_stratum=2)
    bal = summarize_sampling_balance(sectors)
    assert bal["independent_or_control_pct"] == 100.0


def test_ledger_deduplicates_tiles_and_validation_metrics():
    with tempfile.TemporaryDirectory() as td:
        lp = os.path.join(td, "ledger.jsonl")
        record_run(lp, {"run_id": "r1", "sector_ids": ["S1"], "successful_tile_keys": [["arcgis", 17, 1, 1, "v1"]], "failed_tiles": 1})
        record_run(lp, {"run_id": "r2", "sector_ids": ["S1", "S2"], "successful_tile_keys": [["arcgis", 17, 1, 1, "v1"], ["arcgis", 17, 1, 2, "v1"]], "failed_tiles": 0})
        s = summarize_ledger(lp)
        assert s["unique_tiles_succeeded"] == 2
        assert s["unique_sectors"] == 2
        assert s["failed_tile_attempts"] == 1

    m = compute_binary_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert m["precision"] == 0.5
    assert m["recall_sensitivity"] == 0.5
    leaks = check_spatial_leakage([{"id": "t1", "lat": 25.0, "lon": 40.0}], [{"id": "e1", "lat": 25.001, "lon": 40.001}], min_separation_km=5.0)
    assert len(leaks) == 1
