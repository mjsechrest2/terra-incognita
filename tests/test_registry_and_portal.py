"""Regression tests for canonical registry schema, ID consistency, and statistics."""
import csv
import json
import os
import xml.etree.ElementTree as ET
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from scripts.registry_pipeline import validate_registry


def _load_json(rel):
    with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def test_registry_passes_strict_validation():
    reg = _load_json("data/registry/registry.json")
    errors = validate_registry(reg, check_images=True)
    assert errors == [], f"Registry validation errors: {errors[:5]}"


def test_all_published_files_have_identical_ids():
    reg = _load_json("data/registry/registry.json")
    reg_ids = [r["id"] for r in reg["records"]]
    assert len(reg_ids) == len(set(reg_ids)), "Duplicate IDs in canonical registry"

    gj_root = _load_json("terra_incognita_finds.geojson")
    gj_root_ids = [f["properties"]["id"] for f in gj_root["features"]]
    assert set(gj_root_ids) == set(reg_ids)

    gj_docs = _load_json("docs/data/registry.geojson")
    gj_docs_ids = [f["properties"]["id"] for f in gj_docs["features"]]
    assert set(gj_docs_ids) == set(reg_ids)

    with open(os.path.join(REPO_ROOT, "docs/data/registry.csv"), "r", encoding="utf-8") as f:
        csv_ids = [row["id"] for row in csv.DictReader(f)]
    assert set(csv_ids) == set(reg_ids)

    tree = ET.parse(os.path.join(REPO_ROOT, "terra_incognita_finds.kml"))
    ns = {"k": "http://www.opengis.net/kml/2.2"}
    pms = tree.findall(".//k:Placemark", ns)
    kml_ids = [pm.attrib["id"] for pm in pms]
    assert set(kml_ids) == set(reg_ids)


def test_stats_counts_and_rates_mathematically_consistent():
    reg = _load_json("data/registry/registry.json")
    stats = _load_json("docs/data/stats.json")
    m = stats["measured_from_registry"]
    assert m["total_registered_entries"] == len(reg["records"])
    assert sum(m["by_grade"].values()) == m["total_registered_entries"]
    assert m["active_candidates"] + m["negative_controls"] == m["total_registered_entries"]
    assert m["human_reviewed"] == 0
    assert m["field_verified"] == 0
    hist = stats["historical_manually_reported_totals"]
    assert 0.0 <= hist["rejection_rate_pct"] <= 100.0
    assert hist["status"] == "HISTORICAL_UNVERIFIED_PENDING_FULL_LEDGER"


def test_historical_snapshot_preserved():
    assert os.path.exists(os.path.join(REPO_ROOT, "data/registry/history/pre_audit_terra_incognita_finds.geojson"))
    assert os.path.exists(os.path.join(REPO_ROOT, "data/registry/history/pre_audit_terra_incognita_finds.kml"))
    audit = _load_json("data/registry/history/historical_snapshot_audit.json")
    assert len(audit["duplicate_geojson_groups"]) >= 1


def test_website_loads_canonical_registry_dynamically():
    with open(os.path.join(REPO_ROOT, "docs/index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    assert "fetch('data/registry.json'" in html
    assert "fetch('data/stats.json'" in html
    assert "const AI_DETECTIONS = [{" not in html
    assert "All Registry Entries (96)" not in html
    assert "All Graded (69)" not in html


def test_pages_workflow_has_no_competing_broken_deploy():
    with open(os.path.join(REPO_ROOT, ".github/workflows/orbital_fusion_sweep.yml"), "r", encoding="utf-8") as f:
        sweep = f.read()
    assert "cp index.html _site/index.html" not in sweep
    assert "actions/deploy-pages" not in sweep
    assert "imgs[0]" not in sweep
