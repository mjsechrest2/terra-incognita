"""
Authoritative Registry Pipeline for Terra Incognita.

Responsibilities:
1. Migrate legacy GeoJSON into the canonical schema (preserving ALL historical
   records without inventing missing values; flagging incomplete entries).
2. Preserve immutable pre-audit snapshots under data/registry/history/.
3. Validate registry against strict schema & scientific integrity rules.
4. Generate ALL public outputs from the single canonical registry:
   - terra_incognita_finds.geojson
   - terra_incognita_finds.kml
   - docs/data/registry.json
   - docs/data/registry.geojson
   - docs/data/registry.kml
   - docs/data/registry.csv
   - docs/data/stats.json
   - data/registry/manifest.json
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from terra_engine.export_gis import export_geojson, export_kml, export_csv

REGISTRY_DIR = os.path.join(REPO_ROOT, "data", "registry")
HISTORY_DIR = os.path.join(REGISTRY_DIR, "history")
REGISTRY_PATH = os.path.join(REGISTRY_DIR, "registry.json")
SCHEMA_PATH = os.path.join(REGISTRY_DIR, "schema.json")
MANIFEST_PATH = os.path.join(REGISTRY_DIR, "manifest.json")
DOCS_DATA_DIR = os.path.join(REPO_ROOT, "docs", "data")

VALID_GRADES = {"A+": 1, "A": 2, "A-": 3, "B+": 4, "B": 5, "B-": 6, "C": 7, "D": 8}
VALID_STATUSES = {
    "MACHINE_DETECTED",
    "AUTOMATED_REVIEWED",
    "HUMAN_REVIEW_PENDING",
    "HUMAN_REVIEWED",
    "INDEPENDENTLY_REVIEWED",
    "FIELD_VERIFIED",
    "DATED_OR_CHARACTERIZED",
    "REJECTED",
    "INCONCLUSIVE",
    "NEGATIVE_CONTROL",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "UNKNOWN"


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def infer_country(region):
    r = (region or "").lower()
    for key, country in [
        ("saudi arabia", "Saudi Arabia"),
        ("harrat", "Saudi Arabia"),
        ("jordan", "Jordan"),
        ("oman", "Oman"),
        ("yemen", "Yemen"),
        ("ethiopia", "Ethiopia"),
        ("afar", "Ethiopia"),
        ("danakil", "Ethiopia"),
        ("eritrea", "Eritrea"),
        ("djibouti", "Djibouti"),
        ("somalia", "Somalia"),
        ("somaliland", "Somalia"),
        ("australia", "Australia"),
        ("nullarbor", "Australia"),
        ("iceland", "Iceland"),
        ("chile", "Chile"),
        ("atacama", "Chile"),
        ("peru", "Peru"),
        ("bolivia", "Bolivia"),
        ("egypt", "Egypt"),
        ("libya", "Libya"),
        ("sudan", "Sudan"),
        ("mauritania", "Mauritania"),
        ("algeria", "Algeria"),
        ("chad", "Chad"),
        ("namibia", "Namibia"),
        ("mexico", "Mexico"),
        ("mongolia", "Mongolia"),
    ]:
        if key in r:
            return country
    return None


def classify_macro_domain(category):
    c = (category or "").lower()
    if any(k in c for k in ("cave", "karst", "sinkhole", "skylight", "lava tube", "lava-tube", "doline", "collapse pit")):
        return "cave_karst"
    if any(k in c for k in ("geolog", "volcanic", "crater", "control", "negative")):
        return "geological"
    return "archaeological"


def build_historical_snapshot_audit():
    """Preserve immutable historical snapshots and audit duplicate v100-v108 blobs."""
    os.makedirs(HISTORY_DIR, exist_ok=True)
    for fname in ("terra_incognita_finds.geojson", "terra_incognita_finds.kml"):
        src = os.path.join(REPO_ROOT, fname)
        dst = os.path.join(HISTORY_DIR, f"pre_audit_{fname}")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    dup_report = []
    sha_map = {}
    for fn in sorted(os.listdir(os.path.join(REPO_ROOT, "data"))):
        if fn.startswith("terra_incognita_finds_v") and fn.endswith(".geojson"):
            p = os.path.join(REPO_ROOT, "data", fn)
            digest = sha256_file(p)
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            sha_map.setdefault(digest, []).append(fn)
            dup_report.append({
                "file": fn,
                "sha256": digest,
                "feature_count": len(data.get("features", [])),
                "collection_name": data.get("name"),
            })

    duplicate_groups = [files for files in sha_map.values() if len(files) > 1]
    audit = {
        "generated_at": now_iso(),
        "note": "Historical archives are preserved untouched for auditability. Identical SHA-256 blobs indicate copied snapshot labels rather than distinct discoveries.",
        "duplicate_geojson_groups": duplicate_groups,
        "snapshots": dup_report,
    }
    with open(os.path.join(HISTORY_DIR, "historical_snapshot_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    return audit


def migrate_from_geojson(geojson_path):
    """Migrate all features from legacy GeoJSON into canonical schema without inventing missing values."""
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    ts = now_iso()
    commit = git_commit_sha()
    records = []

    for feat in gj.get("features", []):
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [None, None])
        lon = float(coords[0]) if coords[0] is not None else float(props.get("lon", props.get("lng")))
        lat = float(coords[1]) if coords[1] is not None else float(props.get("lat"))
        fid = props["id"]
        grade = props.get("grade", "B")
        notes = str(props.get("notes", "") or "").strip()
        category = str(props.get("category", "Unclassified") or "Unclassified")
        region = str(props.get("region", "Unknown") or "Unknown")
        img = props.get("img", "")
        raw_score = props.get("cvScore")
        scale = str(props.get("scale", "") or "")
        batch_id = str(props.get("batch", "UNKNOWN") or "UNKNOWN")

        flags = ["MIGRATED_FROM_LEGACY_GEOJSON"]
        if not notes:
            flags.append("EMPTY_NOTES")
        if raw_score is not None and float(raw_score) > 100.0:
            flags.append("LEGACY_UNBOUNDED_SCORE_GT_100")
        if not img or not os.path.exists(os.path.join(REPO_ROOT, "docs", img)):
            flags.append("MISSING_LOCAL_THUMBNAIL")

        is_control = grade == "D" or "control" in category.lower()
        ver_status = "NEGATIVE_CONTROL" if is_control else "HUMAN_REVIEW_PENDING"

        # Separate observed morphology from interpretation without fabricating measurements
        observed_morphology = (
            notes if notes else f"Legacy record {fid}; morphology text not populated in historical archive."
        )
        interpretation_hypothesis = (
            f"Candidate flagged under historical category '{category}' (unverified by independent field study)."
            if not is_control
            else "Known negative-control site preserved for detector benchmarking."
        )
        alt_explanations = [
            "Natural geological or geomorphological formation (e.g., basalt fracture, erosion, drainage)",
            "Recent or historic pastoral/agricultural modification",
            "Imagery contrast, shadow, or resolution artifact",
        ]

        score_scale = (
            "legacy_uncalibrated_cv_gt100"
            if (raw_score is not None and float(raw_score) > 100.0)
            else ("legacy_cv_0_to_100_uncalibrated" if raw_score is not None else "unavailable")
        )

        record = {
            "id": fid,
            "batch_id": batch_id,
            "name": str(props.get("name", fid)),
            "coordinates": {"lon": round(lon, 6), "lat": round(lat, 6), "crs": "EPSG:4326"},
            "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            "region": region,
            "country": infer_country(region),
            "observed_morphology": observed_morphology,
            "interpretation_hypothesis": interpretation_hypothesis,
            "alternative_explanations": alt_explanations,
            "category": category,
            "detection_algorithm": "legacy_multi_batch_cv_screen",
            "algorithm_version": "historical_pre_v2_audit",
            "raw_detector_score": round(float(raw_score), 2) if raw_score is not None else None,
            "score_scale": score_scale,
            "priority_grade": grade,
            "grade_rank": VALID_GRADES.get(grade, 8),
            "verification_status": ver_status,
            "sensor_evidence": {
                "optical": "ArcGIS World Imagery (historical screening)",
                "dem": "UNAVAILABLE_IN_LEGACY_RECORD",
                "transportation_mask": "UNAVAILABLE_IN_LEGACY_RECORD",
                "sentinel2": "UNAVAILABLE_IN_LEGACY_RECORD",
            },
            "image_refs": [img] if img else [],
            "terrain": {
                "elevation_m": None,
                "slope_deg": None,
                "tpi_m": None,
                "status": "UNAVAILABLE",
            },
            "road_proximity": {
                "status": "UNKNOWN",
                "distance_m": None,
            },
            "source_imagery": str(props.get("source", "ArcGIS World_Imagery z=17")),
            "acquisition_dates": {
                "optical": None,
                "dem": None,
                "sentinel2": None,
            },
            "citations": [],
            "reviewer": {
                "identity": None,
                "review_date": None,
                "review_type": "historical_ai_assisted_triage_unverified",
            },
            "prior_art_review": {
                "status": "UNVERIFIED_HISTORICAL",
                "databases_consulted": [],
                "search_date": None,
                "conclusion": "Formal prior-art search record not archived for legacy entry.",
            },
            "location_sensitivity": "STANDARD_PUBLIC",
            "notes": notes,
            "data_quality_flags": flags,
            "last_modified": ts,
            "legacy_scale": scale,
        }
        records.append(record)

    return {
        "schema_version": "2.0.0",
        "registry_version": "v12.21-canonical-1",
        "generated_at": ts,
        "source_commit": commit,
        "records": records,
    }


def validate_registry(registry, check_images=True):
    """Strict validation rejecting duplicates, invalid coords, bad grades/statuses, broken images."""
    errors = []
    seen_ids = set()
    records = registry.get("records", [])
    if not isinstance(records, list) or not records:
        return ["Registry 'records' must be a non-empty list"]

    id_re = re.compile(r"^TI-[A-Z0-9]+-(?:[0-9]+|CTRL[0-9]*)$")
    for i, r in enumerate(records):
        rid = r.get("id", f"<idx:{i}>")
        if not id_re.match(str(rid)):
            errors.append(f"Invalid ID format: {rid!r}")
        if rid in seen_ids:
            errors.append(f"Duplicate ID: {rid!r}")
        seen_ids.add(rid)

        coords = r.get("coordinates") or {}
        lon, lat = coords.get("lon"), coords.get("lat")
        if lon is None or lat is None or not (-180 <= lon <= 180) or not (-90 <= lat <= 90):
            errors.append(f"{rid}: invalid coordinates lon={lon!r}, lat={lat!r}")
        if coords.get("crs") != "EPSG:4326":
            errors.append(f"{rid}: crs must be EPSG:4326")

        geom = r.get("geometry") or {}
        if geom.get("type") not in ("Point", "Polygon", "MultiPolygon"):
            errors.append(f"{rid}: invalid geometry type {geom.get('type')!r}")
        if geom.get("type") == "Point":
            gc = geom.get("coordinates")
            if not isinstance(gc, list) or len(gc) != 2 or not (-180 <= gc[0] <= 180) or not (-90 <= gc[1] <= 90):
                errors.append(f"{rid}: invalid Point geometry coordinates {gc!r}")

        if r.get("priority_grade") not in VALID_GRADES:
            errors.append(f"{rid}: invalid priority_grade {r.get('priority_grade')!r}")

        if r.get("verification_status") not in VALID_STATUSES:
            errors.append(f"{rid}: unsupported verification_status {r.get('verification_status')!r}")

        if check_images:
            for ref in r.get("image_refs", []):
                if not os.path.exists(os.path.join(REPO_ROOT, "docs", ref)):
                    errors.append(f"{rid}: broken image reference docs/{ref}")

        lm = r.get("last_modified", "")
        try:
            dt.datetime.fromisoformat(str(lm).replace("Z", "+00:00"))
        except Exception:
            errors.append(f"{rid}: invalid ISO timestamp last_modified={lm!r}")

    return errors


def compute_stats(registry):
    """Compute all statistics strictly from the authoritative registry."""
    records = registry["records"]
    grades = Counter(r["priority_grade"] for r in records)
    statuses = Counter(r["verification_status"] for r in records)
    domains = Counter(classify_macro_domain(r["category"]) for r in records)
    countries = Counter((r.get("country") or "Unknown") for r in records)
    quality_flags = Counter(fl for r in records for fl in r.get("data_quality_flags", []))

    total = len(records)
    controls = sum(1 for r in records if r["verification_status"] == "NEGATIVE_CONTROL")
    active = total - controls
    showcase = grades["A+"] + grades["A"] + grades["A-"]
    secondary = grades["B+"] + grades["B"] + grades["B-"]
    human_reviewed = sum(
        1 for r in records
        if r["verification_status"] in ("HUMAN_REVIEWED", "INDEPENDENTLY_REVIEWED", "FIELD_VERIFIED", "DATED_OR_CHARACTERIZED")
    )
    field_verified = sum(
        1 for r in records
        if r["verification_status"] in ("FIELD_VERIFIED", "DATED_OR_CHARACTERIZED")
    )
    sensor_verified = sum(
        1 for r in records
        if r.get("terrain", {}).get("status") == "AVAILABLE"
    )
    pending_review = sum(
        1 for r in records
        if r["verification_status"] in ("MACHINE_DETECTED", "AUTOMATED_REVIEWED", "HUMAN_REVIEW_PENDING")
    )

    # Historical cumulative campaign totals — explicitly marked unverified until ledger reconstructs them
    hist_audited = 3540
    hist_rejected = 3342
    hist_rejection_rate = round(100.0 * hist_rejected / hist_audited, 1)

    return {
        "schema_version": registry["schema_version"],
        "registry_version": registry["registry_version"],
        "generated_at": now_iso(),
        "source_commit": registry["source_commit"],
        "measured_from_registry": {
            "total_registered_entries": total,
            "active_candidates": active,
            "negative_controls": controls,
            "pending_review": pending_review,
            "human_reviewed": human_reviewed,
            "field_verified": field_verified,
            "sensor_verified_dem": sensor_verified,
            "top_showcase_A_plus_to_A_minus": showcase,
            "secondary_B_plus_to_B_minus": secondary,
            "by_grade": {g: grades.get(g, 0) for g in ["A+", "A", "A-", "B+", "B", "B-", "C", "D"]},
            "by_verification_status": dict(sorted(statuses.items())),
            "by_domain": {
                "archaeological": domains.get("archaeological", 0),
                "cave_karst": domains.get("cave_karst", 0),
                "geological": domains.get("geological", 0),
            },
            "by_country": dict(sorted(countries.items())),
            "data_quality_flags": dict(sorted(quality_flags.items())),
        },
        "historical_manually_reported_totals": {
            "status": "HISTORICAL_UNVERIFIED_PENDING_FULL_LEDGER",
            "note": "Reported from prior batch logs (B1-B82). Not yet reconstructed from a single raw tile ledger; do not treat rejection rate as detection accuracy.",
            "sectors_surveyed_reported": 9120,
            "core_fused_tiles_reported": 494360,
            "optical_tiles_reported": 332393,
            "audited_candidates_reported": hist_audited,
            "rejected_candidates_reported": hist_rejected,
            "rejection_rate_pct": hist_rejection_rate,
        },
    }


def generate_all(registry):
    os.makedirs(REGISTRY_DIR, exist_ok=True)
    os.makedirs(DOCS_DATA_DIR, exist_ok=True)

    errors = validate_registry(registry, check_images=True)
    if errors:
        raise ValueError("Registry validation failed:\n" + "\n".join(errors[:20]))

    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)

    stats = compute_stats(registry)
    records = registry["records"]
    m = stats["measured_from_registry"]
    meta_desc = {
        "registry_version": registry["registry_version"],
        "generated_at": stats["generated_at"],
        "source_commit": registry["source_commit"],
        "total_entries": m["total_registered_entries"],
        "active_candidates": m["active_candidates"],
    }
    collection_name = f"Terra Incognita Canonical Registry {registry['registry_version']} ({m['active_candidates']} Active Candidates, {m['negative_controls']} Control)"

    # Authoritative generated outputs
    export_geojson(records, os.path.join(REPO_ROOT, "terra_incognita_finds.geojson"), collection_name, meta_desc)
    export_kml(records, os.path.join(REPO_ROOT, "terra_incognita_finds.kml"), collection_name)
    export_geojson(records, os.path.join(DOCS_DATA_DIR, "registry.geojson"), collection_name, meta_desc)
    export_kml(records, os.path.join(DOCS_DATA_DIR, "registry.kml"), collection_name)
    export_csv(records, os.path.join(DOCS_DATA_DIR, "registry.csv"))

    with open(os.path.join(DOCS_DATA_DIR, "registry.json"), "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)
    with open(os.path.join(DOCS_DATA_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # Manifest with SHA-256 checksums
    tracked_outputs = [
        "data/registry/registry.json",
        "terra_incognita_finds.geojson",
        "terra_incognita_finds.kml",
        "docs/data/registry.json",
        "docs/data/registry.geojson",
        "docs/data/registry.kml",
        "docs/data/registry.csv",
        "docs/data/stats.json",
    ]
    manifest = {
        "registry_version": registry["registry_version"],
        "schema_version": registry["schema_version"],
        "generated_at": stats["generated_at"],
        "source_commit": registry["source_commit"],
        "record_count": m["total_registered_entries"],
        "checksums_sha256": {
            rel: sha256_file(os.path.join(REPO_ROOT, rel)) for rel in tracked_outputs
        },
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return stats, manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--migrate", action="store_true", help="Migrate legacy GeoJSON into canonical registry and generate all outputs.")
    ap.add_argument("--build", action="store_true", help="Validate canonical registry and regenerate all public outputs.")
    ap.add_argument("--validate-only", action="store_true", help="Validate canonical registry and exit non-zero on error.")
    args = ap.parse_args()

    if args.migrate:
        build_historical_snapshot_audit()
        src = os.path.join(HISTORY_DIR, "pre_audit_terra_incognita_finds.geojson")
        registry = migrate_from_geojson(src)
        stats, _ = generate_all(registry)
        print("Migration + build succeeded:", json.dumps(stats["measured_from_registry"], indent=2))
        return

    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    if args.validate_only:
        errors = validate_registry(registry, check_images=True)
        if errors:
            print("VALIDATION FAILED:", *errors[:20], sep="\n  ")
            sys.exit(1)
        print(f"VALIDATION PASSED: {len(registry['records'])} canonical records valid.")
        return

    stats, _ = generate_all(registry)
    print("Build succeeded:", json.dumps(stats["measured_from_registry"], indent=2))


if __name__ == "__main__":
    main()
