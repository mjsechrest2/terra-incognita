import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b21a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

REJECTIONS = {
    "C01": ("Modern Vehicle Tracks", "Straight NNE-SSW and crisscrossing modern off-road vehicle tire tracks over natural basalt/silt desert pavement."),
    "C02": ("Modern Vehicle Track & Natural Mottling", "Modern E-W dirt vehicle track bisecting natural silt/basalt desert pavement and sparse scrub mottling."),
    "C03": ("Natural Basalt-Silt Mottling", "Natural dark basaltic desert pavement and light silt mottling with faint modern tracks and a minor marginal corral."),
    "C04": ("Natural Wadi Channel & Modern Tracks", "Natural incised wadi channel with scrub vegetation flanked by parallel modern vehicle tracks."),
    "C05": ("Natural Desert Scrub & Aeolian Mottling", "Natural aeolian silt ripples and desert scrub vegetation mottling with a faint northern track."),
    "C06": ("Natural Wadi Drainage & Scrub", "Natural dendritic wadi drainage channel (TPI -3.22 m) lined with sparse desert scrub."),
    "C07": ("Modern Vehicle Tracks", "Crisscrossing NNW-SSE and E-W modern vehicle tracks over natural desert pavement."),
    "C08": ("Natural Wadi Drainage & Modern Tracks", "Natural wadi drainage channels with scrub vegetation and SW-NE/E-W modern dirt vehicle tracks."),
    "C09": ("Natural Braided Wadi Channels & Scrub", "Natural braided desert wadi channels and sparse scrub vegetation."),
    "C10": ("Natural Wadi Channel & Scrub", "Natural sinuous wadi channel with desert scrub along the southern bank and natural silt slope."),
    "C11": ("Modern Tracks & Graded Surface", "Modern diagonal vehicle tracks/roads and parallel graded/furrowed surface lines."),
    "C12": ("Natural Wadi Rills & Scrub", "Natural incised wadi drainage rills and sparse desert scrub on gentle slope (TPI -2.46 m)."),
}

rejected = []
for c in s2["candidates"]:
    cid = c["cid"]
    cat, reason = REJECTIONS[cid]
    rejected.append({
        "candidate_id": cid,
        "sector_id": c["sector_id"],
        "region": c["region"],
        "lat": c["lat"],
        "lng": c["lng"],
        "elev_m": c["elev_m"],
        "slope_deg": c["slope_deg"],
        "tpi_m": c["tpi_m"],
        "wild_km": c["wild_km"],
        "wild_str": c["wild_str"],
        "s2_mean": c["s2_mean"],
        "detector_score": c["score"],
        "grade": "D",
        "status": "REJECTED",
        "rejection_category": cat,
        "rejection_reason": reason,
        "audit_png": c["audit_png"],
        "z18_png": c["z18_png"],
    })

results = {
    "batch": "21A",
    "scout": "Terra Incognita Scout 21A",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Northern Harrat al-Sham (lat 32.85-33.65, lng 37.30-38.80)",
        "Palmyra-Saba Biyar Basalt Corridors (lat 33.40-34.30, lng 37.40-38.90)"
    ],
    "exclusions_avoided": ["17D (32.957, 37.163)", "19A (32.05-32.85, 37.80-39.20)", "20A (all 20 sectors)"],
    "counts": {
        "sectors": len(s1["sector_scores"]),
        "optical_z17_clean": s1["optical_clean"],
        "optical_z17_clouds_filtered": s1["optical_clouds"],
        "dem_z14": s2["counts"]["dem_tiles"],
        "civmask_z14": s2["counts"]["civmask_tiles"],
        "sentinel2_z13": s2["counts"]["s2_tiles"],
        "z18_tiles": s2["counts"]["z18_tiles"],
        "total_fused": s2["counts"]["total_fused"],
        "audited_count": len(rejected),
        "z18_zoom_count": s2["counts"]["z18_zoom_count"],
        "retained_count": 0,
        "rejected_count": len(rejected),
    },
    "audited_count": len(rejected),
    "sectors": s1["sector_scores"],
    "retained_finds": [],
    "rejected_candidates": rejected,
}

out_path = os.path.join(BASE_DIR, "results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print("Saved", out_path)
