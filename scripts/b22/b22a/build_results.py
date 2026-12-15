import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b22a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

REJECTIONS = {
    "C01": ("Modern Military/Industrial Facility & Tracks", "Modern arched concrete bunker/industrial structure with paved apron, graded earthen berm, access road, and surrounding vehicle tracks."),
    "C02": ("Natural Basalt-Silt Mottling & Modern Tracks", "Natural basaltic desert pavement and pale silt mottling traversed by multiple parallel curving modern off-road vehicle tracks."),
    "C03": ("Modern Vehicle Tracks & Natural Mottling", "Crisscrossing N-S and NW-SE modern off-road vehicle tracks over natural basalt/silt desert pavement and sparse wadi scrub."),
    "C04": ("Natural Basalt-Silt Mottling & Scrub", "Natural desert silt and dark basaltic pavement mottling with sparse wadi scrub; no anthropogenic stone walls or prehistoric geometry."),
    "C05": ("Modern Vehicle Tracks & Natural Mottling", "Prominent intersecting modern dirt tracks/roads crossing natural desert scrub and silt/basalt pavement mottling."),
    "C06": ("Natural Wadi Channel & Scrub", "Deeply incised natural wadi channel and bank (TPI -2.91 m) lined with dense dark desert scrub and a faint marginal track."),
    "C07": ("Natural Wadi Channels & Scrub", "Parallel natural wadi drainage channels with dark desert scrub vegetation and faint off-road vehicle tracks."),
    "C08": ("Modern Vehicle Tracks & Natural Mottling", "Crisscrossing modern off-road vehicle tire tracks over natural basalt-silt desert pavement mottling."),
    "C09": ("Modern Tracks & Natural Wadi Scrub", "Straight diagonal modern dirt roads/tracks intersecting natural linear wadi drainage lines and sparse scrub."),
    "C10": ("Natural Basalt-Silt Mottling & Tracks", "Natural pale silt pans/playas surrounded by dark basaltic desert pavement mottling, with modern vehicle tracks along the northern margin."),
    "C11": ("Modern Earthworks, Road & Vehicle Tracks", "Modern excavated trenches/berms and curved vehicle loop tracks adjacent to a mapped CivMask road (wild_km=0.23 km)."),
    "C12": ("Modern Vehicle Track & Natural Mottling", "Straight NW-SE modern dirt vehicle track bisecting natural basalt-silt desert pavement mottling."),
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
    "batch": "22A",
    "scout": "Terra Incognita Scout 22A",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Jordan/Saudi/Iraq Tri-Border Eastern Harrat al-Sham & Ruwayshid Basalt Margins (lat 32.30-33.20, lng 38.40-39.80)"
    ],
    "exclusions_avoided": [
        "18A (31.35-31.98, 37.38-38.35)",
        "19A (all 20 sectors)",
        "20A (all 20 sectors)",
        "21A (all 20 sectors)"
    ],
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
