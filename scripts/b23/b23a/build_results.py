import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b23a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {
    "C11": {
        "id": "TI-B23A-001",
        "grade": "B+",
        "category": "Basalt Stone Enclosure Cluster",
        "title": "Al-Wisad Multi-Ring Basalt Enclosure Cluster",
        "dimensions": "Primary enclosure ~26 m x 22 m; satellite rings ~10-14 m; overall cluster span ~140 m",
        "notes": "Cluster of dark basalt stone-walled circular/sub-circular enclosures with pale silt-filled interiors and two smaller NW satellite rings, plus a northern polygonal enclosure and connecting low stone wall lines along a sheltered wadi margin (TPI -3.46 m). Wild >5.0 km; 0 APAAME/EAMENA/literature hits.",
    }
}

REJECTIONS = {
    "C01": ("Natural Basalt-Silt Mottling & Modern Tracks", "Natural basaltic desert pavement and pale silt mottling in Al-Safa traversed by sweeping modern off-road vehicle tracks in the SW quadrant."),
    "C02": ("Modern Paved Road & Graded Earthworks", "Major modern paved road (CivMask wild_km=0.15 km) with graded roadside earthworks, borrow pits, and vehicle tracks."),
    "C03": ("Natural Wadi Fan & Modern Vehicle Tracks", "Natural wadi drainage channel/alluvial fan with sparse desert scrub and parallel modern off-road vehicle tracks."),
    "C04": ("Natural Basalt-Silt Mottling & Tracks", "Natural basalt-silt mottling and wadi wash traversed by multiple modern vehicle tracks; no coherent anthropogenic stone enclosure geometry."),
    "C05": ("Modern Vehicle Tracks & Natural Mottling", "Dense crisscrossing modern off-road vehicle tire tracks over natural basalt-silt desert pavement mottling."),
    "C06": ("Modern Highway & Roadside Earthworks", "Major modern paved highway (CivMask wild_km=0.85 km) cutting diagonally across the frame with roadside earthworks and vehicle tracks."),
    "C07": ("Natural Wadi Channel & Scrub", "Deeply incised natural wadi channel (TPI -5.79 m) lined with dark desert scrub vegetation and faint marginal tracks."),
    "C08": ("Natural Basalt-Silt Mottling & Tracks", "Natural basalt-silt desert pavement mottling with sparse scrub and diagonal modern vehicle tracks (CivMask wild_km=0.54 km)."),
    "C09": ("Natural Wadi Gullies & Modern Track", "Natural basalt-silt slopes and drainage gullies bisected by a straight NW-SE modern dirt track/berm."),
    "C10": ("Natural Basalt Pavement & Silt Pans", "Uniform natural basaltic desert pavement with pale silt pans and sparse scrub; no anthropogenic stone walls or enclosures."),
    "C12": ("Modern Vehicle Tracks & Natural Mottling", "Straight NW-SE modern off-road vehicle tire tracks crossing natural basalt-silt desert pavement mottling."),
}

retained = []
rejected = []
for c in s2["candidates"]:
    cid = c["cid"]
    if cid in RETAINED_CIDS:
        meta = RETAINED_CIDS[cid]
        retained.append({
            "id": meta["id"],
            "candidate_id": cid,
            "sector_id": c["sector_id"],
            "region": c["region"],
            "grade": meta["grade"],
            "category": meta["category"],
            "title": meta["title"],
            "lat": c["lat"],
            "lng": c["lng"],
            "dimensions": meta["dimensions"],
            "elevation_m": c["elev_m"],
            "slope_deg": c["slope_deg"],
            "tpi_m": c["tpi_m"],
            "wild_km": c["wild_km"],
            "s2_verified": True,
            "s2_mean": c["s2_mean"],
            "detector_score": c["score"],
            "notes": meta["notes"],
            "audit_png": c["audit_png"],
            "z18_png": c["z18_png"],
        })
    else:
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
    "batch": "23A",
    "scout": "Terra Incognita Scout 23A",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Syrian / Jordanian / Saudi Harrat al-Sham & Al-Safa High-Density Basalt Enclosure Corridor (lat 31.80-33.40, lng 36.80-38.40)"
    ],
    "exclusions_avoided": [
        "TI-B2-001 (31.9496, 37.4523)",
        "TI-B3-001 (31.9281, 37.5110)",
        "TI-B4-001 (32.6178, 37.9448)",
        "TI-B8-001 (32.4275, 37.2313)",
        "TI-B9-001 (31.9487, 37.3439)",
        "TI-B14A-001 (32.6852, 37.8539)",
        "TI-B17D-001 (32.9578, 37.1637)",
        "TI-B18A-001 (31.9452, 37.8864)",
        "TI-B18A-002 (31.9277, 37.6481)",
        "TI-B19A-001 (32.2432, 38.0156)",
        "TI-B19A-002 (32.2327, 38.0252)"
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
        "audited_count": len(retained) + len(rejected),
        "z18_zoom_count": s2["counts"]["z18_zoom_count"],
        "retained_count": len(retained),
        "rejected_count": len(rejected),
    },
    "audited_count": len(retained) + len(rejected),
    "sectors": s1["sector_scores"],
    "retained_finds": retained,
    "rejected_candidates": rejected,
}

out_path = os.path.join(BASE_DIR, "results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved {out_path} | retained={len(retained)}, rejected={len(rejected)}")
