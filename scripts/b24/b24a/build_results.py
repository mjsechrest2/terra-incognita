import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b24a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {
    "C10": {
        "id": "TI-B24A-001",
        "grade": "A-",
        "category": "Agglutinated Basalt Stone Enclosure Complex",
        "title": "Al-Wisad South Multi-Cellular Basalt Enclosure Complex",
        "dimensions": "Primary multi-cellular complex ~55 m x 50 m; secondary SE ring ~14 m; overall span ~190 m",
        "notes": "Crisp dark stacked-basalt agglutinated multi-cellular enclosure complex in the NE quadrant with pale silt-filled sub-circular cells and dividing walls, accompanied by a smaller ~14 m circular stone-walled ring in the SE corner, set on a gentle basalt wadi margin (792.7 m ASL, slope 3.5 deg, TPI -1.28 m). Wild >5.0 km; S2 cloudless verified; 0 APAAME/EAMENA/literature hits.",
    }
}

REJECTIONS = {
    "C01": ("Modern Vehicle Tracks & Graded Dirt Track", "Dense crisscrossing modern off-road vehicle tire tracks and a straight N-S graded dirt track across basalt desert pavement."),
    "C02": ("Natural Basalt Lava Ridges & Silt Mottling", "Natural Al-Safa basaltic lava flow ridges and pale silt-filled depressions (natural basalt-silt mottling); no anthropogenic stone walls."),
    "C03": ("Natural Braided Wadi & Modern Vehicle Tracks", "Natural braided wadi drainage channels and alluvial wash traversed by multiple modern off-road vehicle tracks."),
    "C04": ("Natural Silt Ridges & Desert Scrub", "Natural wind-blown silt/sand ridges with linear dark desert scrub vegetation bands."),
    "C05": ("Natural Basalt Slope & Silt Pan", "Natural basalt slope with a small pale silt pan/blowout and faint single track; no coherent stone-walled enclosure."),
    "C06": ("Natural Silt Pans & Faint Track", "Two natural pale silt pans/qa' depressions with sparse dark desert scrub dots connected by a faint single track; no masonry walls."),
    "C07": ("Modern Off-Road Vehicle Tracks", "Multiple intersecting modern off-road vehicle tracks across dark basaltic desert pavement."),
    "C08": ("Natural Escarpment & Wadi Gullies", "Natural chalky/limestone escarpment edge and deeply incised wadi erosion gullies (TPI -7.69 m)."),
    "C09": ("Natural Basalt-Silt Mottling & Tracks", "Natural basalt-silt desert pavement mottling with faint modern off-road tire tracks in the SE quadrant."),
    "C11": ("Natural Wadi Channel & Scrub", "Natural incised wadi channel (TPI -2.52 m) lined with dark desert scrub and natural basalt-silt mottling (wild_km=4.73 km)."),
    "C12": ("Natural Wadi Drainage & Alluvial Fan", "Natural wadi drainage channel with dark desert scrub and pale alluvial silt fan."),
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
    "batch": "24A",
    "scout": "Terra Incognita Scout 24A",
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
        "TI-B13A-001 (32.4914, 37.9402)",
        "TI-B14A-001 (32.6852, 37.8539)",
        "TI-B14A-002 (32.1489, 37.9189)",
        "TI-B14A-003 (32.5821, 37.8603)",
        "TI-B15A-001 (32.3458, 37.7746)",
        "TI-B15A-002 (32.1323, 37.3211)",
        "TI-B15A-003 (32.7807, 37.6823)",
        "TI-B17D-001 (32.9578, 37.1637)",
        "TI-B18A-001 (31.9452, 37.8864)",
        "TI-B18A-002 (31.9277, 37.6481)",
        "TI-B19A-001 (32.2432, 38.0156)",
        "TI-B19A-002 (32.2327, 38.0252)",
        "TI-B23A-001 (32.1058, 37.6543)",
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
