import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b25a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {
    "C09": {
        "id": "TI-B25A-001",
        "grade": "A-",
        "category": "Bi-Cellular Basalt Stone Enclosure Complex",
        "title": "Al-Safa East Margin Bi-Cellular Basalt Enclosure",
        "feature_lat": 33.1987,
        "feature_lng": 37.4818,
        "dimensions": "Twin conjoined polygonal basalt cells ~30 m N-S x 16 m E-W; annexed western clearing ~10-12 m; overall span ~35 m x 30 m",
        "notes": "Crisp dark stacked-basalt bi-cellular stone enclosure in the NE quadrant of C09 (window center 33.197902, 37.480545; feature center 33.1987, 37.4818) with a sharp central dividing wall and annexed western stone clearing, set on a dark basaltic lava lobe along the Al-Safa East Margin (613.5 m ASL, slope 4.4 deg, TPI +1.42 m). Wild >5.0 km; S2 cloudless verified; 0 APAAME/EAMENA/literature hits.",
    }
}

REJECTIONS = {
    "C01": ("Natural Basalt-Silt Mottling, Scrub & Modern Tracks", "Natural pale silt pans with dark desert scrub bushes and intersecting modern off-road vehicle tire tracks on the left; only faint/ambiguous ~10 m silt rings."),
    "C02": ("Modern Agricultural Terraces, Structure & Road", "Incised wadi with agricultural field terraces, a modern white-roofed structure on the west margin, and a mapped road (wild_km=0.29 km)."),
    "C03": ("Natural Wadi Drainage & Modern Vehicle Tracks", "Natural wadi drainage channels with desert scrub and straight NW-SE modern off-road vehicle tracks."),
    "C04": ("Natural Silt-Basalt Mottling & Modern Tracks", "Natural wind-blown silt/basalt mottling, linear desert scrub bands, and straight modern off-road vehicle tracks across the north and center."),
    "C05": ("Modern Off-Road Vehicle Tracks & Basalt Mottling", "Intersecting modern off-road vehicle tracks across dark basalt pavement with natural pale silt mottling."),
    "C06": ("Modern Vehicle Tracks & Natural Basalt Ridge", "Curving modern vehicle tracks along a natural basalt ridge and wadi edge (TPI +5.41 m)."),
    "C07": ("Modern Graded Linear Embankments / Berms", "Twin parallel modern graded linear embankments/berms with regularly spaced earth-berm spurs (wild_km=3.99 km)."),
    "C08": ("Modern Off-Road Vehicle Tracks & Desert Scrub", "Intersecting modern off-road vehicle tracks and graded dirt roads across basalt pavement with desert scrub on the eastern margin."),
    "C10": ("Natural Basalt-Silt Mottling & Wadi Drainage", "Natural basalt-silt mottling, eroded limestone/chalky outcrops, and wadi drainage channels (TPI -1.65 m)."),
    "C11": ("Modern Agricultural Fields & Mapped Road", "Modern plowed agricultural fields, stone clearance borders along a wadi, and a mapped road (wild_km=0.18 km)."),
    "C12": ("Natural Incised Wadi & Modern Vehicle Tracks", "Natural incised wadi erosion gully (TPI -3.06 m) with pale alluvial silt wash and modern N-S off-road vehicle tire tracks on the right."),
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
            "lat": meta["feature_lat"],
            "lng": meta["feature_lng"],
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
            "z18_png": os.path.join(BASE_DIR, "zooms", "z18_C09_feature.png"),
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
    "batch": "25A",
    "scout": "Terra Incognita Scout 25A",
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
        "TI-B24A-001 (32.0180, 37.7641)",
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
