import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b26a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {
    "C10": {
        "id": "TI-B26A-001",
        "grade": "A",
        "category": "Multi-Cellular Basalt Stone Enclosure Complex",
        "title": "Al-Safa South Basalt Multi-Cellular Enclosure",
        "feature_lat": 32.9639,
        "feature_lng": 37.5187,
        "dimensions": "Agglutinated 4-cell stacked-basalt compound: southern ovoid cell ~26 m E-W x 18 m N-S, central-north cell ~20 m x 18 m, NE & W annexed cells ~10-14 m; overall span ~45 m N-S x 42 m E-W",
        "notes": "Crisp dark stacked-basalt multi-cellular stone enclosure complex in the N/NW quadrant of C10 (window center 32.963163, 37.518997; feature center 32.9639, 37.5187) with four conjoined polygonal/ovoid cells, internal cairn/hearth dots, and pale cleared silt interiors along the Al-Safa South Basalt margin (625.1 m ASL, slope 2.6 deg, TPI -0.13 m). Wild >5.0 km; S2 cloudless verified; 0 APAAME/EAMENA/literature hits.",
    }
}

REJECTIONS = {
    "C01": ("Modern Agricultural Plots & Mapped Road", "Rectilinear modern plowed agricultural plots and stone-clearance terraces with parallel furrow scars, plus a mapped road (wild_km=0.44 km)."),
    "C02": ("Natural Desert Scrub & Modern Vehicle Track", "Natural desert scrub clusters across pale silt/basalt and a straight W-E modern dirt vehicle track across the upper half."),
    "C03": ("Modern Off-Road Vehicle Tracks & Natural Wadi Drainage", "Intersecting modern off-road vehicle tracks across dark basalt pavement and a natural NW-SE wadi drainage channel (TPI -3.79 m)."),
    "C04": ("Natural Silt-Basalt Outcrop & Erosion Rills", "Natural eroded silt/limestone outcrop and basalt contact with natural drainage rills and faint off-road tire tracks."),
    "C05": ("Natural Wadi Drainage & Modern Vehicle Tracks", "Natural NW-SE wadi erosion channel flanked by parallel modern vehicle tracks and natural desert scrub/basalt mottling."),
    "C06": ("Modern Off-Road Vehicle Tracks & Basalt-Silt Mottling", "Heavy crisscrossing modern off-road vehicle tire tracks across natural basalt-silt mottling."),
    "C07": ("Natural Dendritic Wadi Drainage & Desert Scrub", "Natural dendritic wadi drainage channels with desert scrub bushes on a steep slope (11.8 deg)."),
    "C08": ("Natural Basalt-Silt Mottling & Modern Tracks", "Natural basalt-silt mottling with faint N-S modern off-road vehicle tracks and wadi edge (TPI -1.69 m)."),
    "C09": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural basalt-silt mottling with intersecting modern off-road vehicle tire tracks."),
    "C11": ("Modern Agricultural Basin, Scrub & Vehicle Tracks", "Modern rectangular water/agricultural basin on the west margin, modern vehicle tracks, and desert scrub bushes (wild_km=2.15 km)."),
    "C12": ("Natural Basalt-Silt Mottling & Desert Path", "Natural basalt-silt mottling and faint desert path/wash with no coherent stone enclosure walling."),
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
            "z18_png": os.path.join(BASE_DIR, "zooms", "z18_C10_feature.png"),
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
    "batch": "26A",
    "scout": "Terra Incognita Scout 26A",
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
        "TI-B25A-001 (33.1987, 37.4818)",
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
