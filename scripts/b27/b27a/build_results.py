import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b27a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {}

REJECTIONS = {
    "C01": ("Modern Agricultural Plots, Road & Building", "Rectilinear modern plowed agricultural plots, stone-clearance terraces, dirt farm road, and a modern building with a white roof in the NE (wild_km=1.97 km)."),
    "C02": ("Modern Excavation Spoil, Trenches & Vehicle Tracks", "Heavy crisscrossing modern off-road vehicle tracks, bulldozer/excavation spoil mound in the SW quadrant, and rectangular modern trenches/pits."),
    "C03": ("Natural Wadi Channel, Basalt Mottling & Vehicle Tracks", "Wide natural E-W silt wadi channel with braided modern vehicle tire tracks entering from the SE and natural basalt-silt mottling."),
    "C04": ("Modern Village Compounds, Road & Agricultural Fields", "Modern village houses/compounds along the west margin, modern dirt road, and rectilinear modern agricultural fields."),
    "C05": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural basalt-silt mottling across undulating terrain with faint modern off-road vehicle tire tracks and no coherent stone enclosure walling."),
    "C06": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural patchy basalt-silt mottling cut by NNE-SSW modern off-road vehicle tracks."),
    "C07": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural basalt-silt mottling crossed by thin N-S modern off-road vehicle tracks."),
    "C08": ("Modern Paved Highway Intersection, Buildings & Fields", "Modern paved road intersection (wild_km=0.01 km), modern multi-story buildings/tower, and plowed agricultural plots."),
    "C09": ("Natural Basalt-Silt Mottling, Wadi Gullies & Tracks", "Natural basalt-silt mottling with dendritic wadi erosion gullies and faint desert vehicle tracks; no coherent stone enclosure."),
    "C10": ("Natural Silt Pan, Desert Scrub & Modern Vehicle Track", "Natural circular pale silt pan/playa depression ringed by desert scrub bushes and a straight N-S modern vehicle track on the east margin."),
    "C11": ("Natural Basalt-Silt Mottling, Scrub & Vehicle Tracks", "Natural basalt-silt mottling with desert scrub along a shallow drainage line and faint modern vehicle tracks."),
    "C12": ("Modern Paved Highway & Roadside Earthworks", "Major modern paved highway (wild_km=0.01 km) with vehicle traffic and modern roadside earthworks/berms."),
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
    "batch": "27A",
    "scout": "Terra Incognita Scout 27A",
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
        "TI-B26A-001 (32.9639, 37.5187)",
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
print(f"Saved {out_path} | retained={len(retained)}, rejected={len(rejected)}, audited={results['audited_count']}")
