import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b30a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {}

REJECTIONS = {
    "C01": ("Natural Basalt Ridges & Silt Wadi Depressions", "Natural basalt outcrops and ridges interspersed with silt-filled wadi depressions; no stone enclosure walling or archaeological geometry."),
    "C02": ("Modern Agricultural Clearance Plot & Field Walls", "Modern tilled dark-soil agricultural plot with stone clearance heaps, planted trees, and dry-stone field boundary walls (wild_km=1.27 km)."),
    "C03": ("Natural Braided Wadi Channels & Vehicle Tracks", "Natural braided silt wadi drainage channels across basalt terrain with thin modern off-road vehicle tracks; no coherent stone enclosure."),
    "C04": ("Modern Agricultural Plots, Field Walls & Farm Tracks", "Modern agricultural field boundaries, terraced plots, dirt farm tracks, and basalt stone clearance mounds (wild_km=2.67 km)."),
    "C05": ("Modern Off-Road Vehicle Tracks & Desert Steppe", "Flat desert steppe crossed by intersecting modern off-road two-track vehicle roads; no coherent stone enclosure."),
    "C06": ("Modern Village Settlement & Orchards", "Modern rural village settlement with paved roads, concrete buildings, and olive orchards (wild_km=0.45 km)."),
    "C07": ("Modern Terracing/Erosion Bunds & Fence Lines", "Modern bulldozed soil berms, erosion control bunds, and linear post/tree lines near a settlement (wild_km=1.13 km)."),
    "C08": ("Modern Graded Road/Pipeline Corridor & Wadi Scrub", "Modern graded road/pipeline corridor in the SE quadrant and natural wadi scrub running NW-SE; no stone enclosure."),
    "C09": ("Modern Unpaved Road Junction & Pastoral Pens", "Major modern unpaved road junction with a dark Bedouin tent/water-tank mound and small rectangular modern pastoral pens (~15 m) along the road (wild_km=3.08 km)."),
    "C10": ("Modern Off-Road Vehicle Tracks & Natural Basalt-Silt Terrain", "Braided modern off-road vehicle tire tracks across natural basalt-silt terrain with no coherent archaeological stone enclosure."),
    "C11": ("Natural Basalt-Silt Mottling & Wadi Scrub", "Natural basalt-silt mottling and desert scrub along a shallow wadi margin with faint vehicle tracks; no stone enclosure walling."),
    "C12": ("Modern Plowed Agricultural Fields & Stone Clearance Mounds", "Modern plowed agricultural fields, stone clearance mounds, and terraced farm plots near a settlement (wild_km=0.64 km)."),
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
    "batch": "30A",
    "scout": "Terra Incognita Scout 30A",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Northern Al-Safa / Azraq-Jawa & Harrat al-Sham Basalt Margins (lat 32.10-33.65, lng 36.60-38.40)"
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
