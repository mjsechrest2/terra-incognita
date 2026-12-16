import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b28a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {}

REJECTIONS = {
    "C01": ("Natural Braided Wadi Channels & Vehicle Tracks", "Natural braided silt wadi channels and dendritic drainage gullies across basalt terrain with faint modern off-road vehicle tracks; no stone enclosure walling."),
    "C02": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural basalt-silt mottling cut by straight N-S and E-W modern off-road vehicle tire tracks."),
    "C03": ("Natural Braided Wadi Channels & Vehicle Tracks", "Natural braided silt wadi channels converging in the south half with thin modern off-road vehicle tire tracks in the NW; no coherent stone enclosure."),
    "C04": ("Natural Basalt-Silt Margin & Modern Vehicle Tracks", "Natural basalt-silt contact zone with curved modern off-road vehicle tracks in the SE and SW quadrants; no stone enclosure."),
    "C05": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural patchy basalt-silt mottling with straight NNE-SSW modern off-road vehicle tire tracks along the west margin."),
    "C06": ("Natural Basalt Ridge, Wadi Margin & Vehicle Tracks", "Natural basalt ridge and pale silt wadi margin with faint curved modern vehicle tire tracks in the SE quadrant; no stone enclosure."),
    "C07": ("Natural Basalt-Silt Mottling", "Natural basalt-silt mottling across flat harra terrain (only a minor ~12 m isolated ring/pit in the SE quadrant, no coherent multi-cell enclosure or kite)."),
    "C08": ("Natural Playa Silt Pan & Basalt Scrub Margin", "Natural pale playa/qa'a silt pan shoreline with basalt outcrops and desert scrub bushes along the rim; no stone enclosure."),
    "C09": ("Natural Basalt Ridge, Wadi Gullies & Vehicle Tracks", "Natural basalt ridge with dendritic wadi drainage gullies and faint modern off-road vehicle tracks."),
    "C10": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural basalt-silt mottling crossed by thin crisscrossing modern off-road vehicle tire tracks."),
    "C11": ("Natural Basalt-Silt Mottling", "Natural patchy basalt-silt mottling with no coherent stone enclosure walling or archaeological geometry."),
    "C12": ("Heavy Modern Off-Road Vehicle Track Network", "Braided modern off-road desert tracks and rutted dirt road corridors converging N-S and E-W across basalt terrain."),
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
    "batch": "28A",
    "scout": "Terra Incognita Scout 28A",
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
