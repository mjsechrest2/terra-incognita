import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b29a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {}

REJECTIONS = {
    "C01": ("Natural Basalt-Silt Mottling & Modern Vehicle Tracks", "Natural patchy basalt-silt mottling crossed by faint modern off-road vehicle tire tracks (SW-NE and along south margin); no stone enclosure walling."),
    "C02": ("Natural Radial Wadi Drainage & Modern Track", "Natural radial dendritic wadi drainage gullies on a basaltic knoll (TPI +7.62 m) with a modern dirt track in the NE corner; no stone enclosure."),
    "C03": ("Natural Basalt-Silt Margin & Modern Dirt Road", "Natural basalt-silt/playa margin cut by a straight NNW-SSE modern dirt road/track on the east side; no archaeological stone walling."),
    "C04": ("Natural Silt Pan & Modern Vehicle Tracks", "Natural pale silt pan / wadi wash with branching modern off-road vehicle tire tracks; no stone enclosure."),
    "C05": ("Natural Basalt Ridge & Isolated Mound/Track", "Natural curved basaltic scarp/ridge with a small (~15 m) dark mound/cairn and faint linear track; no coherent stone enclosure walling (z=18 unavailable)."),
    "C06": ("Natural Braided Wadi Gullies & Desert Scrub", "Natural basaltic terrain with braided wadi gullies and dark desert scrub vegetation; no stone enclosure."),
    "C07": ("Natural Playa Silt Pan & Basalt-Silt Mottling", "Natural basalt-silt mottling surrounding a pale silt playa pan (qa'a) in the SE and north; no stone enclosure."),
    "C08": ("Desert Scrub Nebka Hummocks & Modern Berm/Tracks", "Sand/silt plain with desert scrub nebka hummocks, crisscrossing modern off-road vehicle tracks, and a straight graded berm/fence line in the SE."),
    "C09": ("Natural Braided Wadi Channels", "Natural braided silt wadi channels cutting NW-SE across basalt terrain; no stone enclosure walling."),
    "C10": ("Natural Dendritic Wadi Drainage Gullies", "Natural dendritic wadi drainage gullies dissecting basalt slopes; no stone enclosure."),
    "C11": ("Natural Basalt-Silt Mottling & Faint Tracks", "Natural patchy basalt-silt mottling with faint modern off-road vehicle tracks; no coherent stone enclosure."),
    "C12": ("Natural Basalt Patches & Modern Dirt Track", "Natural dark basalt patches on pale silt/sand with a straight modern dirt track in the NE corner; no stone enclosure."),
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
    "batch": "29A",
    "scout": "Terra Incognita Scout 29A",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Harrat al-Harrah / Northern Saudi Arabia Basalt Corridor (lat 30.20-32.10, lng 37.80-39.80 — Turaif / Al-Jawf / Harrat al-Harrah Wildlife Reserve basalt fields)"
    ],
    "exclusions_avoided": [
        "TI-B4-001 (32.6178, 37.9448)",
        "TI-B13A-001 (32.4914, 37.9402)",
        "TI-B14A-002 (32.1489, 37.9189)",
        "TI-B18A-001 (31.9452, 37.8864)",
        "TI-B19A-001 (32.2432, 38.0156)",
        "TI-B19A-002 (32.2327, 38.0252)",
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
print(f"Saved {out_path} | retained={len(retained)}, rejected={len(rejected)}, audited={results['audited_count']}")
