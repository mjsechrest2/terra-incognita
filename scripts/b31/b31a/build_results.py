import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b31a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {}

REJECTIONS = {
    "C01": ("Modern Highway & Border/Industrial Complex", "Modern paved multi-lane highway (Route 65 in CivMask, wild_km=0.00 km) with concrete buildings, parking lots, and industrial compound."),
    "C02": ("Modern Off-Road Vehicle Tracks & Desert Pavement", "Dense intersecting modern off-road vehicle tracks across dark desert pavement and wadi floor (wild_km=1.09 km); no stone enclosure."),
    "C03": ("Natural Rocky Knolls, Modern Dirt Track & Minor Ring", "Natural rocky knolls with desert scrub, a straight modern dirt track running SW-NE, and a minor ~12 m pastoral ring/pit beside the track; no coherent kite or multi-cell stone enclosure."),
    "C04": ("Natural Escarpment Ridge & Modern Vehicle Tracks", "Natural terraced limestone/basalt escarpment ridge with erosion gullies, faint vehicle tracks, and a bright modern object in the NE."),
    "C05": ("Modern Graded Road & Bulldozed Excavation Plots", "Modern bulldozed rectangular plots with earthen berms and a graded road running NW-SE; no ancient stone architecture."),
    "C06": ("Natural Wadi Scrub & Desert Plain", "Natural dark-green wadi scrub channels and light-tan desert plain with faint vehicle tracks; no stone enclosure walling."),
    "C07": ("Modern Pipeline/Border Berm & Graded Service Roads", "Major modern graded pipeline/border berm and parallel service roads running SW-NE across desert steppe."),
    "C08": ("Natural Basalt-Chert Mottling & Off-Road Tracks", "Natural dark desert-varnished chert/basalt mottling and wadi drainage with faint off-road vehicle tracks in the NE."),
    "C09": ("Natural Braided Wadi Channels & Scrub", "Natural braided wadi channels with desert scrub and faint modern grid-like surface tracks in the E; no stone enclosure."),
    "C10": ("Natural Eroded Knoll & Dendritic Wadi Gullies", "Natural eroded knoll and dendritic wadi gullies (slope=8.3 deg, TPI=+4.49 m); zero stone enclosure walling."),
    "C11": ("Modern Intersecting Off-Road Vehicle Tracks", "Intersecting modern off-road two-track vehicle roads across flat desert steppe with a graded turnout on the E track."),
    "C12": ("Natural Desert Pavement Mottling & Graded Track", "Natural dark desert pavement mottling, wadi scrub, and a modern graded track in the NW corner with a lone modern tent/shadow in the N."),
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
    "batch": "31A",
    "scout": "Terra Incognita Scout 31A",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Eastern & Southern Harrat al-Sham / Jordan-Iraq-Saudi Tri-Border Basalt & Limestone-Wadi Frontier (lat 31.40-32.85, lng 37.00-39.20)"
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
