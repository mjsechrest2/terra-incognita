import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b35a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {}

REJECTIONS = {
    "C01": ("Natural Basalt Escarpment & Modern Track", "Natural eroded basalt mesa/escarpment with dendritic gullies (TPI +3.20 m, 4.4 deg) and a N-S modern off-road track to the west; no dry-stone structure."),
    "C02": ("Modern Off-Road Vehicle Tracks & Basalt Mottling", "Natural basalt/hamad mottling cut by prominent NE-SW modern off-road vehicle tracks; no archaeological enclosure."),
    "C03": ("Wadi Scrub & Natural Basalt-Playa Mottling", "Natural dark desert scrub and vegetation clustered in a bright sandy depression amidst basalt/hamad mottling; no dry-stone walling."),
    "C04": ("Modern Center-Pivot Farms & Agricultural Plots", "Modern circular center-pivot irrigation fields, rectangular agricultural plots, and farm tracks (wild_km 0.85 km)."),
    "C05": ("Modern Off-Road Tracks & Natural Basalt Mottling", "Natural dark basalt flow mottling with branching modern off-road vehicle tracks/trails across the center."),
    "C06": ("Natural Wadi Drainage & Modern Track", "Natural incised wadi drainage channel with sparse scrub and a modern off-road track in the south (4.8 deg slope)."),
    "C07": ("Modern Earthworks/Berms & Vehicle Tracks", "Modern excavated/bermed rectangular agricultural or water-retention trenches with green vegetation and N-S vehicle tracks."),
    "C08": ("Modern Off-Road Tracks & Sandy Wadi Margin", "Broad sandy wadi/playa margin with crisscrossing modern off-road vehicle tracks and a small modern bermed pit in the SW."),
    "C09": ("Modern Off-Road Tracks & Basalt-Caliche Mottling", "Dense crisscrossing modern off-road vehicle tracks across dark basalt pavement with bright caliche patches and thin haze."),
    "C10": ("Modern Off-Road Tracks & Natural Drainage", "Natural sandy drainage wash with intersecting NW-SE modern off-road vehicle tracks."),
    "C11": ("Natural Basalt Flow Mottling & Caliche Playa", "Natural basalt flow mottling surrounding a bright sandy/caliche playa depression; no dry-stone walling."),
    "C12": ("Wadi Scrub & Sandy Basin", "Natural dark desert scrub/vegetation in a flat sandy wadi/playa basin (0.0 deg slope, TPI -1.12 m) with a track to the east."),
}

retained = []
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
    "batch": "35A",
    "scout": "Terra Incognita Scout 35A",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Harrat al-Sham Core & Northern/Eastern Basalt Margins (lat 31.80-33.65, lng 36.80-39.20)"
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
        "TI-B34A-001 (32.9273, 37.5824)",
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
