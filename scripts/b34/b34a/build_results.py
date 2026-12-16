import os, json
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b34a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

RETAINED_CIDS = {
    "C11": {
        "id": "TI-B34A-001",
        "grade": "A",
        "category": "Compound Basalt Dry-Stone Enclosure & Flanking Ring Complex",
        "title": "Harrat al-Sham Nested Dry-Stone Compound & Flanking Cairn Ring",
        "feature_lat": 32.927346,
        "feature_lng": 37.582389,
        "dimensions": "48 m x 42 m outer compound; 24 m x 22 m inner enclosure; 18 m W flanking ring",
        "notes": "Crisp nested sub-circular dry-stone basalt compound on a low ridge (TPI +2.48 m, 647.8 m ASL) with an eccentric inner enclosure, internal radial partitions, an 18 m flanking circular ring to the west, and peripheral cairns. Wild_km > 5.0 km (unpaved track passes ~35 m S); 0 APAAME/EAMENA/literature hits.",
        "z18_centered_png": "/tmp/terra_v7/b34a/zooms/z18_C11_centered.png",
    }
}

REJECTIONS = {
    "C01": ("Natural Basalt Mottling & Modern Track", "Natural dark basalt flow mottling with bright sandy/caliche patches and an E-W modern off-road track in the south; no stone enclosure."),
    "C02": ("Modern Off-Road Vehicle Tracks", "Dense intersecting modern off-road vehicle tracks across hamad desert pavement; no archaeological structure."),
    "C03": ("Natural Braided Wadi Drainage & Basalt Ridges", "Natural braided wadi channels incised between basalt slopes (6.4 deg, TPI -4.08 m); center target is natural drainage."),
    "C04": ("Natural Basalt-Hamad Mottling & Scrub", "Natural basalt/hamad ridge mottling and desert scrub along shallow drainage channels; no dry-stone walling."),
    "C05": ("Modern Off-Road Tracks & Natural Basalt Outcrops", "Natural dark basalt outcrops with prominent N-S modern off-road vehicle tracks running directly through the center."),
    "C06": ("Natural Wadi Margin & Modern Vehicle Tracks", "Braided sandy wadi/playa margin with modern off-road vehicle tracks in the north and southeast."),
    "C07": ("Modern Off-Road Tracks & Desert Pavement", "Parallel NW-SE modern off-road vehicle tracks across natural basalt/hamad mottling."),
    "C08": ("Natural Basalt-Playa Mottling & Faint Tracks", "Natural basalt/playa mottling with faint NW-SE vehicle tracks and no stone enclosure."),
    "C09": ("Natural Wadi Margin & Desert Scrub", "Natural sandy wadi wash and dotted desert scrub along a low basalt margin."),
    "C10": ("Modern Off-Road Vehicle Tracks", "Intersecting NE-SW and NW-SE modern off-road vehicle tracks across desert pavement."),
    "C12": ("Natural Basalt Flow Mottling & Caliche Patches", "Natural basalt flow mottling with bright sandy/caliche patches and faint tracks in the north."),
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
            "z18_png": meta["z18_centered_png"],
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
    "batch": "34A",
    "scout": "Terra Incognita Scout 34A",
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
