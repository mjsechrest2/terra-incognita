import json
import os

BASE_DIR = "/tmp/terra_v7/b37a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

VERDICTS = {
    "C01": ("Playa / silt pan & desert tracks", "Pale sandy silt pan in a shallow basaltic depression with faint radiating vehicle tracks and a dirt road in the upper right; no stone walls or bounded crater rim."),
    "C02": ("Natural basalt outcrop", "Elongated dark basaltic bedrock outcrops/mesas jutting out of orange sand with natural wind-blown sand drifts."),
    "C03": ("Natural ridge & wadi drainage", "Curving natural rocky ridge spur with dendritic wadi drainage channels and sand sheets."),
    "C04": ("Converging vehicle/livestock tracks", "Pale linear tire/livestock tracks converging at a sandy wash fan; no raised stone kite walls."),
    "C05": ("Natural dune slope & shrubs", "Scattered dark desert shrubs across a natural sand-dune slope interface."),
    "C06": ("Natural basalt mesa / escarpment", "Elongated flat-topped basalt mesa spur with steep shadowed cliff edge."),
    "C07": ("Modern excavation / quarry & road", "Modern terraced borrow pit/quarry earthworks with a small rectangular structure, planted trees, and graded dirt roads."),
    "C08": ("Natural silt pan / playa", "Pale oval silt pan (qa'a) in dark basalt with a vegetated wadi channel and faint tracks; no stone structure."),
    "C09": ("Natural rocky outcrop & sand streaks", "Natural eroded basalt/sandstone outcrop ridge with wind-blown sand streaks."),
    "C10": ("Linear track / pipeline scar", "Straight NNW-SSE track/pipeline scar cutting across a volcanic hillslope."),
    "C11": ("Natural basaltic lava flow clutter", "Indistinct natural basaltic rubble and lava flow texture with orange sand pockets."),
    "C12": ("Natural basaltic escarpment & gully", "Natural weathered basaltic escarpment ridge and sand-filled gully."),
}

rejected = []
for c in s2["candidates"]:
    cid = c["cid"]
    cat, reason = VERDICTS[cid]
    rejected.append({
        "cand_id": cid,
        "sector_id": c["sector_id"],
        "region": c["region"],
        "lat": c["lat"],
        "lng": c["lng"],
        "dimensions": f"{c['width_m']} x {c['height_m']} m",
        "elev_m": c["elev_m"],
        "slope_deg": c["slope_deg"],
        "tpi_m": c["tpi_m"],
        "wild_km": c["wild_km"],
        "s2_mean": c["s2_mean"],
        "ood_rarity": c["ood_rarity"],
        "detector_scores": {
            "total": c["score"],
            "polar_radial": c["polar_radial"],
            "converging_wall": c["converging_wall"],
            "raised_rim": c["raised_rim"],
            "track_pen": c["track_pen"],
        },
        "status": "REJECT",
        "grade": "D",
        "rejection_category": cat,
        "rejection_reason": reason,
        "audit_png": c["audit_png"],
        "z18_png": c["z18_png"],
    })

results = {
    "batch": "37A",
    "date": "2026-12-15",
    "pipeline_version": "v9.4",
    "focus": "Arabian Harraat & Harrat Khaybar-Uwayrid basaltic plateaus (lat 25.50-28.50, lng 37.50-41.00)",
    "sectors_scanned": 20,
    "audited": 12,
    "tile_counts": {
        "opt": s2["counts"]["opt"],
        "dem": s2["counts"]["dem"],
        "civ": s2["counts"]["civ"],
        "s2": s2["counts"]["s2"],
        "z18_separate": s2["counts"]["z18_separate"],
        "total_fused": s2["counts"]["total_fused"],
        "cloud_tiles_filtered": s2["counts"]["optical_clouds"],
    },
    "v94_detector_stats": {
        "canopy_exg_rejected": s1["canopy_rejected"],
        "track_anisotropy_suppressed": s1["track_suppressed"],
    },
    "retained_count": 0,
    "rejected_count": len(rejected),
    "retained": [],
    "rejected": rejected,
}

out_path = os.path.join(BASE_DIR, "results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved {out_path} successfully.")
