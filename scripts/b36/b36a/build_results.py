import json
import os
from datetime import datetime, timezone

BASE_DIR = "/tmp/terra_v7/b36a"
with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)
with open(os.path.join(BASE_DIR, "step2_candidates.json")) as f:
    s2 = json.load(f)

REJECTIONS = {
    "C01": ("Natural Steppe/Plateau Mottling", "Natural Ustyurt plateau dark shrub/lichen mottling on pale limestone-loam; no aran wall or enclosure."),
    "C02": ("Modern Vehicle Track & Steppe Mottling", "Natural steppe soil mottling crossed by a diagonal modern double-track vehicle road in the NW."),
    "C03": ("Natural Salt-Pan & Shoreline Mottling", "Natural eroded alkali flat / Turgai depression salt-pan shoreline; no geometric geoglyph or earthwork."),
    "C04": ("Natural Paleolake Salt-Pan & Drainage", "Natural Aral terrace salt-pan depression and drainage channel; no archaeological structure."),
    "C05": ("Natural Steppe Mottling & Modern Tracks", "Natural Sam dunes margin vegetation mottling with faint modern off-road tracks; no earthwork."),
    "C06": ("Natural Eroded Slope & Salt-Pan Mottling", "Natural Lower Turgai gully/slope erosion and alkali mottling; no mound or geoglyph."),
    "C07": ("Modern/Soviet Agricultural Plots", "Modern/Soviet agricultural plow furrows, strip-cropping, and rectangular field boundaries (confirmed in S2)."),
    "C08": ("Natural Dendritic Drainage & Steppe Mottling", "Natural dendritic steppe drainage channels and soil mottling; no concentric or spoked earthwork."),
    "C09": ("Natural Salt-Pan & Shoreline Terrace", "Natural Shalkar-Chegan paleolake shoreline terrace and alkali flat; no archaeological feature."),
    "C10": ("Modern Unpaved Road & Plateau Mottling", "Wide modern unpaved road/track across the southern half plus natural Ustyurt shrub mottling."),
    "C11": ("Natural Steppe Depression & Shrub Mottling", "Natural irregular steppe depression with dark vegetation and pale eroded rim; no geometric symmetry."),
    "C12": ("Natural Plateau Shrub/Soil Mottling", "Natural Ustyurt plateau shrub/soil mottling with faint linear tracks in S2; no aran or earthwork."),
}

rejected_candidates = []
for c in s2["candidates"]:
    cid = c["cid"]
    rcat, rreason = REJECTIONS[cid]
    rejected_candidates.append({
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
        "rejection_category": rcat,
        "rejection_reason": rreason,
        "audit_png": c["audit_png"],
        "z18_png": c["z18_png"],
    })

cnt = s2["counts"]
four_layer_fused = cnt["optical_clean"] + cnt["dem_tiles"] + cnt["civmask_tiles"] + cnt["s2_tiles"]

results = {
    "batch": "36A",
    "scout": "Terra Incognita Scout 36A (v9.4 Exotic Detectors)",
    "date": "2026-12-15",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "regions": [
        "Kazakhstan Ustyurt Plateau & Turgai Steppe (lat 43.50-51.50, lng 55.00-67.00)"
    ],
    "counts": {
        "sectors": 20,
        "optical_z17_clean": cnt["optical_clean"],
        "optical_z17_clouds_filtered": cnt["optical_clouds"],
        "dem_z14": cnt["dem_tiles"],
        "civmask_z14": cnt["civmask_tiles"],
        "sentinel2_z13": cnt["s2_tiles"],
        "total_fused": four_layer_fused,
        "z18_tiles": cnt["z18_tiles"],
        "audited_count": 12,
        "z18_zoom_count": 12,
        "retained_count": 0,
        "rejected_count": 12,
    },
    "audited_count": 12,
    "sectors": s1["sector_scores"],
    "retained_finds": [],
    "rejected_candidates": rejected_candidates,
}

out_path = os.path.join(BASE_DIR, "results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"Wrote {out_path}: 4-layer fused={four_layer_fused}, z18={cnt['z18_tiles']}, audited=12, retained=0, rejected=12")
