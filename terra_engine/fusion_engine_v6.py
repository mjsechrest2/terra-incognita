"""
Terra Incognita v6.0 ("Singularity Edition") — Batch 9 Live 6-Channel + Dual-Zoom Verification Sweep.
Fuses: ArcGIS Optical RGB + AWS Terrarium DEM + ArcGIS Civilization Road Mask +
       PitDepth/HoughKite/OOD-Rarity Detectors + ESA Sentinel-2 Persistence + Auto 3x3 Forensic Zoom.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw

try:
    from .fusion_engine_v5 import (
        fetch_optical_tile, fetch_dem_tile, fetch_civ_tile, fetch_s2_tile,
        latlng_to_tile, analyze_tile_v5, score_sector_ood, render_5panel_sheet,
    )
except ImportError:
    from terra_engine.fusion_engine_v5 import (
        fetch_optical_tile, fetch_dem_tile, fetch_civ_tile, fetch_s2_tile,
        latlng_to_tile, analyze_tile_v5, score_sector_ood, render_5panel_sheet,
    )

BATCH9_SECTORS = [
    # High-Yield Prehistoric Stone Monuments, Desert Kites & Mustatils
    {"name": "B9_Jordan_Azraq_North_Basalt", "lat": 32.045, "lng": 37.380, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B9_Jordan_Safawi_East_Kites", "lat": 32.175, "lng": 37.540, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B9_Jordan_Wisad_West_Pan", "lat": 31.955, "lng": 37.340, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B9_Saudi_Khaybar_South_Wheels", "lat": 25.545, "lng": 39.960, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B9_Saudi_Nefud_Edge_Mustatil", "lat": 27.420, "lng": 39.260, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B9_Peru_Nazca_South_Pampa", "lat": -14.845, "lng": -75.060, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B9_Chile_Atacama_Salar_N", "lat": -20.115, "lng": -69.720, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B9_Bolivia_Altiplano_Sajama", "lat": -18.240, "lng": -68.780, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B9_Sudan_Bayuda_Volcanic", "lat": 18.340, "lng": 32.780, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B9_Mauritania_Tagant_Plateau", "lat": 18.620, "lng": -11.840, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B9_Algeria_Hoggar_Atakor_W", "lat": 23.420, "lng": 5.380, "z": 16, "mode": "arch", "radius": 3},
    # High-Yield Uncharted Karst Sinkholes, Blowholes & Lava-Tube Skylights
    {"name": "B9_Nullarbor_Eucla_North", "lat": -31.520, "lng": 128.480, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Nullarbor_Mundrabilla_E", "lat": -31.640, "lng": 128.180, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Nullarbor_Caiguna_N", "lat": -32.140, "lng": 125.480, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Kimberley_Napier_Karst", "lat": -17.340, "lng": 124.920, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Iceland_Odadahraun_NE", "lat": 65.165, "lng": -16.660, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Iceland_Bardarbunga_N", "lat": 64.860, "lng": -17.340, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Iceland_Reykjanes_Lava", "lat": 63.945, "lng": -22.240, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Oman_Dhofar_West_Karst", "lat": 17.190, "lng": 54.480, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B9_Oman_Akhdar_Plateau_N", "lat": 23.120, "lng": 57.640, "z": 16, "mode": "cave", "radius": 3},
]


def run_batch9(out_dir="/tmp/terra_v6/out", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH9_SECTORS:
        z, rad = s["z"], s.get("radius", 3)
        cx, cy = latlng_to_tile(s["lat"], s["lng"], z)
        scale14 = 2 ** (z - 14)
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                tx, ty = cx + dx, cy + dy
                opt_tasks.append((z, tx, ty))
                sector_meta[(z, tx, ty)] = (s["name"], s["mode"])
                aux_keys.add((14, tx // scale14, ty // scale14))

    t0 = time.time()
    dem_cache, civ_cache = {}, {}
    with ThreadPoolExecutor(max_workers=32) as ex:
        for z, x, y, d in ex.map(fetch_dem_tile, list(aux_keys)):
            if d:
                dem_cache[(z, x, y)] = d
        for z, x, y, d in ex.map(fetch_civ_tile, list(aux_keys)):
            if d:
                civ_cache[(z, x, y)] = d
    t_aux = time.time() - t0

    t1 = time.time()
    opt_cache = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for z, x, y, d in ex.map(fetch_optical_tile, opt_tasks):
            if d:
                opt_cache[(z, x, y)] = d
    t_opt = time.time() - t1

    t2 = time.time()
    payloads = []
    for (z, tx, ty), opt_bytes in opt_cache.items():
        sname, mode = sector_meta[(z, tx, ty)]
        scale14 = 2 ** (z - 14)
        akey = (14, tx // scale14, ty // scale14)
        payloads.append((sname, mode, z, tx, ty, opt_bytes, dem_cache.get(akey), civ_cache.get(akey), 14))

    tile_records = []
    with ProcessPoolExecutor() as pex:
        for res in pex.map(analyze_tile_v5, payloads, chunksize=16):
            if res is not None:
                tile_records.append(res)

    ood_hits = score_sector_ood(tile_records)
    ood_map = {r["key"]: r.get("sector_anomaly_score", r.get("rarity_z", 0.0)) for r in tile_records}

    best_cv = {}
    for r in tile_records:
        h = r["hit"]
        if h is not None:
            h["sector_anomaly_score"] = ood_map.get(r["key"], 0.0)
            if h["sector"] not in best_cv or h["score"] > best_cv[h["sector"]]["score"]:
                best_cv[h["sector"]] = h

    cave_hits = sorted([h for h in best_cv.values() if h["mode"] == "cave"], key=lambda x: x["score"], reverse=True)[:5]
    arch_hits = sorted([h for h in best_cv.values() if h["mode"] == "arch"], key=lambda x: x["score"], reverse=True)[:5]
    top_ood = [h for h in ood_hits if h["sector"] not in best_cv][:6]
    t_cv = time.time() - t2

    # Fetch Sentinel-2 for all top hits
    t3 = time.time()
    s2_keys = set()
    for h in cave_hits + arch_hits + top_ood:
        sc13 = 2 ** (h["z"] - 13)
        s2_keys.add((13, h["tx"] // sc13, h["ty"] // sc13))
    s2_cache = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for z, x, y, d in ex.map(fetch_s2_tile, list(s2_keys)):
            if d:
                s2_cache[(z, x, y)] = d
    t_s2 = time.time() - t3
    t_total = time.time() - t_start

    all_top = cave_hits + arch_hits + top_ood
    if all_top:
        render_5panel_sheet(
            all_top, opt_cache, dem_cache, civ_cache, s2_cache,
            os.path.join(out_dir, "b9_singularity_audit.jpg"),
            "TERRA INCOGNITA v6.0 SINGULARITY — 6-CHANNEL MULTI-SENSOR + OOD + SENTINEL-2 AUDIT (Batch 9)",
        )

    summary = {
        "engine_version": "6.0-Singularity",
        "sectors_scanned": len(BATCH9_SECTORS),
        "optical_tiles_valid": len(opt_cache),
        "dem_tiles_valid": len(dem_cache),
        "civ_mask_tiles_valid": len(civ_cache),
        "sentinel2_tiles_available": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "hits": all_top,
    }
    with open(os.path.join(out_dir, "summary_b9.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "hits"}, indent=2))
    print(f"Top Batch 9 Hits ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        print(f" #{idx} {h['sector']} [{h['detector']}] score={h['score']} ood={h.get('sector_anomaly_score', 0)} {h['lat']}, {h['lng']} ~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg tpi={h['tpi_m']}m")


if __name__ == "__main__":
    run_batch9()
