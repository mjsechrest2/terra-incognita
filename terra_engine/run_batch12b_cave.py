"""
Terra Incognita v7.0 — Batch 12B Speleology & Karst Swarm Scout (20-Sector Cave/Karst Sweep).
Targets: Nullarbor Limestone Karst Plain (6), Central Iceland Volcanic Lava-Tube Belts (6),
Oman Dhofar / Jabal Samhan / Selma / Jabal Qamar Karst Plateaus (4),
and Mexico Yucatán / Quintana Roo / Campeche Karst Cenote Interior (4).
Includes HSV cirrus/cloud rejection gate ((V > 185) & (S < 25)).mean() > 0.15 prior to OOD scoring.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, "/tmp/terra_v5/engine")
from fusion_engine_v5 import (
    fetch_optical_tile, fetch_dem_tile, fetch_civ_tile, fetch_s2_tile,
    latlng_to_tile, analyze_tile_v5, score_sector_ood, render_5panel_sheet,
)

BATCH12B_SECTORS = [
    # 1. Australia Nullarbor Limestone Karst Plain (6 sectors: -31.1 to -32.1°S, 125.2 to 129.5°E)
    {"name": "B12B_Nullarbor_Mundrabilla_W", "lat": -31.780, "lng": 127.620, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Nullarbor_Reid_South", "lat": -31.280, "lng": 128.920, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Nullarbor_NullarborRH_NW", "lat": -31.360, "lng": 129.340, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Nullarbor_Caiguna_East", "lat": -32.020, "lng": 125.780, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Nullarbor_Haig_South", "lat": -31.460, "lng": 126.480, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Nullarbor_Madura_NW", "lat": -31.520, "lng": 126.860, "z": 16, "mode": "cave", "radius": 3},
    # 2. Central Iceland Volcanic Lava-Tube Belts (6 sectors: 63.9–65.8°N, -16.3 to -19.5°W)
    {"name": "B12B_Iceland_Odadahraun_N", "lat": 65.340, "lng": -16.980, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Iceland_Askja_SE_Lava", "lat": 64.980, "lng": -16.480, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Iceland_Bardarbunga_NW", "lat": 64.760, "lng": -17.740, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Iceland_Krafla_SW_Flows", "lat": 65.640, "lng": -16.860, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Iceland_Laki_NE_Fissure", "lat": 64.110, "lng": -18.080, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Iceland_Hekla_North_Lava", "lat": 64.060, "lng": -19.420, "z": 16, "mode": "cave", "radius": 3},
    # 3. Oman Dhofar / Jabal Samhan / Selma / Jabal Qamar Karst Plateaus (4 sectors: 16.8–23.0°N, 53.5–59.2°E)
    {"name": "B12B_Oman_Samhan_Central_Karst", "lat": 17.140, "lng": 54.680, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Oman_Dhofar_TawiAtayr_N", "lat": 17.180, "lng": 54.560, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Oman_Selma_Plateau_E", "lat": 22.860, "lng": 59.140, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Oman_Qamar_East_Karst", "lat": 16.920, "lng": 53.780, "z": 16, "mode": "cave", "radius": 3},
    # 4. Mexico Yucatán / Quintana Roo / Campeche Karst Cenote Interior (4 sectors: 19.6–20.9°N, -87.9 to -89.8°W)
    {"name": "B12B_Mexico_Yucatan_Valladolid_S", "lat": 20.540, "lng": -88.240, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Mexico_Yucatan_Cuzama_E", "lat": 20.720, "lng": -89.260, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Mexico_QRoo_Coba_West", "lat": 20.480, "lng": -87.940, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B12B_Mexico_Campeche_Hopelchen_N", "lat": 19.860, "lng": -89.640, "z": 16, "mode": "cave", "radius": 3},
]


def is_cloudy_cirrus(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 25)).mean()) > 0.15


def run_batch12b(out_dir="/tmp/terra_v7/out_b12b", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH12B_SECTORS:
        z, rad = s["z"], s.get("radius", 3)
        cx, cy = latlng_to_tile(s["lat"], s["lng"], z)
        scale14 = 2 ** (z - 14)
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                tx, ty = cx + dx, cy + dy
                opt_tasks.append((z, tx, ty))
                sector_meta[(z, tx, ty)] = (s["name"], s["mode"])
                aux_keys.add((14, tx // scale14, ty // scale14))

    dem_cache, civ_cache = {}, {}
    with ThreadPoolExecutor(max_workers=32) as ex:
        for z, x, y, d in ex.map(fetch_dem_tile, list(aux_keys)):
            if d:
                dem_cache[(z, x, y)] = d
        for z, x, y, d in ex.map(fetch_civ_tile, list(aux_keys)):
            if d:
                civ_cache[(z, x, y)] = d

    opt_cache = {}
    clouds_filtered = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for z, x, y, d in ex.map(fetch_optical_tile, opt_tasks):
            if d:
                if is_cloudy_cirrus(d):
                    clouds_filtered += 1
                else:
                    opt_cache[(z, x, y)] = d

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
    ood_map = {r["key"]: r.get("rarity_z", 0.0) for r in tile_records}

    best_cv = {}
    for r in tile_records:
        h = r["hit"]
        if h is not None:
            h["rarity_z"] = ood_map.get(r["key"], 0.0)
            if h["sector"] not in best_cv or h["score"] > best_cv[h["sector"]]["score"]:
                best_cv[h["sector"]] = h

    cave_hits = sorted(best_cv.values(), key=lambda x: x["score"], reverse=True)[:10]
    top_ood = [h for h in ood_hits if h["sector"] not in best_cv][:6]
    all_top = cave_hits + top_ood

    s2_keys = set()
    for h in all_top:
        sc13 = 2 ** (h["z"] - 13)
        s2_keys.add((13, h["tx"] // sc13, h["ty"] // sc13))
    s2_cache = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for z, x, y, d in ex.map(fetch_s2_tile, list(s2_keys)):
            if d:
                s2_cache[(z, x, y)] = d

    t_total = time.time() - t_start

    if all_top:
        render_5panel_sheet(
            all_top, opt_cache, dem_cache, civ_cache, s2_cache,
            os.path.join(out_dir, "b12b_audit.jpg"),
            "TERRA INCOGNITA v7.0 — BATCH 12B SPELEOLOGY & KARST 6-CHANNEL AUDIT + SENTINEL-2",
        )

    summary = {
        "engine_version": "7.0-Batch12B-Cave",
        "sectors_scanned": len(BATCH12B_SECTORS),
        "optical_tiles_valid": len(opt_cache),
        "clouds_filtered": clouds_filtered,
        "dem_tiles_valid": len(dem_cache),
        "civ_mask_tiles_valid": len(civ_cache),
        "sentinel2_tiles_verified": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "cave_hits_count": len(cave_hits),
        "ood_hits_count": len(top_ood),
        "hits": all_top,
    }
    with open(os.path.join(out_dir, "summary_b12b.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "hits"}, indent=2))
    print(f"Top Batch 12B Hits ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        print(
            f" #{idx} {h['sector']} [{h['detector']}] score={h['score']} ood={h.get('rarity_z', 0)} "
            f"{h['lat']}, {h['lng']} ~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg "
            f"tpi={h['tpi_m']}m civ={h['civ_dist_m']}m"
        )


if __name__ == "__main__":
    run_batch12b(out_dir="/tmp/terra_v7/out_b12b", workers=48)
