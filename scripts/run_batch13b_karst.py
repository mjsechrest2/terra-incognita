"""
Terra Incognita v7.0 — Batch 13B Deep Karst & Lava-Tube Swarm Scout (20-Sector 6-Channel Sweep).
Targets:
  - Central Iceland Volcanic Lava-Tube Fields (8 sectors: Hallmundarhraun, Eldgjá, Ódáðahraun, Krafla, Bárðarbunga, Askja)
  - Nullarbor Limestone Karst Plain, Australia (6 sectors)
  - Oman Dhofar / Jabal Samhan / Selma Karst (4 sectors)
  - Saudi Harrat Khaybar / Al-Ula Lava Tubes (2 sectors)
Includes HSV cirrus/cloud pre-gate ((hsv[:,:,2] > 185) & (hsv[:,:,1] < 25)).mean() <= 0.15.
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

BATCH13B_SECTORS = [
    # 1. Central Iceland Volcanic Lava-Tube Fields (8 sectors: 63.9-65.8°N, -16.2 to -20.8°W)
    {"name": "B13B_Iceland_Hallmundarhraun_W", "lat": 64.785, "lng": -20.520, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Iceland_Hallmundarhraun_E", "lat": 64.815, "lng": -20.280, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Iceland_Eldgja_Central_Tube", "lat": 63.960, "lng": -18.610, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Iceland_Eldgja_NE_Flows", "lat": 64.085, "lng": -18.420, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Iceland_Odadahraun_NW", "lat": 65.245, "lng": -17.160, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Iceland_Krafla_North_Rift", "lat": 65.775, "lng": -16.780, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Iceland_Bardarbunga_W_Troll", "lat": 64.890, "lng": -17.560, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Iceland_Askja_SW_Dyngju", "lat": 64.960, "lng": -17.180, "z": 16, "mode": "cave", "radius": 3},
    # 2. Nullarbor Limestone Karst Plain, Australia (6 sectors: -31.2 to -31.9°S, 126.2 to 129.1°E)
    {"name": "B13B_Nullarbor_Cocklebiddy_E", "lat": -31.840, "lng": 126.420, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Nullarbor_Madura_South", "lat": -31.860, "lng": 127.180, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Nullarbor_Loongana_SE", "lat": -31.380, "lng": 127.420, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Nullarbor_Forrest_SW", "lat": -31.340, "lng": 127.940, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Nullarbor_Eucla_NW", "lat": -31.420, "lng": 128.620, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Nullarbor_Koonalda_SE", "lat": -31.680, "lng": 129.040, "z": 16, "mode": "cave", "radius": 3},
    # 3. Oman Dhofar / Jabal Samhan / Selma Karst (4 sectors: 17.1-22.9°N, 54.4-59.1°E)
    {"name": "B13B_Oman_Samhan_NW_Karst", "lat": 17.380, "lng": 54.520, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Oman_Dhofar_Tayq_West", "lat": 17.160, "lng": 54.840, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Oman_Selma_North_Plateau", "lat": 22.880, "lng": 58.920, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Oman_Selma_South_Doline", "lat": 22.760, "lng": 59.060, "z": 16, "mode": "cave", "radius": 3},
    # 4. Saudi Harrat Khaybar / Al-Ula Lava Tubes (2 sectors: 25.6-26.8°N, 39.7-40.2°E)
    {"name": "B13B_Saudi_Khaybar_Abyad_Tube", "lat": 25.660, "lng": 39.820, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B13B_Saudi_AlUla_Harrat_Uwayrid", "lat": 26.680, "lng": 39.840, "z": 16, "mode": "cave", "radius": 3},
]


def passes_cloud_gate(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 25)).mean()) <= 0.15


def run_batch13b(out_dir="/tmp/terra_v7/out_b13b", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH13B_SECTORS:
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
                if passes_cloud_gate(d):
                    opt_cache[(z, x, y)] = d
                else:
                    clouds_filtered += 1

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
    top_ood = [h for h in ood_hits if h["sector"] not in best_cv][:max(6, 12 - len(cave_hits))]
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
            os.path.join(out_dir, "b13b_audit.jpg"),
            "TERRA INCOGNITA v7.0 — BATCH 13B DEEP KARST & LAVA-TUBE 6-CHANNEL AUDIT + SENTINEL-2",
        )

    summary = {
        "engine_version": "7.0-Batch13B-Karst",
        "sectors_scanned": len(BATCH13B_SECTORS),
        "optical_tiles_requested": len(opt_tasks),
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
    with open(os.path.join(out_dir, "summary_b13b.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "hits"}, indent=2))
    print(f"Top Batch 13B Hits ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        print(
            f" #{idx} {h['sector']} [{h['detector']}] score={h['score']} ood={h.get('rarity_z', 0)} "
            f"{h['lat']}, {h['lng']} ~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg "
            f"tpi={h['tpi_m']}m civ={h['civ_dist_m']}m"
        )


if __name__ == "__main__":
    run_batch13b(out_dir="/tmp/terra_v7/out_b13b", workers=48)
