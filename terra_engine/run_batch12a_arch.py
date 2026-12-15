"""
Terra Incognita v7.0 — Batch 12A Archaeology Swarm Scout (20 Fresh Sectors).
6-Channel Orbital Fusion Sweep:
  1. ArcGIS World Imagery (z=17, radius=3 -> 49 tiles/sector)
  2. AWS Terrarium DEM (z=14)
  3. ArcGIS World Transportation Road Mask (z=14)
  4. HoughKite+FFT Detector + ExG vegetation filter
  5. Sector-Relative OOD Rarity Ranker (18-D MAD z-score) with HSV cirrus/cloud pre-gate
  6. ESA Sentinel-2 Cloudless (z=13) cross-sensor persistence verification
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
    fetch_optical_tile,
    fetch_dem_tile,
    fetch_civ_tile,
    fetch_s2_tile,
    latlng_to_tile,
    analyze_tile_v5,
    score_sector_ood,
    render_5panel_sheet,
)

BATCH12A_SECTORS = [
    # 1. Jordan Black Desert / Harrat al-Sham (6 sectors, 31.7-32.7N, 37.1-38.4E)
    {"name": "B12A_Jordan_Safawi_NE_Kites", "lat": 32.285, "lng": 37.390, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Jordan_Burqu_West_Basalt", "lat": 32.585, "lng": 37.720, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Jordan_Qattafi_South", "lat": 31.810, "lng": 37.490, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Jordan_Dhuweila_East", "lat": 32.115, "lng": 37.780, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Jordan_Ruwayshid_NW", "lat": 32.510, "lng": 38.120, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Jordan_Jawa_SE_Harra", "lat": 32.310, "lng": 37.145, "z": 17, "mode": "arch", "radius": 3},
    # 2. Saudi Arabia Harrat Khaybar / Uwayrid / Al-Ula / Ithnayn (6 sectors, 25.5-27.2N, 37.5-40.3E)
    {"name": "B12A_Saudi_Khaybar_NW_Gates", "lat": 25.980, "lng": 39.620, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Saudi_Ithnayn_West", "lat": 26.420, "lng": 40.180, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Saudi_Ithnayn_South", "lat": 26.180, "lng": 40.080, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Saudi_Uwayrid_Central", "lat": 26.860, "lng": 37.680, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Saudi_AlUla_NE_Mustatil", "lat": 26.920, "lng": 38.240, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Saudi_Khaybar_East_Kites", "lat": 25.740, "lng": 40.210, "z": 17, "mode": "arch", "radius": 3},
    # 3. Sahara Neolithic Keyhole & Crescent Belts (4 sectors)
    {"name": "B12A_Algeria_Fadnoun_North", "lat": 26.440, "lng": 8.480, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Algeria_Tassili_S_Crescent", "lat": 25.380, "lng": 9.240, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Niger_Air_North_Tombs", "lat": 19.220, "lng": 9.140, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Mauritania_Adrar_East", "lat": 20.780, "lng": -12.460, "z": 17, "mode": "arch", "radius": 3},
    # 4. Atacama / Peruvian High Desert Caravan Ruins & Geoglyphs (4 sectors, -14.6 to -20.8S, -69.2 to -75.4W)
    {"name": "B12A_Peru_Palpa_North_Pampa", "lat": -14.615, "lng": -75.240, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Peru_Nazca_West_Trapezoid", "lat": -14.760, "lng": -75.340, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Chile_Atacama_Tiliviche", "lat": -19.560, "lng": -69.920, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B12A_Chile_Atacama_ChugChug", "lat": -20.760, "lng": -69.420, "z": 17, "mode": "arch", "radius": 3},
]


def is_cloudy_hsv(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 25)).mean()) > 0.15


def run_batch12a(out_dir="/tmp/terra_v7/out_b12a", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH12A_SECTORS:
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
                if is_cloudy_hsv(d):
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

    arch_hits = sorted(best_cv.values(), key=lambda x: x["score"], reverse=True)[:10]
    top_ood = [h for h in ood_hits if h["sector"] not in best_cv][:6]
    all_top = arch_hits + top_ood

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

    audit_path = os.path.join(out_dir, "b12a_audit.jpg")
    if all_top:
        render_5panel_sheet(
            all_top,
            opt_cache,
            dem_cache,
            civ_cache,
            s2_cache,
            audit_path,
            "TERRA INCOGNITA v7.0 — BATCH 12A ARCHAEOLOGY SWARM (6-CH CLOUD-GATED + OOD + SENTINEL-2)",
        )

    summary = {
        "engine_version": "5.0-fusion-b12a",
        "sectors_scanned": len(BATCH12A_SECTORS),
        "optical_tiles_valid": len(opt_cache),
        "clouds_filtered": clouds_filtered,
        "dem_tiles_valid": len(dem_cache),
        "civ_mask_tiles_valid": len(civ_cache),
        "sentinel2_tiles_verified": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "total_cv_sectors_with_hits": len(best_cv),
        "total_ood_hits": len(ood_hits),
        "hits": all_top,
    }
    with open(os.path.join(out_dir, "summary_b12a.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "hits"}, indent=2))
    print(f"\nTop Batch 12A Audit Hits ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        print(
            f" #{idx:02d} {h['sector']} [{h['detector']}] score={h['score']} "
            f"ood={h.get('rarity_z', 0)} ({h['lat']:.6f}, {h['lng']:.6f}) "
            f"~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg "
            f"tpi={h['tpi_m']}m civ={h['civ_dist_m']}m fft={h['fft_aniso']}"
        )


if __name__ == "__main__":
    run_batch12a()
