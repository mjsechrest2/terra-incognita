"""
Terra Incognita v6.1 — Batch 10 Landmark 160-Sector Sweep.
Targets: Amazonian Geoglyphs (Acre/Beni), Saharan Keyhole Tombs & Wheels (Fadnoun/Air/Tiris),
Arabian Desert Kites & Mustatils, and Uncharted Karst/Lava-Tube Belts.
Includes v6.1 White-Cloud Rejection Gate (L>225 & S<25) prior to OOD scoring.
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

BATCH10_SECTORS = [
    # 1. Amazonian Pre-Columbian Geoglyphs & Ring Ditches (Acre / Beni)
    {"name": "B10_Brazil_Acre_Geoglyph_W", "lat": -9.980, "lng": -67.420, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Brazil_Acre_BocaAcre_S", "lat": -9.420, "lng": -67.180, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Bolivia_Beni_Moxos_N", "lat": -13.680, "lng": -64.840, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B10_Bolivia_Riberalta_E", "lat": -11.140, "lng": -65.720, "z": 16, "mode": "arch", "radius": 3},
    # 2. Saharan Neolithic Keyhole Tombs, Antenna Monuments & Stone Rings
    {"name": "B10_Algeria_Fadnoun_Keyholes", "lat": 26.285, "lng": 8.720, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Algeria_Tassili_Ajjer_E", "lat": 25.680, "lng": 9.480, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Niger_Air_East_Tombs", "lat": 18.840, "lng": 9.320, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B10_Mauritania_Tiris_Monuments", "lat": 22.860, "lng": -12.340, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B10_WSahara_Tifariti_Rings", "lat": 26.180, "lng": -10.520, "z": 16, "mode": "arch", "radius": 3},
    # 3. Arabian & Levantine Basalt Desert Kites, Wheels & Mustatils
    {"name": "B10_Jordan_Wisad_FarEast", "lat": 31.915, "lng": 37.620, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Jordan_Burqu_North_Kites", "lat": 32.720, "lng": 37.980, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Saudi_Khaybar_Center_Gates", "lat": 25.695, "lng": 39.965, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Saudi_AlUla_South_Mustatil", "lat": 26.380, "lng": 38.220, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B10_Saudi_Harrat_Kishb_N", "lat": 23.040, "lng": 41.380, "z": 16, "mode": "arch", "radius": 3},
    # 4. Uncharted Karst Sinkholes, Blowholes & Lava-Tube Skylights
    {"name": "B10_Nullarbor_Rawlinna_S", "lat": -31.340, "lng": 125.420, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B10_Nullarbor_Loongana_Karst", "lat": -31.180, "lng": 127.080, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B10_Iceland_Kverkfjoll_Lava", "lat": 64.795, "lng": -16.540, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B10_Iceland_Askja_West_Tube", "lat": 65.060, "lng": -16.920, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B10_Oman_Qamar_Karst_Plateau", "lat": 16.820, "lng": 53.540, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B10_Mexico_QuintanaRoo_Cenote", "lat": 20.420, "lng": -87.840, "z": 16, "mode": "cave", "radius": 3},
]


def is_cloudy(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Cloud pixels: very bright (V > 225) and desaturated (S < 28)
    cloud_frac = float(((hsv[:, :, 2] > 225) & (hsv[:, :, 1] < 28)).mean())
    return cloud_frac > 0.12


def run_batch10(out_dir="/tmp/terra_v6/out_b10", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH10_SECTORS:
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
    cloud_skipped = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for z, x, y, d in ex.map(fetch_optical_tile, opt_tasks):
            if d:
                if is_cloudy(d):
                    cloud_skipped += 1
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

    cave_hits = sorted([h for h in best_cv.values() if h["mode"] == "cave"], key=lambda x: x["score"], reverse=True)[:5]
    arch_hits = sorted([h for h in best_cv.values() if h["mode"] == "arch"], key=lambda x: x["score"], reverse=True)[:5]
    top_ood = [h for h in ood_hits if h["sector"] not in best_cv][:6]
    all_top = cave_hits + arch_hits + top_ood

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
            os.path.join(out_dir, "b10_audit.jpg"),
            "TERRA INCOGNITA v6.1 — BATCH 10 6-CHANNEL CLOUD-GATED + OOD + SENTINEL-2 AUDIT",
        )

    summary = {
        "engine_version": "6.1-Singularity",
        "sectors_scanned": len(BATCH10_SECTORS),
        "optical_tiles_valid": len(opt_cache),
        "cloud_tiles_filtered": cloud_skipped,
        "dem_tiles_valid": len(dem_cache),
        "civ_mask_tiles_valid": len(civ_cache),
        "sentinel2_tiles_verified": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "hits": all_top,
    }
    with open(os.path.join(out_dir, "summary_b10.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "hits"}, indent=2))
    print(f"Top Batch 10 Hits ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        print(f" #{idx} {h['sector']} [{h['detector']}] score={h['score']} ood={h.get('rarity_z',0)} {h['lat']}, {h['lng']} ~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg tpi={h['tpi_m']}m")


if __name__ == "__main__":
    run_batch10()
