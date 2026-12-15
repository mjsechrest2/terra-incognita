"""
Terra Incognita v6.2 — Batch 11 Global Frontier Sweep (180 Sectors).
Targets: Mongolian/Kazakh Bronze-Age Khirigsuur Stone Rings & Geoglyphs,
Andean Pre-Inca Pukara Hilltop Fortresses, Arabian Basalt Wheels & Mustatils,
and Uncharted Karst / Lava-Tube Belts (Laki, Oman, Nullarbor, Socotra, Campeche).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

sys.path.insert(0, "/tmp/terra_v5/engine")
sys.path.insert(0, "/tmp/terra_v6/engine")
from fusion_engine_v5 import (
    fetch_optical_tile, fetch_dem_tile, fetch_civ_tile, fetch_s2_tile,
    latlng_to_tile, analyze_tile_v5, score_sector_ood, render_5panel_sheet,
)
from run_batch10 import is_cloudy

BATCH11_SECTORS = [
    # 1. Mongolian / Kazakh Steppe Bronze-Age Khirigsuurs & Steppe Geoglyphs
    {"name": "B11_Mongolia_Arkhangai_Rings", "lat": 47.620, "lng": 101.420, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Mongolia_Khovsgol_S_Mounds", "lat": 49.480, "lng": 100.240, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Mongolia_GobiAltai_Steppe", "lat": 45.840, "lng": 96.320, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Kazakhstan_Turgay_Steppe", "lat": 50.140, "lng": 65.420, "z": 16, "mode": "arch", "radius": 3},
    # 2. Andean Pre-Inca Pukaras & Altiplano Stone Enclosures
    {"name": "B11_Peru_Puno_Altiplano_N", "lat": -15.240, "lng": -70.380, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Bolivia_Oruro_Pukara_W", "lat": -18.420, "lng": -67.640, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Peru_Arequipa_HighDesert", "lat": -16.120, "lng": -72.180, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Chile_Atacama_Salado_E", "lat": -21.460, "lng": -68.920, "z": 17, "mode": "arch", "radius": 3},
    # 3. Arabian & Levantine Basalt Wheels, Keyhole Pendants & Mustatils
    {"name": "B11_Saudi_Khaybar_NE_Wheels", "lat": 25.920, "lng": 40.040, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Saudi_Khaybar_SE_Pendants", "lat": 25.480, "lng": 40.120, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Saudi_Uwayrid_N_Mustatil", "lat": 27.080, "lng": 37.540, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Saudi_Rahat_East_Basalt", "lat": 23.620, "lng": 40.280, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Jordan_Azraq_South_Kites", "lat": 31.680, "lng": 37.420, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B11_Jordan_Wisad_North_Basalt", "lat": 32.040, "lng": 37.560, "z": 17, "mode": "arch", "radius": 3},
    # 4. Uncharted Karst Caves, Cenotes & Volcanic Lava-Tube Skylights
    {"name": "B11_Iceland_Laki_LavaTubes", "lat": 64.020, "lng": -18.240, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B11_Iceland_Skaftareld_S", "lat": 63.840, "lng": -18.180, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B11_Nullarbor_Eucla_West", "lat": -31.580, "lng": 128.320, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B11_Nullarbor_Forrest_E", "lat": -31.220, "lng": 128.440, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B11_Oman_Samhan_East_Karst", "lat": 17.340, "lng": 54.920, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B11_Yemen_Socotra_Limestone", "lat": 12.480, "lng": 54.020, "z": 16, "mode": "cave", "radius": 3},
]


def run_batch11(out_dir="/tmp/terra_v6/out_b11", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH11_SECTORS:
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
            os.path.join(out_dir, "b11_audit.jpg"),
            "TERRA INCOGNITA v6.2 — BATCH 11 6-CHANNEL CLOUD-GATED + OOD + SENTINEL-2 AUDIT",
        )

    summary = {
        "engine_version": "6.2-Singularity",
        "sectors_scanned": len(BATCH11_SECTORS),
        "optical_tiles_valid": len(opt_cache),
        "cloud_tiles_filtered": cloud_skipped,
        "dem_tiles_valid": len(dem_cache),
        "civ_mask_tiles_valid": len(civ_cache),
        "sentinel2_tiles_verified": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "hits": all_top,
    }
    with open(os.path.join(out_dir, "summary_b11.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "hits"}, indent=2))
    print(f"Top Batch 11 Hits ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        print(f" #{idx} {h['sector']} [{h['detector']}] score={h['score']} ood={h.get('rarity_z',0)} {h['lat']}, {h['lng']} ~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg tpi={h['tpi_m']}m")


if __name__ == "__main__":
    run_batch11()
