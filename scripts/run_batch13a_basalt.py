"""
Terra Incognita v7.0 — Batch 13A Basalt Monument & Desert-Kite Swarm Scout (20 Fresh Sectors).
6-Channel Orbital Fusion Sweep + Basalt-Ring Matched Filter:
  1. ArcGIS World Imagery (z=17, radius=3 -> 49 tiles/sector = 980 raw tiles)
  2. AWS Terrarium DEM (z=14)
  3. ArcGIS World Transportation Road Mask (z=14)
  4. Basalt-Ring Matched Filter + HoughKite+FFT Detector + ExG vegetation filter
  5. Sector-Relative OOD Rarity Ranker (18-D MAD z-score) with HSV cirrus/cloud pre-gate
  6. ESA Sentinel-2 Cloudless (z=13) cross-sensor persistence verification
"""
import json
import math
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
    tile_pixel_to_latlng,
    mpp,
    decode_terrarium_dem,
    decode_civ_distance_m,
    analyze_tile_v5,
    score_sector_ood,
    render_5panel_sheet,
)

BATCH13A_SECTORS = [
    # 1. Jordan Harrat al-Sham (10 fresh sectors: 31.65-32.75N, 37.15-38.35E)
    # Avoiding all prior finds: 31.9496/37.4523, 31.9281/37.5110, 32.6178/37.9448, 31.9487/37.3439, 32.4275/37.2313
    # Avoiding all prior B8/B12A sectors
    {"name": "B13A_Jordan_Wisad_North_Qa", "lat": 32.025, "lng": 37.475, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Wisad_East_Harra", "lat": 31.965, "lng": 37.615, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Azraq_NE_Basalt", "lat": 31.975, "lng": 37.220, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Qattafi_West_Mesa", "lat": 31.865, "lng": 37.285, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Qattafi_SE_Flats", "lat": 31.715, "lng": 37.580, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Shubayka_East_Qa", "lat": 32.435, "lng": 37.365, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Shubayka_North_Rim", "lat": 32.545, "lng": 37.275, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Burqu_South_Basalt", "lat": 32.495, "lng": 37.935, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Burqu_NE_Harra", "lat": 32.705, "lng": 38.055, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Jordan_Khashabiyeh_N_Harra", "lat": 31.735, "lng": 37.345, "z": 17, "mode": "arch", "radius": 3},
    # 2. Saudi Harrat Khaybar / Uwayrid / Ithnayn / Kishb (10 fresh sectors: 23.0-27.2N, 37.4-41.5E)
    {"name": "B13A_Saudi_Khaybar_Central_Lava", "lat": 25.785, "lng": 39.965, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Khaybar_South_Harra", "lat": 25.385, "lng": 39.845, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Khaybar_SW_Flats", "lat": 25.495, "lng": 39.465, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Khaybar_NE_Qa", "lat": 26.065, "lng": 40.285, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Uwayrid_North_Lava", "lat": 27.085, "lng": 37.520, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Uwayrid_SE_Rim", "lat": 26.465, "lng": 37.895, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Ithnayn_North_Harra", "lat": 26.645, "lng": 40.195, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Ithnayn_East_Flats", "lat": 26.325, "lng": 40.525, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Kishb_North_Basalt", "lat": 23.245, "lng": 41.225, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B13A_Saudi_Kishb_West_Playa", "lat": 23.115, "lng": 41.035, "z": 17, "mode": "arch", "radius": 3},
]


def is_cloudy_hsv(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 25)).mean()) > 0.15


def detect_basalt_ring(sector_name, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux=14, fft_global=1.0):
    """
    Basalt-Ring Matched Filter:
    Detects high-contrast closed dark stone perimeters:
      - area 80-4500 px, circularity >= 0.45
      - bright interior (mean_L_inner - mean_L_ring >= 18) OR dark stone wall ring on pale mudflat
      - civ_dist_m >= 140, slope <= 12 deg, ExG p85 <= 0.055
    """
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None

    lat_c, lng_c = tile_pixel_to_latlng(tx, ty, 128, 128, z)
    px_m = mpp(lat_c, z)

    # Vegetation gate
    b_ch, g_ch, r_ch = cv2.split(bgr.astype(np.float32))
    exg = (2.0 * g_ch - r_ch - b_ch) / (r_ch + g_ch + b_ch + 1.0)
    if float(np.percentile(exg, 85)) > 0.055:
        return None

    # DEM slope / elev / TPI
    elev_grid = slope_grid = tpi_grid = None
    if dem_bytes:
        dem_full = decode_terrarium_dem(dem_bytes)
        if dem_full is not None:
            scale = 2 ** (z - z_aux)
            sub_size = 256 // scale
            x0, y0 = (tx % scale) * sub_size, (ty % scale) * sub_size
            dem_mpp = mpp(lat_c, z_aux)
            gx = cv2.Sobel(dem_full, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * dem_mpp)
            gy = cv2.Sobel(dem_full, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * dem_mpp)
            slope_full = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy)))
            tpi_full = dem_full - cv2.GaussianBlur(dem_full, (15, 15), 0)
            elev_grid = cv2.resize(dem_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)
            slope_grid = cv2.resize(slope_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)
            tpi_grid = cv2.resize(tpi_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)

    # Civ mask
    civ_dist_grid = None
    if civ_bytes:
        civ_full = decode_civ_distance_m(civ_bytes, lat_c, z_aux)
        if civ_full is not None:
            scale = 2 ** (z - z_aux)
            sub_size = 256 // scale
            x0, y0 = (tx % scale) * sub_size, (ty % scale) * sub_size
            civ_dist_grid = cv2.resize(civ_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    L_u8 = lab[:, :, 0]
    L_blur = cv2.GaussianBlur(L, (31, 31), 0)

    candidates = []

    # Mode 1: Dark stone wall ring enclosing a hole (RETR_CCOMP topological hole detector)
    dark_wall = (L < (L_blur - 10.0)).astype(np.uint8) * 255
    dark_wall = cv2.morphologyEx(dark_wall, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(dark_wall, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours):
            parent = hier[idx][3]
            if parent != -1:  # interior hole surrounded by dark wall
                candidates.append((cnt, "dark_ring_hole"))

    # Mode 2: Bright cleared interior surrounded by darker stone perimeter
    bright_mask = cv2.adaptiveThreshold(
        L_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -12
    )
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    b_cnts, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in b_cnts:
        candidates.append((cnt, "bright_interior"))

    best_hit = None
    k9 = np.ones((9, 9), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    k19 = np.ones((19, 19), np.uint8)

    for cnt, ctype in candidates:
        area = cv2.contourArea(cnt)
        if area < 80.0 or area > 4500.0:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 28.0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.45:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        if cx < 14 or cx > 242 or cy < 14 or cy > 242:
            continue
        # Reject extreme aspect ratios (linear gullies/tracks)
        aspect = max(w, h) / max(1.0, min(w, h))
        if aspect > 2.6:
            continue

        civ_m = float(civ_dist_grid[cy, cx]) if civ_dist_grid is not None else 9999.0
        if civ_m < 140.0:
            continue
        slope_deg = float(slope_grid[cy, cx]) if slope_grid is not None else 0.0
        if slope_deg > 12.0:
            continue
        elev_m = float(elev_grid[cy, cx]) if elev_grid is not None else 0.0
        tpi_m = float(tpi_grid[cy, cx]) if tpi_grid is not None else 0.0

        # Build masks
        inner_mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.drawContours(inner_mask, [cnt], -1, 255, -1)
        ring_mask = cv2.dilate(inner_mask, k9) - cv2.dilate(inner_mask, k3)
        outer_mask = cv2.dilate(inner_mask, k19) - cv2.dilate(inner_mask, k9)

        inner_vals = L[inner_mask > 0]
        ring_vals = L[ring_mask > 0]
        outer_vals = L[outer_mask > 0]
        if inner_vals.size < 40 or ring_vals.size < 30 or outer_vals.size < 40:
            continue

        mean_L_inner = float(inner_vals.mean())
        mean_L_ring = float(ring_vals.mean())
        mean_L_outer = float(outer_vals.mean())
        contrast_in = mean_L_inner - mean_L_ring
        contrast_out = mean_L_outer - mean_L_ring

        # Continuity check: dark perimeter must actually surround the interior
        dark_frac = float((ring_vals < (mean_L_inner - 10.0)).mean())

        # Gate: bright interior (contrast_in >= 18) OR dark stone wall ring on pale mudflat
        is_bright_enclosure = (contrast_in >= 18.0 and dark_frac >= 0.60)
        is_mudflat_ring = (contrast_in >= 12.0 and contrast_out >= 14.0 and dark_frac >= 0.55)
        if not (is_bright_enclosure or is_mudflat_ring):
            continue

        # Local vegetation check around ROI
        roi_exg = exg[max(0, y - 4):min(256, y + h + 4), max(0, x - 4):min(256, x + w + 4)]
        if float(np.percentile(roi_exg, 85)) > 0.055:
            continue

        diam_m = 2.0 * math.sqrt(area / math.pi) * px_m
        # Score rewards circularity, ring contrast, perimeter continuity, and true ring-on-mudflat dip
        ring_bonus = 10.0 if is_mudflat_ring else 0.0
        hole_bonus = 6.0 if ctype == "dark_ring_hole" else 0.0
        flat_bonus = max(0.0, (10.0 - slope_deg) * 0.7)
        score = min(
            98.5,
            30.0
            + min(28.0, contrast_in * 0.75)
            + circ * 20.0
            + dark_frac * 10.0
            + ring_bonus
            + hole_bonus
            + flat_bonus,
        )

        if best_hit is None or score > best_hit["score"]:
            lat_h, lng_h = tile_pixel_to_latlng(tx, ty, cx, cy, z)
            best_hit = {
                "sector": sector_name,
                "mode": "arch",
                "detector": "Basalt-Ring",
                "ring_type": "mudflat_ring" if is_mudflat_ring else "bright_enclosure",
                "score": round(score, 1),
                "lat": round(lat_h, 6),
                "lng": round(lng_h, 6),
                "z": z,
                "tx": tx,
                "ty": ty,
                "cx": cx,
                "cy": cy,
                "diam_m": round(diam_m, 1),
                "area_px": round(area, 0),
                "circularity": round(circ, 2),
                "contrast_L": round(contrast_in, 1),
                "outer_contrast_L": round(contrast_out, 1),
                "dark_frac": round(dark_frac, 2),
                "elev_m": round(elev_m, 1),
                "slope_deg": round(slope_deg, 1),
                "tpi_m": round(tpi_m, 2),
                "civ_dist_m": round(min(9999.0, civ_m), 0),
                "fft_aniso": round(fft_global, 2),
                "bbox": [int(x), int(y), int(w), int(h)],
            }

    return best_hit


def analyze_tile_b13a(payload):
    """Runs standard v5 analysis (HoughKite+FFT + 18-D OOD embedding) + Basalt-Ring Matched Filter."""
    res = analyze_tile_v5(payload)
    if res is None:
        return None
    sector_name, mode, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux = payload
    ring_hit = detect_basalt_ring(
        sector_name, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux, res["fft_aniso"]
    )
    res["ring_hit"] = ring_hit
    return res


def run_batch13a(out_dir="/tmp/terra_v7/out_b13a", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH13A_SECTORS:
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
        for res in pex.map(analyze_tile_b13a, payloads, chunksize=16):
            if res is not None:
                tile_records.append(res)

    ood_hits = score_sector_ood(tile_records)
    ood_map = {r["key"]: r.get("rarity_z", 0.0) for r in tile_records}

    best_ring = {}
    best_hough = {}
    for r in tile_records:
        rh = r.get("ring_hit")
        if rh is not None:
            rh["rarity_z"] = ood_map.get(r["key"], 0.0)
            if rh["sector"] not in best_ring or rh["score"] > best_ring[rh["sector"]]["score"]:
                best_ring[rh["sector"]] = rh
        hh = r.get("hit")
        if hh is not None:
            hh["rarity_z"] = ood_map.get(r["key"], 0.0)
            if hh["sector"] not in best_hough or hh["score"] > best_hough[hh["sector"]]["score"]:
                best_hough[hh["sector"]] = hh

    # Select balanced top audit hits: up to 10 Basalt-Ring, up to 4 HoughKite+FFT, up to 4 OOD-Rarity
    top_rings = sorted(best_ring.values(), key=lambda x: x["score"], reverse=True)[:10]
    used_tiles = {(h["z"], h["tx"], h["ty"]) for h in top_rings}
    top_hough = [
        h for h in sorted(best_hough.values(), key=lambda x: x["score"], reverse=True)
        if (h["z"], h["tx"], h["ty"]) not in used_tiles
    ][:4]
    used_tiles.update((h["z"], h["tx"], h["ty"]) for h in top_hough)
    top_ood = [
        h for h in ood_hits
        if (h["z"], h["tx"], h["ty"]) not in used_tiles and h["slope_deg"] <= 12.0
    ][:4]

    all_top = top_rings + top_hough + top_ood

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

    audit_path = os.path.join(out_dir, "b13a_audit.jpg")
    if all_top:
        render_5panel_sheet(
            all_top,
            opt_cache,
            dem_cache,
            civ_cache,
            s2_cache,
            audit_path,
            "TERRA INCOGNITA v7.0 — BATCH 13A BASALT MONUMENT & DESERT-KITE SWARM (BASALT-RING + HOUGH + OOD + S2)",
        )

    summary = {
        "engine_version": "5.0-fusion-b13a-basalt-ring",
        "sectors_scanned": len(BATCH13A_SECTORS),
        "optical_tiles_requested": len(opt_tasks),
        "optical_tiles_valid": len(opt_cache),
        "clouds_filtered": clouds_filtered,
        "dem_tiles_valid": len(dem_cache),
        "civ_mask_tiles_valid": len(civ_cache),
        "sentinel2_tiles_verified": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "sectors_with_basalt_ring_hits": len(best_ring),
        "sectors_with_hough_hits": len(best_hough),
        "total_ood_hits": len(ood_hits),
        "hits": all_top,
    }
    with open(os.path.join(out_dir, "summary_b13a.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "hits"}, indent=2))
    print(f"\nTop Batch 13A Audit Hits ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        extra = ""
        if h["detector"] == "Basalt-Ring":
            extra = f" type={h['ring_type']} circ={h['circularity']} dL={h['contrast_L']}/{h['outer_contrast_L']} df={h['dark_frac']}"
        print(
            f" #{idx:02d} {h['sector']} [{h['detector']}] score={h['score']} "
            f"ood={h.get('rarity_z', 0)} ({h['lat']:.6f}, {h['lng']:.6f}) "
            f"~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg "
            f"tpi={h['tpi_m']}m civ={h['civ_dist_m']}m fft={h['fft_aniso']}{extra}"
        )


if __name__ == "__main__":
    run_batch13a()
