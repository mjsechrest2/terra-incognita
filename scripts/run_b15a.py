"""
Terra Incognita v7.2 — Batch 15A: Deep Harrat al-Sham & Arabian Basalt-Jellyfish / Desert-Kite Orbital Swarm
20 Brand-New Frontier Sectors (20 x 49 = 980 optical tiles at z=17),
targeted via Sentinel-2 z=11 basalt-qa'a / basalt-playa shoreline contrast mapping.
Writes ALL outputs under /tmp/terra_v7/b15a/ (never /working_dir).
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw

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
)

OUT_DIR = "/tmp/terra_v7/b15a"
EXISTING_GEOJSON = "/tmp/terra_v7/terra_incognita_finds_v72.geojson"

BATCH13A_CENTERS = [
    (32.025, 37.475), (31.965, 37.615), (31.975, 37.220), (31.865, 37.285),
    (31.715, 37.580), (32.435, 37.365), (32.545, 37.275), (32.495, 37.935),
    (32.705, 38.055), (31.735, 37.345), (25.785, 39.965), (25.385, 39.845),
    (25.495, 39.465), (26.065, 40.285), (27.085, 37.520), (26.465, 37.895),
    (26.645, 40.195), (26.325, 40.525), (23.245, 41.225), (23.115, 41.035),
]

BATCH14A_CENTERS = [
    (31.7585, 38.0869), (32.1431, 37.9193), (32.0220, 37.7682), (32.6787, 37.8534),
    (32.2848, 37.9358), (32.2709, 37.2849), (32.5885, 37.8534), (32.2058, 37.9440),
    (31.9731, 38.0374), (32.1710, 38.1033), (26.5197, 40.1797), (26.0469, 39.9628),
    (25.9185, 40.4050), (26.4681, 40.3391), (26.2639, 40.3555), (26.8559, 37.9358),
    (26.6916, 37.9028), (23.8306, 39.7540), (22.9483, 41.1603), (22.9710, 40.5643),
]

# 20 fresh, non-overlapping S2-guided basalt-qa'a & basalt-playa shoreline sectors
# (>= 8.3 km from all prior finds, B13A, and B14A sectors)
BATCH15A_SECTORS = [
    # 1. Eastern Jordan & Southern Syria Harrat al-Sham (10 sectors)
    {"name": "B15A_Burqu_North_Syria_1", "lat": 32.7873, "lng": 37.6831, "z": 17, "mode": "arch", "radius": 3, "region": "Burqu North / Southern Syria Harrat al-Sham"},
    {"name": "B15A_Burqu_North_Syria_2", "lat": 33.0915, "lng": 37.5952, "z": 17, "mode": "arch", "radius": 3, "region": "Burqu North / Southern Syria Harrat al-Sham"},
    {"name": "B15A_Wisad_South_SE",      "lat": 31.6721, "lng": 37.9138, "z": 17, "mode": "arch", "radius": 3, "region": "Wisad South-SE / Black Desert, Jordan"},
    {"name": "B15A_Azraq_NE",            "lat": 32.1570, "lng": 37.2217, "z": 17, "mode": "arch", "radius": 3, "region": "Azraq NE / Harrat al-Sham, Jordan"},
    {"name": "B15A_Safawi_SE",           "lat": 32.1384, "lng": 37.3315, "z": 17, "mode": "arch", "radius": 3, "region": "Al-Safawi SE / Black Desert, Jordan"},
    {"name": "B15A_Qaa_Khanna",          "lat": 31.9149, "lng": 36.9360, "z": 17, "mode": "arch", "radius": 3, "region": "Qa'a Khanna Margin / Harrat al-Sham, Jordan"},
    {"name": "B15A_Ruwayshid_NW_Rim",    "lat": 32.3800, "lng": 38.0347, "z": 17, "mode": "arch", "radius": 3, "region": "Ruwayshid NW / Harrat al-Sham, Jordan"},
    {"name": "B15A_Burqu_NE_Border",     "lat": 32.7411, "lng": 37.9138, "z": 17, "mode": "arch", "radius": 3, "region": "Burqu NE / Jordan-Syria Harrat al-Sham"},
    {"name": "B15A_Syria_Safa_SE",       "lat": 32.9626, "lng": 37.2327, "z": 17, "mode": "arch", "radius": 3, "region": "Al-Safa SE / Southern Syria Harrat al-Sham"},
    {"name": "B15A_Safawi_East_Qa",      "lat": 32.3521, "lng": 37.7820, "z": 17, "mode": "arch", "radius": 3, "region": "Al-Safawi East / Black Desert, Jordan"},
    # 2. Saudi Arabia Harrat al-Harrah, Khaybar, Ithnayn, Kishb, Rahat (10 sectors)
    {"name": "B15A_Harrat_alHarrah_1",   "lat": 31.1470, "lng": 39.3640, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat al-Harrah, Saudi Arabia"},
    {"name": "B15A_Harrat_alHarrah_2",   "lat": 30.4771, "lng": 38.7598, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat al-Harrah, Saudi Arabia"},
    {"name": "B15A_Harrat_alHarrah_3",   "lat": 30.4013, "lng": 39.2651, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat al-Harrah, Saudi Arabia"},
    {"name": "B15A_Harrat_Khaybar_1",    "lat": 26.0272, "lng": 39.5398, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat Khaybar, Saudi Arabia"},
    {"name": "B15A_Harrat_Khaybar_2",    "lat": 25.2149, "lng": 39.9463, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat Khaybar, Saudi Arabia"},
    {"name": "B15A_Harrat_Ithnayn_1",    "lat": 26.6965, "lng": 40.4077, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat Ithnayn, Saudi Arabia"},
    {"name": "B15A_Harrat_Ithnayn_2",    "lat": 26.4116, "lng": 40.4626, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat Ithnayn, Saudi Arabia"},
    {"name": "B15A_Harrat_Kishb",        "lat": 22.6546, "lng": 41.0889, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat Kishb, Saudi Arabia"},
    {"name": "B15A_Harrat_Rahat_1",      "lat": 23.7954, "lng": 39.9463, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat Rahat, Saudi Arabia"},
    {"name": "B15A_Harrat_Rahat_2",      "lat": 23.3523, "lng": 40.3308, "z": 17, "mode": "arch", "radius": 3, "region": "Harrat Rahat, Saudi Arabia"},
]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_exclusion_points():
    pts = []
    if os.path.exists(EXISTING_GEOJSON):
        with open(EXISTING_GEOJSON) as f:
            gj = json.load(f)
        for feat in gj.get("features", []):
            lon, lat = feat["geometry"]["coordinates"]
            pts.append((lat, lon, feat["properties"].get("id", "existing")))
    for i, (lat, lon) in enumerate(BATCH13A_CENTERS, 1):
        pts.append((lat, lon, f"B13A_{i:02d}"))
    for i, (lat, lon) in enumerate(BATCH14A_CENTERS, 1):
        pts.append((lat, lon, f"B14A_{i:02d}"))
    return pts


def verify_sector_separation(excl_pts):
    min_overall = 9999.0
    for i, s in enumerate(BATCH15A_SECTORS):
        for lat2, lon2, label in excl_pts:
            d = haversine_km(s["lat"], s["lng"], lat2, lon2)
            if d < min_overall:
                min_overall = d
            if d < 5.0:
                raise ValueError(f"Sector {s['name']} too close ({d:.2f} km) to {label}")
        for j in range(i + 1, len(BATCH15A_SECTORS)):
            s2 = BATCH15A_SECTORS[j]
            d = haversine_km(s["lat"], s["lng"], s2["lat"], s2["lng"])
            if d < 5.0:
                raise ValueError(f"Sectors {s['name']} & {s2['name']} too close ({d:.2f} km)")
    print(f"[CHECK] All 20 Batch 15A sectors verified >= 5.0 km from all prior finds, B13A & B14A sectors (min dist = {min_overall:.2f} km)")


def is_cloudy_hsv(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 25)).mean()) > 0.15


def detect_basalt_ring(sector_name, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux=14, fft_global=1.0):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None

    lat_c, lng_c = tile_pixel_to_latlng(tx, ty, 128, 128, z)
    px_m = mpp(lat_c, z)

    b_ch, g_ch, r_ch = cv2.split(bgr.astype(np.float32))
    exg = (2.0 * g_ch - r_ch - b_ch) / (r_ch + g_ch + b_ch + 1.0)
    if float(np.percentile(exg, 85)) > 0.055:
        return None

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
    dark_wall = (L < (L_blur - 10.0)).astype(np.uint8) * 255
    dark_wall = cv2.morphologyEx(dark_wall, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(dark_wall, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                candidates.append((cnt, "dark_ring_hole"))

    bright_mask = cv2.adaptiveThreshold(L_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -12)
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
        if area < 100.0 or area > 5000.0:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 32.0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.45:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        if cx < 14 or cx > 242 or cy < 14 or cy > 242:
            continue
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
        dark_frac = float((ring_vals < (mean_L_inner - 10.0)).mean())

        is_bright_enclosure = (contrast_in >= 18.0 and dark_frac >= 0.60)
        is_mudflat_ring = (contrast_in >= 12.0 and contrast_out >= 12.0 and dark_frac >= 0.55)
        if not (is_bright_enclosure or is_mudflat_ring):
            continue

        roi_exg = exg[max(0, y - 4):min(256, y + h + 4), max(0, x - 4):min(256, x + w + 4)]
        if float(np.percentile(roi_exg, 85)) > 0.055:
            continue

        diam_m = 2.0 * math.sqrt(area / math.pi) * px_m
        ring_bonus = 12.0 if is_mudflat_ring else 0.0
        hole_bonus = 7.0 if ctype == "dark_ring_hole" else 0.0
        size_bonus = min(10.0, max(0.0, (diam_m - 14.0) * 0.35))
        flat_bonus = max(0.0, (10.0 - slope_deg) * 0.6)
        score = min(
            98.5,
            24.0
            + min(24.0, contrast_in * 0.7)
            + circ * 18.0
            + dark_frac * 9.0
            + ring_bonus
            + hole_bonus
            + size_bonus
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


def analyze_tile_b15a(payload):
    res = analyze_tile_v5(payload)
    if res is None:
        return None
    sector_name, mode, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux = payload
    ring_hit = detect_basalt_ring(
        sector_name, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux, res["fft_aniso"]
    )
    res["ring_hit"] = ring_hit
    return res


def render_4panel_audit(idx, hit, opt_cache, dem_cache, s2_cache, out_path):
    z, tx, ty = hit["z"], hit["tx"], hit["ty"]
    cx, cy = int(hit.get("cx", 128)), int(hit.get("cy", 128))
    P = 384

    # Panel 1: 3x3 Optical RGB mosaic
    mosaic = np.zeros((768, 768, 3), dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tb = opt_cache.get((z, tx + dx, ty + dy))
            if tb:
                im = cv2.imdecode(np.frombuffer(tb, np.uint8), cv2.IMREAD_COLOR)
                if im is not None and im.shape[:2] == (256, 256):
                    mosaic[(dy + 1) * 256:(dy + 2) * 256, (dx + 1) * 256:(dx + 2) * 256] = im
    p1 = cv2.resize(mosaic, (P, P), interpolation=cv2.INTER_AREA)
    mx = int((256 + cx) * (P / 768.0))
    my = int((256 + cy) * (P / 768.0))
    cv2.rectangle(p1, (mx - 22, my - 22), (mx + 22, my + 22), (255, 255, 0), 1)

    # Panel 2: CLAHE + Target on center tile
    tb_c = opt_cache.get((z, tx, ty))
    center_bgr = cv2.imdecode(np.frombuffer(tb_c, np.uint8), cv2.IMREAD_COLOR) if tb_c else np.zeros((256, 256, 3), np.uint8)
    lab = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    p2_raw = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    p2 = cv2.resize(p2_raw, (P, P), interpolation=cv2.INTER_CUBIC)
    sx, sy = P / 256.0, P / 256.0
    if "bbox" in hit and hit["bbox"]:
        bx, by, bw, bh = hit["bbox"]
        cv2.rectangle(p2, (int(bx * sx), int(by * sy)), (int((bx + bw) * sx), int((by + bh) * sy)), (0, 255, 255), 2)
    tx_p, ty_p = int(cx * sx), int(cy * sy)
    cv2.drawMarker(p2, (tx_p, ty_p), (0, 80, 255), cv2.MARKER_CROSS, 18, 2)

    # Panel 3: AWS DEM Relief
    sc14 = 2 ** (z - 14)
    dem_b = dem_cache.get((14, tx // sc14, ty // sc14))
    p3 = np.zeros((P, P, 3), dtype=np.uint8)
    if dem_b:
        dem_full = decode_terrarium_dem(dem_b)
        if dem_full is not None:
            sub = 256 // sc14
            x0, y0 = (tx % sc14) * sub, (ty % sc14) * sub
            pad = sub
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(256, x0 + 2 * sub), min(256, y0 + 2 * sub)
            crop = dem_full[ry0:ry1, rx0:rx1]
            cmin, cmax = float(crop.min()), float(crop.max())
            norm = ((crop - cmin) / max(0.5, cmax - cmin) * 255.0).astype(np.uint8)
            gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
            hs = np.clip(128 + (gx * -0.7 + gy * -0.7) * 18.0, 0, 255).astype(np.uint8)
            color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
            blended = cv2.addWeighted(color, 0.65, cv2.cvtColor(hs, cv2.COLOR_GRAY2BGR), 0.35, 0)
            p3 = cv2.resize(blended, (P, P), interpolation=cv2.INTER_CUBIC)
            cv2.drawMarker(p3, (P // 2, P // 2), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)

    # Panel 4: ESA Sentinel-2 z=13 persistence crop
    sc13 = 2 ** (z - 13)
    s2_b = s2_cache.get((13, tx // sc13, ty // sc13))
    p4 = np.zeros((P, P, 3), dtype=np.uint8)
    if s2_b:
        s2_im = cv2.imdecode(np.frombuffer(s2_b, np.uint8), cv2.IMREAD_COLOR)
        if s2_im is not None:
            sub = 256 // sc13
            x0, y0 = (tx % sc13) * sub, (ty % sc13) * sub
            cx_s2 = x0 + int((cx / 256.0) * sub)
            cy_s2 = y0 + int((cy / 256.0) * sub)
            half = 32
            rx0 = max(0, min(256 - 2 * half, cx_s2 - half))
            ry0 = max(0, min(256 - 2 * half, cy_s2 - half))
            crop = s2_im[ry0:ry0 + 2 * half, rx0:rx0 + 2 * half]
            p4 = cv2.resize(crop, (P, P), interpolation=cv2.INTER_CUBIC)
            px_m = int((cx_s2 - rx0) * (P / (2.0 * half)))
            py_m = int((cy_s2 - ry0) * (P / (2.0 * half)))
            cv2.drawMarker(p4, (px_m, py_m), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

    header_h = 46
    canvas = np.full((header_h + P, P * 4, 3), 20, dtype=np.uint8)
    canvas[header_h:, 0:P] = p1
    canvas[header_h:, P:2 * P] = p2
    canvas[header_h:, 2 * P:3 * P] = p3
    canvas[header_h:, 3 * P:4 * P] = p4

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    title = (
        f"#{idx:02d} {hit['sector']} [{hit['detector']}]  Score={hit['score']}  OOD={hit.get('rarity_z', 0):.2f}s  "
        f"({hit['lat']:.6f}, {hit['lng']:.6f})  ~{hit['diam_m']}m  Elev={hit['elev_m']}m  Slope={hit['slope_deg']}deg  "
        f"TPI={hit['tpi_m']}m  Road={hit['civ_dist_m']/1000.0:.2f}km"
    )
    draw.text((12, 8), title, fill=(245, 245, 245))
    labels = ["1. Optical RGB (3x3 z=17)", "2. CLAHE + Target (z=17)", "3. AWS DEM Relief (z=14)", "4. ESA Sentinel-2 (z=13)"]
    for i, lbl in enumerate(labels):
        draw.text((i * P + 10, 28), lbl, fill=(140, 220, 255))

    pil.save(out_path)


def run_batch15a(workers=48):
    os.makedirs(OUT_DIR, exist_ok=True)
    excl_pts = load_exclusion_points()
    verify_sector_separation(excl_pts)

    t_start = time.time()
    opt_tasks, aux_keys, sector_meta = [], set(), {}
    sector_region = {s["name"]: s["region"] for s in BATCH15A_SECTORS}

    for s in BATCH15A_SECTORS:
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
        for res in pex.map(analyze_tile_b15a, payloads, chunksize=16):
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
            rh["region"] = sector_region.get(rh["sector"], "")
            if rh["sector"] not in best_ring or rh["score"] > best_ring[rh["sector"]]["score"]:
                best_ring[rh["sector"]] = rh
        hh = r.get("hit")
        if hh is not None:
            hh["rarity_z"] = ood_map.get(r["key"], 0.0)
            hh["region"] = sector_region.get(hh["sector"], "")
            if hh["sector"] not in best_hough or hh["score"] > best_hough[hh["sector"]]["score"]:
                best_hough[hh["sector"]] = hh

    def is_valid_candidate(h, chosen):
        for lat2, lon2, _ in excl_pts:
            if haversine_km(h["lat"], h["lng"], lat2, lon2) < 5.0:
                return False
        for c in chosen:
            if haversine_km(h["lat"], h["lng"], c["lat"], c["lng"]) < 0.5:
                return False
        return True

    selected = []
    for h in sorted(best_ring.values(), key=lambda x: x["score"], reverse=True):
        if len(selected) >= 8:
            break
        if is_valid_candidate(h, selected):
            selected.append(h)

    hough_added = 0
    for h in sorted(best_hough.values(), key=lambda x: x["score"], reverse=True):
        if hough_added >= 2 or len(selected) >= 12:
            break
        if is_valid_candidate(h, selected):
            selected.append(h)
            hough_added += 1

    for h in ood_hits:
        if len(selected) >= 12:
            break
        if h.get("slope_deg", 0) <= 12.0 and is_valid_candidate(h, selected):
            h["region"] = sector_region.get(h["sector"], "")
            selected.append(h)

    # Fetch Sentinel-2 z=13 for selected candidates
    s2_keys = set()
    for h in selected:
        sc13 = 2 ** (h["z"] - 13)
        s2_keys.add((13, h["tx"] // sc13, h["ty"] // sc13))
    s2_cache = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for z, x, y, d in ex.map(fetch_s2_tile, list(s2_keys)):
            if d:
                s2_cache[(z, x, y)] = d

    # Render individual 4-panel audit PNGs
    for idx, h in enumerate(selected, 1):
        img_path = os.path.join(OUT_DIR, f"audit_{idx:02d}.png")
        render_4panel_audit(idx, h, opt_cache, dem_cache, s2_cache, img_path)
        h["audit_image"] = img_path
        sc13 = 2 ** (h["z"] - 13)
        h["s2_tile_present"] = (13, h["tx"] // sc13, h["ty"] // sc13) in s2_cache
        # Compute nearest prior find/sector distance
        min_d = 9999.0
        nearest_lbl = ""
        for lat2, lon2, lbl in excl_pts:
            d = haversine_km(h["lat"], h["lng"], lat2, lon2)
            if d < min_d:
                min_d = d
                nearest_lbl = lbl
        h["nearest_prior_km"] = round(min_d, 2)
        h["nearest_prior_id"] = nearest_lbl

    # Build composite 3-row sheets for rapid visual inspection
    for s_idx in range(0, len(selected), 3):
        chunk = selected[s_idx:s_idx + 3]
        imgs = [Image.open(h["audit_image"]) for h in chunk]
        w = max(im.width for im in imgs)
        tot_h = sum(im.height for im in imgs)
        sheet = Image.new("RGB", (w, tot_h), (15, 15, 15))
        y_off = 0
        for im in imgs:
            sheet.paste(im, (0, y_off))
            y_off += im.height
        sheet.save(os.path.join(OUT_DIR, f"audit_sheet_{s_idx // 3 + 1}.png"))

    t_total = time.time() - t_start
    raw_summary = {
        "engine_version": "7.2-fusion-b15a-basalt-ring-s2guided",
        "sectors": len(BATCH15A_SECTORS),
        "optical_requested": len(opt_tasks),
        "optical_valid": len(opt_cache),
        "clouds_filtered": clouds_filtered,
        "dem": len(dem_cache),
        "civmask": len(civ_cache),
        "sentinel2": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "sectors_with_basalt_ring_hits": len(best_ring),
        "sectors_with_hough_hits": len(best_hough),
        "total_ood_hits": len(ood_hits),
        "candidates": selected,
    }
    with open(os.path.join(OUT_DIR, "raw_sweep_b15a.json"), "w") as f:
        json.dump(raw_summary, f, indent=2)

    print(json.dumps({k: v for k, v in raw_summary.items() if k != "candidates"}, indent=2))
    print(f"\nTop Batch 15A Audit Candidates ({len(selected)}):")
    for idx, h in enumerate(selected, 1):
        extra = ""
        if h["detector"] == "Basalt-Ring":
            extra = f" type={h['ring_type']} circ={h['circularity']} dL={h['contrast_L']}/{h['outer_contrast_L']} df={h['dark_frac']}"
        print(
            f" #{idx:02d} {h['sector']} [{h['detector']}] score={h['score']} "
            f"ood={h.get('rarity_z', 0):.2f}s ({h['lat']:.6f}, {h['lng']:.6f}) "
            f"~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg "
            f"tpi={h['tpi_m']}m road={h['civ_dist_m']/1000.0:.2f}km nearest={h['nearest_prior_km']}km({h['nearest_prior_id']}){extra}"
        )


if __name__ == "__main__":
    run_batch15a()
