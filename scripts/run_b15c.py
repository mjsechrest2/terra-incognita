"""
Terra Incognita v7.2 — Batch 15C: Saharan Tassili/Dhar Tichitt, Arabian Mustatil & Andean Altiplano
Stone-Monument Orbital Swarm (20 Brand-New Frontier Sectors).

6-Channel Orbital Fusion Sweep:
  1. ArcGIS World Imagery (z=17, radius=3 -> 49 tiles/sector = 980 raw tiles) + HSV cloud pre-gate
  2. AWS Terrarium DEM (z=14) -> elevation (m ASL), slope (deg), TPI (m)
  3. ArcGIS World Transportation CivMask (z=14) -> road distance (m)
  4. Multi-Detector CV: Stone-Ring/Keyhole Detector + Rectilinear/Mustatil/V-Antenna Detector + HoughKite+FFT
  5. Sector-Relative OOD Rarity Ranker (18-D MAD z-score)
  6. ESA Sentinel-2 Cloudless (z=13) cross-sensor persistence verification

Writes ALL outputs strictly under /tmp/terra_v7/b15c/ (NEVER /working_dir).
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

OUT_DIR = "/tmp/terra_v7/b15c"
EXISTING_FINDS_PATH = "/tmp/terra_v7/terra_incognita_finds_v72.geojson"

# Prior sector centers to guarantee >= 5 km separation
PRIOR_SECTOR_CENTERS = [
    # Batch 14C (20 sectors)
    (26.220, 8.760), (26.180, 8.210), (25.680, 8.580), (25.050, 3.850),
    (25.350, 11.750), (26.080, 13.050), (26.420, 12.820), (20.420, -12.780),
    (21.120, -12.180), (17.180, 21.620), (17.640, 22.150), (18.620, 9.380),
    (-19.720, -69.880), (-19.860, -69.840), (-20.140, -69.620), (-21.080, -69.560),
    (-22.180, -69.520), (-14.920, -75.080), (-14.520, -75.080), (-16.220, -72.340),
    # Batch 14A (20 sectors)
    (31.7585, 38.0869), (32.1431, 37.9193), (32.0220, 37.7682), (32.6787, 37.8534),
    (32.2848, 37.9358), (32.2709, 37.2849), (32.5885, 37.8534), (32.2058, 37.9440),
    (31.9731, 38.0374), (32.1710, 38.1033), (26.5197, 40.1797), (26.0469, 39.9628),
    (25.9185, 40.4050), (26.4681, 40.3391), (26.2639, 40.3555), (26.8559, 37.9358),
    (26.6916, 37.9028), (23.8306, 39.7540), (22.9483, 41.1603), (22.9710, 40.5643),
    # Batch 13A (20 sectors)
    (32.025, 37.475), (31.965, 37.615), (31.975, 37.220), (31.865, 37.285),
    (31.715, 37.580), (32.435, 37.365), (32.545, 37.275), (32.495, 37.935),
    (32.705, 38.055), (31.735, 37.345), (25.785, 39.965), (25.385, 39.845),
    (25.495, 39.465), (26.065, 40.285), (27.085, 37.520), (26.465, 37.895),
    (26.645, 40.195), (26.325, 40.525), (23.245, 41.225), (23.115, 41.035),
]

BATCH15C_SECTORS = [
    # --- SAHARA (7 S2-guided escarpment & hamada sectors) ---
    {"name": "B15C_Algeria_Fadnoun_North",        "region": "Fadnoun Plateau, Algeria",              "lat": 26.3697, "lng": 8.7314,   "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Algeria_Fadnoun_South",        "region": "Tassili / Fadnoun South, Algeria",      "lat": 25.8147, "lng": 8.5968,   "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Algeria_Immidir_Plateau",      "region": "Immidir Plateau, Algeria",              "lat": 25.3200, "lng": 4.4500,   "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Mauritania_DharTichitt_Cliff", "region": "Dhar Tichitt Escarpment, Mauritania",   "lat": 18.4536, "lng": -9.4400,  "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Mauritania_DharTichitt_East",  "region": "Dhar Tichitt Escarpment, Mauritania",   "lat": 18.4350, "lng": -9.3100,  "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_WSahara_Tiris_Crescents",      "region": "Tiris Plateau, Western Sahara",         "lat": 24.9500, "lng": -12.1500, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Morocco_Draa_Bani_Rim",        "region": "Draa-Tafilalet / Jbel Bani, Morocco",   "lat": 29.8200, "lng": -6.1800,  "z": 17, "mode": "arch", "radius": 3},

    # --- ARABIAN FUNERARY & MUSTATIL CORRIDORS (8 S2-guided basalt-playa sectors) ---
    {"name": "B15C_Saudi_Ithnayn_West_Playa",     "region": "Harrat Ithnayn, Saudi Arabia",          "lat": 26.5271, "lng": 39.9298,  "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Saudi_Khaybar_NE_Playa",       "region": "Harrat Khaybar NE, Saudi Arabia",       "lat": 26.0247, "lng": 40.1303,  "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Saudi_Khaybar_Center_Basalt",  "region": "Harrat Khaybar, Saudi Arabia",          "lat": 25.6316, "lng": 39.7787,  "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Saudi_Khaybar_SW_Margin",      "region": "Harrat Khaybar SW, Saudi Arabia",       "lat": 25.4433, "lng": 39.4107,  "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Saudi_Uwayrid_North_Rim",      "region": "Harrat Uwayrid / Al-Ula N, Saudi Arabia","lat": 27.0347, "lng": 37.7435, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Saudi_AlUla_SW_Basalt",        "region": "Al-Ula / Harrat Uwayrid SW, Saudi Arabia","lat": 26.5713, "lng": 37.6776,"z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Saudi_Rahat_North_Playa",      "region": "Harrat Rahat North, Saudi Arabia",      "lat": 24.1894, "lng": 39.7375,  "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Saudi_Kishb_North_Playa",      "region": "Harrat Kishb North, Saudi Arabia",      "lat": 23.2565, "lng": 41.0999,  "z": 17, "mode": "arch", "radius": 3},

    # --- ANDEAN ALTIPLANO & ATACAMA (5 fresh frontier sectors) ---
    {"name": "B15C_Bolivia_Oruro_Sajama_East",    "region": "Sajama / Oruro Altiplano, Bolivia",     "lat": -18.1400, "lng": -68.6200, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Bolivia_Oruro_LagoPoopo_W",    "region": "Oruro Altiplano, Bolivia",              "lat": -18.7800, "lng": -67.5400, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Bolivia_Lipez_Alota_Corrals",  "region": "Nor Lipez Highland, Bolivia",           "lat": -21.3800, "lng": -67.6200, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Peru_Arequipa_Siguas_Rim",     "region": "Arequipa / Siguas Rim, Southern Peru",  "lat": -16.3800, "lng": -72.1800, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B15C_Chile_Atacama_Tamarugal_S",    "region": "Atacama / Tamarugal, Northern Chile",   "lat": -20.4800, "lng": -69.5400, "z": 17, "mode": "arch", "radius": 3},
]

def haversine_km(lat1, lng1, lat2, lng2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))


def load_exclusion_points():
    pts = []
    with open(EXISTING_FINDS_PATH, "r") as f:
        gj = json.load(f)
    for feat in gj.get("features", []):
        lng, lat = feat["geometry"]["coordinates"][:2]
        pts.append((feat["properties"]["id"], lat, lng))
    for i, (lat, lng) in enumerate(PRIOR_SECTOR_CENTERS, 1):
        pts.append((f"PRIOR_SEC_{i:02d}", lat, lng))
    return pts


def min_dist_km(lat, lng, pts):
    best_d, best_id = 99999.0, ""
    for pid, elat, elng in pts:
        d = haversine_km(lat, lng, elat, elng)
        if d < best_d:
            best_d, best_id = d, pid
    return best_d, best_id


def is_cloudy_hsv(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return True
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 25)).mean()) > 0.15


def extract_aux_grids(tx, ty, z, dem_bytes, civ_bytes, z_aux=14):
    lat_c, _ = tile_pixel_to_latlng(tx, ty, 128, 128, z)
    elev_grid = slope_grid = tpi_grid = civ_dist_grid = None
    scale = 2 ** (z - z_aux)
    sub_size = 256 // scale
    x0, y0 = (tx % scale) * sub_size, (ty % scale) * sub_size

    if dem_bytes:
        dem_full = decode_terrarium_dem(dem_bytes)
        if dem_full is not None:
            dem_mpp = mpp(lat_c, z_aux)
            gx = cv2.Sobel(dem_full, cv2.CV_32F, 1, 0, ksize=3) / (8.0 * dem_mpp)
            gy = cv2.Sobel(dem_full, cv2.CV_32F, 0, 1, ksize=3) / (8.0 * dem_mpp)
            slope_full = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy)))
            tpi_full = dem_full - cv2.GaussianBlur(dem_full, (15, 15), 0)
            elev_grid = cv2.resize(dem_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)
            slope_grid = cv2.resize(slope_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)
            tpi_grid = cv2.resize(tpi_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)

    if civ_bytes:
        civ_full = decode_civ_distance_m(civ_bytes, lat_c, z_aux)
        if civ_full is not None:
            civ_dist_grid = cv2.resize(civ_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)

    return elev_grid, slope_grid, tpi_grid, civ_dist_grid


def detect_stone_ring_or_keyhole(sector_name, z, tx, ty, bgr, elev_grid, slope_grid, tpi_grid, civ_dist_grid, fft_global):
    """Detects high-contrast closed stone rings, keyhole tombs, and cleared circular/ovoid enclosures."""
    lat_c, _ = tile_pixel_to_latlng(tx, ty, 128, 128, z)
    px_m = mpp(lat_c, z)

    b_ch, g_ch, r_ch = cv2.split(bgr.astype(np.float32))
    exg = (2.0 * g_ch - r_ch - b_ch) / (r_ch + g_ch + b_ch + 1.0)
    if float(np.percentile(exg, 85)) > 0.055:
        return None

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    L_u8 = lab[:, :, 0]
    L_blur = cv2.GaussianBlur(L, (31, 31), 0)

    candidates = []
    # Mode 1: Dark stone wall ring enclosing a hole
    dark_wall = (L < (L_blur - 10.0)).astype(np.uint8) * 255
    dark_wall = cv2.morphologyEx(dark_wall, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(dark_wall, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] != -1:
                candidates.append((cnt, "dark_ring_hole"))

    # Mode 2: Bright cleared interior surrounded by darker stone perimeter
    bright_mask = cv2.adaptiveThreshold(L_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -12)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    b_cnts, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in b_cnts:
        candidates.append((cnt, "bright_interior"))

    best_hit = None
    k3 = np.ones((3, 3), np.uint8)
    k9 = np.ones((9, 9), np.uint8)
    k19 = np.ones((19, 19), np.uint8)

    for cnt, ctype in candidates:
        area = cv2.contourArea(cnt)
        if area < 70.0 or area > 4800.0:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 26.0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.44:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        if cx < 14 or cx > 242 or cy < 14 or cy > 242:
            continue
        aspect = max(w, h) / max(1.0, min(w, h))
        if aspect > 2.5:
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
        if inner_vals.size < 35 or ring_vals.size < 30 or outer_vals.size < 40:
            continue

        mean_L_inner = float(inner_vals.mean())
        mean_L_ring = float(ring_vals.mean())
        mean_L_outer = float(outer_vals.mean())
        contrast_in = mean_L_inner - mean_L_ring
        contrast_out = mean_L_outer - mean_L_ring
        dark_frac = float((ring_vals < (mean_L_inner - 10.0)).mean())

        is_bright_enclosure = (contrast_in >= 18.0 and dark_frac >= 0.60)
        is_mudflat_ring = (contrast_in >= 12.0 and contrast_out >= 14.0 and dark_frac >= 0.55)
        if not (is_bright_enclosure or is_mudflat_ring):
            continue

        roi_exg = exg[max(0, y - 4):min(256, y + h + 4), max(0, x - 4):min(256, x + w + 4)]
        if float(np.percentile(roi_exg, 85)) > 0.055:
            continue

        diam_m = 2.0 * math.sqrt(area / math.pi) * px_m
        ring_bonus = 10.0 if is_mudflat_ring else 0.0
        hole_bonus = 6.0 if ctype == "dark_ring_hole" else 0.0
        flat_bonus = max(0.0, (10.0 - slope_deg) * 0.7)
        score = min(
            98.5,
            30.0 + min(28.0, contrast_in * 0.75) + circ * 20.0 + dark_frac * 10.0 + ring_bonus + hole_bonus + flat_bonus,
        )

        if best_hit is None or score > best_hit["score"]:
            lat_h, lng_h = tile_pixel_to_latlng(tx, ty, cx, cy, z)
            best_hit = {
                "sector": sector_name,
                "mode": "arch",
                "detector": "Stone-Ring",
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


def detect_rectilinear_compound(sector_name, z, tx, ty, bgr, elev_grid, slope_grid, tpi_grid, civ_dist_grid, fft_global):
    """
    Detects anthropogenic rectilinear compounds, mustatils, orthogonal dry-stone walls, and V-antenna junctions.
    """
    lat_c, _ = tile_pixel_to_latlng(tx, ty, 128, 128, z)
    px_m = mpp(lat_c, z)

    b_ch, g_ch, r_ch = cv2.split(bgr.astype(np.float32))
    exg = (2.0 * g_ch - r_ch - b_ch) / (r_ch + g_ch + b_ch + 1.0)
    if float(np.percentile(exg, 85)) > 0.055:
        return None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (3, 3), 0)
    edges = cv2.Canny(blur, 55, 145)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=28, minLineLength=18, maxLineGap=5)
    if lines is None or len(lines) < 4:
        return None

    segs = []
    for l in lines[:, 0]:
        x1, y1, x2, y2 = int(l[0]), int(l[1]), int(l[2]), int(l[3])
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 18.0 or length > 210.0:
            continue
        ang = (math.degrees(math.atan2(y2 - y1, x2 - x1)) + 180.0) % 180.0
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        segs.append((x1, y1, x2, y2, length, ang, mx, my))

    if len(segs) < 4:
        return None

    ortho_pts = []
    v_pts = []
    n = min(len(segs), 45)
    for i in range(n):
        x1, y1, x2, y2, l1, a1, mx1, my1 = segs[i]
        for j in range(i + 1, n):
            u1, v1, u2, v2, l2, a2, mx2, my2 = segs[j]
            da = abs(a1 - a2)
            da = min(da, 180.0 - da)
            dist_m = math.hypot(mx1 - mx2, my1 - my2)
            if dist_m > 90.0:
                continue
            ep_d = min(
                math.hypot(x1 - u1, y1 - v1), math.hypot(x1 - u2, y1 - v2),
                math.hypot(x2 - u1, y2 - v1), math.hypot(x2 - u2, y2 - v2),
            )
            if ep_d > 38.0:
                continue
            jx, jy = (mx1 + mx2) / 2.0, (my1 + my2) / 2.0
            if 80.0 <= da <= 100.0:
                ortho_pts.append((jx, jy, l1 + l2))
            elif 28.0 <= da <= 62.0 and min(l1, l2) >= 24.0:
                v_pts.append((jx, jy, l1 + l2))

    if len(ortho_pts) < 3 and len(v_pts) < 3:
        return None

    if len(ortho_pts) >= 3:
        pts = ortho_pts
        sub_type = "rectilinear_ortho"
    else:
        pts = v_pts
        sub_type = "v_antenna_geoglyph"

    cx = int(np.clip(np.median([p[0] for p in pts]), 16, 240))
    cy = int(np.clip(np.median([p[1] for p in pts]), 16, 240))

    civ_m = float(civ_dist_grid[cy, cx]) if civ_dist_grid is not None else 9999.0
    if civ_m < 140.0:
        return None
    slope_deg = float(slope_grid[cy, cx]) if slope_grid is not None else 0.0
    if slope_deg > 10.0:
        return None
    elev_m = float(elev_grid[cy, cx]) if elev_grid is not None else 0.0
    tpi_m = float(tpi_grid[cy, cx]) if tpi_grid is not None else 0.0

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span_px = max(24.0, math.hypot(max(xs) - min(xs) + 20.0, max(ys) - min(ys) + 20.0))
    diam_m = span_px * px_m

    edge_density = float((edges > 0).mean())
    if edge_density > 0.22:
        return None

    ortho_bonus = min(32.0, len(ortho_pts) * 3.8)
    v_bonus = min(20.0, len(v_pts) * 2.5)
    flat_bonus = max(0.0, (10.0 - slope_deg) * 1.2)
    clean_bonus = max(0.0, (0.16 - edge_density) * 90.0)
    score = min(97.5, 36.0 + ortho_bonus + v_bonus * 0.4 + flat_bonus + clean_bonus)

    lat_h, lng_h = tile_pixel_to_latlng(tx, ty, cx, cy, z)
    bx = max(0, int(min(xs) - 18))
    by = max(0, int(min(ys) - 18))
    bw = min(256 - bx, int(max(xs) - min(xs) + 36))
    bh = min(256 - by, int(max(ys) - min(ys) + 36))
    return {
        "sector": sector_name,
        "mode": "arch",
        "detector": "Rectilinear-Struct",
        "sub_type": sub_type,
        "score": round(score, 1),
        "lat": round(lat_h, 6),
        "lng": round(lng_h, 6),
        "z": z,
        "tx": tx,
        "ty": ty,
        "cx": cx,
        "cy": cy,
        "diam_m": round(diam_m, 1),
        "ortho_pairs": len(ortho_pts),
        "v_pairs": len(v_pts),
        "edge_density": round(edge_density, 3),
        "elev_m": round(elev_m, 1),
        "slope_deg": round(slope_deg, 1),
        "tpi_m": round(tpi_m, 2),
        "civ_dist_m": round(min(9999.0, civ_m), 0),
        "fft_aniso": round(fft_global, 2),
        "bbox": [bx, by, bw, bh],
    }


def analyze_tile_b15c(payload):
    res = analyze_tile_v5(payload)
    if res is None:
        return None
    sector_name, mode, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux = payload
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return res
    elev_grid, slope_grid, tpi_grid, civ_dist_grid = extract_aux_grids(tx, ty, z, dem_bytes, civ_bytes, z_aux)
    res["ring_hit"] = detect_stone_ring_or_keyhole(
        sector_name, z, tx, ty, bgr, elev_grid, slope_grid, tpi_grid, civ_dist_grid, res["fft_aniso"]
    )
    res["rect_hit"] = detect_rectilinear_compound(
        sector_name, z, tx, ty, bgr, elev_grid, slope_grid, tpi_grid, civ_dist_grid, res["fft_aniso"]
    )
    return res


def render_4panel_audit(h, idx, opt_cache, dem_cache, s2_cache, out_path):
    """
    Renders a 4-panel visual audit PNG:
      Panel 1: 3x3 Optical RGB context mosaic (z=17, 360x360)
      Panel 2: CLAHE Enhanced Center Tile + Target Crosshair/Box (360x360)
      Panel 3: AWS Terrarium DEM Hillshaded Relief (z=14, 360x360)
      Panel 4: ESA Sentinel-2 Cloudless z=13 persistence crop (360x360)
    """
    z, tx, ty = h["z"], h["tx"], h["ty"]
    cx, cy = int(h.get("cx", 128)), int(h.get("cy", 128))
    P = 360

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
    cv2.rectangle(p1, (mx - 22, my - 22), (mx + 22, my + 22), (0, 255, 255), 1)

    # Panel 2: CLAHE + Target on center tile
    tb_c = opt_cache.get((z, tx, ty))
    center_bgr = cv2.imdecode(np.frombuffer(tb_c, np.uint8), cv2.IMREAD_COLOR) if tb_c else np.zeros((256, 256, 3), np.uint8)
    lab = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    p2_raw = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    p2 = cv2.resize(p2_raw, (P, P), interpolation=cv2.INTER_CUBIC)
    sx, sy = P / 256.0, P / 256.0
    if "bbox" in h and h["bbox"]:
        bx, by, bw, bh = h["bbox"]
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
            sub = 256 // scale14 if (scale14 := sc14) else 32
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
    canvas = np.full((header_h + P, P * 4, 3), 18, dtype=np.uint8)
    canvas[header_h:, 0:P] = p1
    canvas[header_h:, P:2 * P] = p2
    canvas[header_h:, 2 * P:3 * P] = p3
    canvas[header_h:, 3 * P:4 * P] = p4

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    civ_str = "WILD(>2.4km)" if h["civ_dist_m"] >= 9000 else f"Road={h['civ_dist_m']/1000.0:.2f}km"
    title = (
        f"#{idx:02d} {h['sector']} [{h['detector']}] Score={h['score']} OOD={h.get('rarity_z', 0):.2f}s "
        f"({h['lat']:.6f}, {h['lng']:.6f}) ~{h['diam_m']}m Elev={h['elev_m']}m Slope={h['slope_deg']}deg "
        f"TPI={h['tpi_m']}m {civ_str} S2={'OK' if s2_b else 'MISS'}"
    )
    draw.text((10, 8), title, fill=(245, 245, 245))
    labels = ["1. Optical RGB (3x3 z=17)", "2. CLAHE + Target (z=17)", "3. AWS DEM Relief (z=14)", "4. ESA Sentinel-2 (z=13)"]
    for i, lbl in enumerate(labels):
        draw.text((i * P + 10, 28), lbl, fill=(140, 220, 255))

    pil.save(out_path)
    return out_path


def run_batch15c(workers=48):
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    excl_pts = load_exclusion_points()
    min_overall = 99999.0
    for i, s in enumerate(BATCH15C_SECTORS):
        d, pid = min_dist_km(s["lat"], s["lng"], excl_pts)
        min_overall = min(min_overall, d)
        assert d >= 5.0, f"Sector {s['name']} too close ({d:.2f} km) to {pid}"
        for j in range(i + 1, len(BATCH15C_SECTORS)):
            s2 = BATCH15C_SECTORS[j]
            ds = haversine_km(s["lat"], s["lng"], s2["lat"], s2["lng"])
            assert ds >= 5.0, f"Sectors {s['name']} & {s2['name']} too close ({ds:.2f} km)"
    print(f"[CHECK] All 20 Batch 15C sectors verified >= 5.0 km from all 26 finds & 60 prior sectors (min dist = {min_overall:.2f} km)")

    opt_tasks, aux_keys, sector_meta, region_map = [], set(), {}, {}
    for s in BATCH15C_SECTORS:
        z, rad = s["z"], s.get("radius", 3)
        cx, cy = latlng_to_tile(s["lat"], s["lng"], z)
        scale14 = 2 ** (z - 14)
        region_map[s["name"]] = s["region"]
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
        for res in pex.map(analyze_tile_b15c, payloads, chunksize=16):
            if res is not None:
                tile_records.append(res)

    ood_hits = score_sector_ood(tile_records)
    ood_map = {r["key"]: r.get("rarity_z", 0.0) for r in tile_records}

    best_ring, best_rect, best_hough = {}, {}, {}
    for r in tile_records:
        rz = ood_map.get(r["key"], 0.0)
        for field, bucket in [("ring_hit", best_ring), ("rect_hit", best_rect), ("hit", best_hough)]:
            h = r.get(field)
            if h is not None:
                d_ex, _ = min_dist_km(h["lat"], h["lng"], excl_pts)
                if d_ex < 5.0:
                    continue
                h["rarity_z"] = rz
                h["region"] = region_map.get(h["sector"], "")
                if h["sector"] not in bucket or h["score"] > bucket[h["sector"]]["score"]:
                    bucket[h["sector"]] = h

    for h in ood_hits:
        h["region"] = region_map.get(h["sector"], "")

    # Select top 12 distinct candidates (at most 1 per sector, balanced across detectors)
    selected = []
    used_sectors = set()

    def pick_from(cands, limit):
        added = 0
        for h in cands:
            if added >= limit or len(selected) >= 12:
                break
            if h["sector"] in used_sectors:
                continue
            d_ex, _ = min_dist_km(h["lat"], h["lng"], excl_pts)
            if d_ex < 5.0:
                continue
            selected.append(h)
            used_sectors.add(h["sector"])
            added += 1

    pick_from(sorted(best_ring.values(), key=lambda x: x["score"], reverse=True), 6)
    pick_from(sorted(best_rect.values(), key=lambda x: x["score"], reverse=True), 6)
    pick_from(sorted(best_hough.values(), key=lambda x: x["score"], reverse=True), 12 - len(selected))
    pick_from([h for h in ood_hits if h.get("slope_deg", 99) <= 12.0], 12 - len(selected))

    # Fetch ESA Sentinel-2 z=13 for selected candidates
    s2_keys = set()
    for h in selected:
        sc13 = 2 ** (h["z"] - 13)
        s2_keys.add((13, h["tx"] // sc13, h["ty"] // sc13))
    s2_cache = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for z, x, y, d in ex.map(fetch_s2_tile, list(s2_keys)):
            if d:
                s2_cache[(z, x, y)] = d

    for idx, h in enumerate(selected, 1):
        fname = f"audit_{idx:02d}_{h['sector']}.png"
        out_path = os.path.join(OUT_DIR, fname)
        render_4panel_audit(h, idx, opt_cache, dem_cache, s2_cache, out_path)
        h["audit_image"] = out_path
        sc13 = 2 ** (h["z"] - 13)
        h["s2_tile_present"] = (13, h["tx"] // sc13, h["ty"] // sc13) in s2_cache

    t_total = time.time() - t_start
    raw_summary = {
        "batch": "15C",
        "engine_version": "7.2-fusion-b15c-sahara-arabia-andes",
        "tiles": {
            "sectors": len(BATCH15C_SECTORS),
            "optical_requested": len(opt_tasks),
            "optical_valid": len(opt_cache),
            "clouds_filtered": clouds_filtered,
            "dem": len(dem_cache),
            "civmask": len(civ_cache),
            "sentinel2": len(s2_cache),
        },
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "detector_sector_counts": {
            "stone_ring": len(best_ring),
            "rectilinear_struct": len(best_rect),
            "hough_kite_fft": len(best_hough),
            "ood_hits": len(ood_hits),
        },
        "candidates": selected,
    }
    with open(os.path.join(OUT_DIR, "raw_sweep.json"), "w") as f:
        json.dump(raw_summary, f, indent=2)

    print(json.dumps({k: v for k, v in raw_summary.items() if k != "candidates"}, indent=2))
    print(f"\nTop Batch 15C Candidates ({len(selected)}):")
    for idx, h in enumerate(selected, 1):
        print(
            f" #{idx:02d} {h['sector']} ({h['region']}) [{h['detector']}] score={h['score']} "
            f"ood={h.get('rarity_z', 0):.2f}s ({h['lat']:.6f}, {h['lng']:.6f}) ~{h['diam_m']}m "
            f"elev={h['elev_m']}m slope={h['slope_deg']}deg tpi={h['tpi_m']}m "
            f"civ={h['civ_dist_m']}m s2={h['s2_tile_present']} -> {os.path.basename(h['audit_image'])}"
        )


if __name__ == "__main__":
    run_batch15c()
