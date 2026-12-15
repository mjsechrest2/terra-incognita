"""
Terra Incognita v7.1 — Batch 14C: Saharan & Andean Mega-Structure & Historic Ruin Orbital Swarm (20 Fresh Sectors).
6-Channel Orbital Fusion Sweep:
  1. ArcGIS World Imagery (z=17, radius=3 -> 49 tiles/sector = 980 raw tiles) + HSV cloud pre-gate
  2. AWS Terrarium DEM (z=14) -> elevation (m ASL), slope (deg), TPI (m)
  3. ArcGIS World Transportation CivMask (z=14) -> road distance (m)
  4. Multi-Detector CV: Stone-Ring/Keyhole Matched Filter + Rectilinear/Antenna Detector + HoughKite+FFT
  5. Sector-Relative OOD Rarity Ranker (18-D MAD z-score)
  6. ESA Sentinel-2 Cloudless (z=13) cross-sensor persistence verification

Writes ALL outputs strictly under /tmp/terra_v7/b14c/.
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

OUT_DIR = "/tmp/terra_v7/b14c"
EXISTING_FINDS_PATH = "/tmp/terra_v7/terra_incognita_finds_v71.geojson"

BATCH14C_SECTORS = [
    # --- SAHARA (12 fresh frontier sectors) ---
    # 1. Algeria: Tassili n'Ajjer / Fadnoun / Mouydir (4 sectors)
    {"name": "B14C_Algeria_Fadnoun_Central", "region": "Fadnoun Plateau, Algeria", "lat": 26.220, "lng": 8.760, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Algeria_Fadnoun_West", "region": "Fadnoun Plateau, Algeria", "lat": 26.180, "lng": 8.210, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Algeria_Tassili_Imihrou", "region": "Tassili n'Ajjer, Algeria", "lat": 25.680, "lng": 8.580, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Algeria_Mouydir_Plateau", "region": "Mouydir Plateau, Algeria", "lat": 25.050, "lng": 3.850, "z": 17, "mode": "arch", "radius": 3},
    # 2. Libya: Messak Settafet / Fezzan (3 sectors)
    {"name": "B14C_Libya_Messak_SW", "region": "Messak Settafet, Libya", "lat": 25.350, "lng": 11.750, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Libya_Messak_East", "region": "Messak Settafet, Libya", "lat": 26.080, "lng": 13.050, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Libya_Fezzan_Ubari_Rim", "region": "Fezzan Escarpment, Libya", "lat": 26.420, "lng": 12.820, "z": 17, "mode": "arch", "radius": 3},
    # 3. Mauritania: Adrar Plateau (2 sectors)
    {"name": "B14C_Mauritania_Adrar_Chinguetti_W", "region": "Adrar Plateau, Mauritania", "lat": 20.420, "lng": -12.780, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Mauritania_Adrar_Atar_NE", "region": "Adrar Plateau, Mauritania", "lat": 21.120, "lng": -12.180, "z": 17, "mode": "arch", "radius": 3},
    # 4. Chad: Ennedi Plateau (2 sectors)
    {"name": "B14C_Chad_Ennedi_West_Basso", "region": "Ennedi Plateau, Chad", "lat": 17.180, "lng": 21.620, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Chad_Ennedi_North_Rim", "region": "Ennedi Plateau, Chad", "lat": 17.640, "lng": 22.150, "z": 17, "mode": "arch", "radius": 3},
    # 5. Niger: Air Mountains (1 sector)
    {"name": "B14C_Niger_Air_East_Piedmont", "region": "Air Mountains, Niger", "lat": 18.620, "lng": 9.380, "z": 17, "mode": "arch", "radius": 3},

    # --- ANDEAN ARID DESERT (8 fresh frontier sectors) ---
    # 6. Northern Chile: Atacama / Tarapaca / Pampa del Tamarugal (5 sectors)
    {"name": "B14C_Chile_Tarapaca_Zapiga_N", "region": "Tarapaca, Northern Chile", "lat": -19.720, "lng": -69.880, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Chile_Tarapaca_Negreiros", "region": "Pampa del Tamarugal, Northern Chile", "lat": -19.860, "lng": -69.840, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Chile_Atacama_PozoAlmonte_E", "region": "Pampa del Tamarugal, Northern Chile", "lat": -20.140, "lng": -69.620, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Chile_Atacama_SalarLlamara_N", "region": "Atacama Desert, Northern Chile", "lat": -21.080, "lng": -69.560, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Chile_Atacama_MariaElena_NE", "region": "Atacama Desert, Northern Chile", "lat": -22.180, "lng": -69.520, "z": 17, "mode": "arch", "radius": 3},
    # 7. Southern Peru: Nazca / Palpa / Majes Piedmont (3 sectors)
    {"name": "B14C_Peru_Nazca_South_Pampa", "region": "Nazca Pampa, Southern Peru", "lat": -14.920, "lng": -75.080, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Peru_Palpa_East_Piedmont", "region": "Palpa Piedmont, Southern Peru", "lat": -14.520, "lng": -75.080, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B14C_Peru_Majes_Siguas_Pampa", "region": "Majes Piedmont, Southern Peru", "lat": -16.220, "lng": -72.340, "z": 17, "mode": "arch", "radius": 3},
]


def haversine_km(lat1, lng1, lat2, lng2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * R * math.asin(min(1.0, math.sqrt(a)))


def load_existing_finds():
    with open(EXISTING_FINDS_PATH, "r") as f:
        gj = json.load(f)
    pts = []
    for feat in gj.get("features", []):
        lng, lat = feat["geometry"]["coordinates"][:2]
        pts.append((feat["properties"]["id"], lat, lng))
    return pts


def min_dist_to_existing_km(lat, lng, existing_pts):
    return min(haversine_km(lat, lng, elat, elng) for _, elat, elng in existing_pts)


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
    Detects anthropogenic rectilinear compounds, orthogonal walls, and sharp V-antenna/geoglyph junctions
    using CLAHE + Canny + HoughLinesP + orthogonal/V-angle cluster scoring on flat arid terrain.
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

    # Count orthogonal pairs (78-102 deg) and sharp V-junctions (25-65 deg) whose endpoints/midpoints are close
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
            # Check endpoint proximity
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

    # Prefer orthogonal compounds, otherwise V-antenna junctions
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

    # Penalize chaotic high-edge-density rocky ridges (natural fractures have >22% edge density)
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


def analyze_tile_b14c(payload):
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
    Renders a single high-clarity 4-panel visual audit PNG:
      Panel 1: Optical RGB (z=17, 320x320)
      Panel 2: CLAHE Enhanced + Target Crosshair/Box (320x320)
      Panel 3: AWS Terrarium DEM Relief (320x320)
      Panel 4: ESA Sentinel-2 Cloudless z=13 (320x320, 3x context + target box)
    """
    pw, ph = 320, 320
    header_h = 34
    footer_h = 36
    sheet = Image.new("RGB", (4 * pw + 20, header_h + ph + footer_h), (12, 16, 24))
    draw = ImageDraw.Draw(sheet)

    labels = ["1. OPTICAL RGB (z=17)", "2. CLAHE + TARGET", "3. AWS DEM RELIEF (z=14)", "4. ESA SENTINEL-2 (z=13)"]
    for k, lbl in enumerate(labels):
        draw.text((8 + k * (pw + 4), 10), lbl, fill=(148, 197, 255))

    # Panel 1 & 2: Optical & CLAHE + target
    opt_b = opt_cache.get((h["z"], h["tx"], h["ty"]))
    if opt_b:
        bgr = cv2.imdecode(np.frombuffer(opt_b, dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        p1 = Image.fromarray(cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_CUBIC))

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        lab[:, :, 0] = cl
        cl_rgb = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
        cl_up = cv2.resize(cl_rgb, (pw, ph), interpolation=cv2.INTER_CUBIC)
        sx = pw / 256.0
        cx_p, cy_p = int(h["cx"] * sx), int(h["cy"] * sx)
        if "bbox" in h and h["bbox"]:
            bx, by, bw, bh = h["bbox"]
            cv2.rectangle(cl_up, (int(bx * sx), int(by * sx)), (int((bx + bw) * sx), int((by + bh) * sx)), (255, 80, 80), 2)
        cv2.circle(cl_up, (cx_p, cy_p), 12, (255, 220, 60), 2)
        cv2.line(cl_up, (cx_p - 18, cy_p), (cx_p + 18, cy_p), (255, 220, 60), 1)
        cv2.line(cl_up, (cx_p, cy_p - 18), (cx_p, cy_p + 18), (255, 220, 60), 1)
        p2 = Image.fromarray(cl_up)
    else:
        p1 = p2 = Image.new("RGB", (pw, ph), (20, 25, 35))

    # Panel 3: AWS DEM Relief
    scale14 = 2 ** (h["z"] - 14)
    dem_b = dem_cache.get((14, h["tx"] // scale14, h["ty"] // scale14))
    if dem_b:
        dem_full = decode_terrarium_dem(dem_b)
        if dem_full is not None:
            sub = 256 // scale14
            x0, y0 = (h["tx"] % scale14) * sub, (h["ty"] % scale14) * sub
            # 3x context around target tile for clear topographic relief
            pad = sub
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(256, x0 + sub + pad), min(256, y0 + sub + pad)
            patch = dem_full[ry0:ry1, rx0:rx1]
            pmin, pmax = float(np.percentile(patch, 2)), float(np.percentile(patch, 98))
            norm = np.clip((patch - pmin) / max(1.0, pmax - pmin) * 255.0, 0, 255).astype(np.uint8)
            cm = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
            cm_rgb = cv2.cvtColor(cm, cv2.COLOR_BGR2RGB)
            dem_up = cv2.resize(cm_rgb, (pw, ph), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(dem_up, (pw // 3, ph // 3), (2 * pw // 3, 2 * ph // 3), (255, 255, 255), 1)
            p3 = Image.fromarray(dem_up)
        else:
            p3 = Image.new("RGB", (pw, ph), (20, 25, 35))
    else:
        p3 = Image.new("RGB", (pw, ph), (20, 25, 35))

    # Panel 4: ESA Sentinel-2 z=13
    scale13 = 2 ** (h["z"] - 13)
    s2_b = s2_cache.get((13, h["tx"] // scale13, h["ty"] // scale13))
    if s2_b:
        s2_bgr = cv2.imdecode(np.frombuffer(s2_b, dtype=np.uint8), cv2.IMREAD_COLOR)
        if s2_bgr is not None:
            s2_rgb = cv2.cvtColor(s2_bgr, cv2.COLOR_BGR2RGB)
            sub13 = max(16, 256 // scale13)
            sx0 = (h["tx"] % scale13) * (256 // scale13)
            sy0 = (h["ty"] % scale13) * (256 // scale13)
            pad = sub13
            cx0, cy0 = max(0, sx0 - pad), max(0, sy0 - pad)
            cx1, cy1 = min(256, sx0 + sub13 + pad), min(256, sy0 + sub13 + pad)
            s2_crop = cv2.resize(s2_rgb[cy0:cy1, cx0:cx1], (pw, ph), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(s2_crop, (pw // 3, ph // 3), (2 * pw // 3, 2 * ph // 3), (52, 211, 153), 2)
            p4 = Image.fromarray(s2_crop)
        else:
            p4 = Image.new("RGB", (pw, ph), (20, 25, 35))
    else:
        p4 = Image.new("RGB", (pw, ph), (20, 25, 35))

    for k, panel in enumerate((p1, p2, p3, p4)):
        sheet.paste(panel, (4 + k * (pw + 4), header_h))

    civ_str = "WILD (>2.4km)" if h["civ_dist_m"] >= 9000 else f"Road {int(h['civ_dist_m'])}m"
    cap = (
        f"#{idx:02d} [{h['detector']}] {h['sector']} | Score {h['score']} | OOD {h.get('rarity_z', 0)}s | "
        f"{h['lat']:.6f}, {h['lng']:.6f} | ~{h['diam_m']}m | "
        f"Elev {h['elev_m']}m | Slope {h['slope_deg']}deg | TPI {h['tpi_m']}m | {civ_str} | S2={'OK' if s2_b else 'MISS'}"
    )
    draw.text((8, header_h + ph + 10), cap, fill=(225, 235, 248))
    sheet.save(out_path)
    return out_path


def run_batch14c(workers=48):
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    existing_pts = load_existing_finds()
    # Verify all 20 sectors are >= 5 km from all existing finds
    for s in BATCH14C_SECTORS:
        dmin = min_dist_to_existing_km(s["lat"], s["lng"], existing_pts)
        assert dmin >= 5.0, f"Sector {s['name']} too close to existing find ({dmin:.2f} km)"

    opt_tasks, aux_keys, sector_meta, region_map = [], set(), {}, {}
    for s in BATCH14C_SECTORS:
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
        for res in pex.map(analyze_tile_b14c, payloads, chunksize=16):
            if res is not None:
                tile_records.append(res)

    ood_hits = score_sector_ood(tile_records)
    ood_map = {r["key"]: r.get("rarity_z", 0.0) for r in tile_records}

    # Collect per-sector best hit per detector, enforcing >= 5 km separation from existing finds
    best_ring, best_rect, best_hough = {}, {}, {}
    for r in tile_records:
        rz = ood_map.get(r["key"], 0.0)
        for field, bucket in [("ring_hit", best_ring), ("rect_hit", best_rect), ("hit", best_hough)]:
            h = r.get(field)
            if h is not None:
                if min_dist_to_existing_km(h["lat"], h["lng"], existing_pts) < 5.0:
                    continue
                h["rarity_z"] = rz
                h["region"] = region_map.get(h["sector"], "")
                if h["sector"] not in bucket or h["score"] > bucket[h["sector"]]["score"]:
                    bucket[h["sector"]] = h

    for h in ood_hits:
        h["region"] = region_map.get(h["sector"], "")

    # Select top 12 distinct candidates (at most 1 per sector, balanced across detectors and regions)
    selected = []
    used_sectors = set()

    def pick_from(cands, limit):
        added = 0
        for h in cands:
            if added >= limit or len(selected) >= 12:
                break
            if h["sector"] in used_sectors:
                continue
            if min_dist_to_existing_km(h["lat"], h["lng"], existing_pts) < 5.0:
                continue
            selected.append(h)
            used_sectors.add(h["sector"])
            added += 1

    pick_from(sorted(best_ring.values(), key=lambda x: x["score"], reverse=True), 5)
    pick_from(sorted(best_rect.values(), key=lambda x: x["score"], reverse=True), 4)
    pick_from(sorted(best_hough.values(), key=lambda x: x["score"], reverse=True), 2)
    pick_from([h for h in ood_hits if h.get("slope_deg", 99) <= 12.0], 12 - len(selected))

    # Fetch ESA Sentinel-2 z=13 for all selected candidates
    s2_keys = set()
    for h in selected:
        sc13 = 2 ** (h["z"] - 13)
        s2_keys.add((13, h["tx"] // sc13, h["ty"] // sc13))
    s2_cache = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for z, x, y, d in ex.map(fetch_s2_tile, list(s2_keys)):
            if d:
                s2_cache[(z, x, y)] = d

    # Render individual 4-panel PNG contact sheets
    for idx, h in enumerate(selected, 1):
        fname = f"audit_{idx:02d}_{h['sector']}.png"
        out_path = os.path.join(OUT_DIR, fname)
        render_4panel_audit(h, idx, opt_cache, dem_cache, s2_cache, out_path)
        h["audit_image"] = out_path
        sc13 = 2 ** (h["z"] - 13)
        h["s2_tile_present"] = (13, h["tx"] // sc13, h["ty"] // sc13) in s2_cache

    t_total = time.time() - t_start

    raw_summary = {
        "batch": "14C",
        "engine_version": "7.1-fusion-b14c-sahara-andes",
        "tiles": {
            "optical_requested": len(opt_tasks),
            "optical_valid": len(opt_cache),
            "clouds_filtered": clouds_filtered,
            "dem": len(dem_cache),
            "civmask": len(civ_cache),
            "sentinel2": len(s2_cache),
            "sectors": len(BATCH14C_SECTORS),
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
    print(f"\nTop Batch 14C Candidates ({len(selected)}):")
    for idx, h in enumerate(selected, 1):
        print(
            f" #{idx:02d} {h['sector']} ({h['region']}) [{h['detector']}] score={h['score']} "
            f"ood={h.get('rarity_z', 0)} ({h['lat']:.6f}, {h['lng']:.6f}) ~{h['diam_m']}m "
            f"elev={h['elev_m']}m slope={h['slope_deg']}deg tpi={h['tpi_m']}m "
            f"civ={h['civ_dist_m']}m s2={h['s2_tile_present']} -> {os.path.basename(h['audit_image'])}"
        )


if __name__ == "__main__":
    run_batch14c()
