"""
Terra Incognita v7.3 — Batch 15B Global Volcanic Lava-Tube & Deep Karst Speleology Orbital Swarm.
20 brand-new frontier sectors (~980 optical tiles at z=16), guaranteed >=5 km separation from all
26 existing finds in terra_incognita_finds_v72.geojson and all Batch 13B & 14B sectors.
Combines:
  - Standard v5 PitDepth+DEM detector
  - Haze-Invariant BlackHatPit+DEM detector (morphological black-hat local contrast on L channel)
  - Sector-Relative 18-D OOD Rarity Ranker
  - ExG Vegetation Filter + CivMask Road Exclusion + HSV Cloud Gate + ESA Sentinel-2 z=13 Cross-Sensor
Outputs individual 4-panel visual audit PNGs (Optical RGB | CLAHE + Target | AWS DEM Relief | ESA Sentinel-2 z=13)
for the top 12 distinct candidates in /tmp/terra_v7/b15b/audit_*.png.
"""
import glob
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
    fetch_optical_tile, fetch_dem_tile, fetch_civ_tile, fetch_s2_tile,
    latlng_to_tile, tile_pixel_to_latlng, mpp, analyze_tile_v5, score_sector_ood,
    decode_terrarium_dem, decode_civ_distance_m,
)

BATCH15B_SECTORS = [
    # 1. Iceland Volcanic Shield & Rift Lava Fields (9 sectors)
    {"name": "B15B_Iceland_Trolladyngja_W", "region": "Central Iceland", "lat": 64.930, "lng": -17.480, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Trolladyngja_S", "region": "Central Iceland", "lat": 64.800, "lng": -17.240, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Odadahraun_SW", "region": "Central Iceland", "lat": 65.115, "lng": -17.180, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Odadahraun_S", "region": "Central Iceland", "lat": 65.170, "lng": -16.620, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Theistareykir_Lava", "region": "North Iceland", "lat": 65.870, "lng": -16.960, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Gjastykki_Rift", "region": "North Iceland", "lat": 65.835, "lng": -16.750, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Hallmundarhraun_SW", "region": "West Iceland", "lat": 64.735, "lng": -20.660, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Eldhraun_South", "region": "South Iceland", "lat": 63.840, "lng": -18.180, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Iceland_Askja_NW_Flank", "region": "Central Iceland", "lat": 65.145, "lng": -16.960, "z": 16, "mode": "cave", "radius": 3},
    # 2. Saudi Arabia Harrat Pahoehoe Lava-Tube Fields (5 sectors)
    {"name": "B15B_Saudi_Khaybar_West_Pahoehoe", "region": "Harrat Khaybar, Saudi Arabia", "lat": 25.720, "lng": 39.620, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Saudi_Khaybar_East_Tubes", "region": "Harrat Khaybar, Saudi Arabia", "lat": 25.660, "lng": 40.120, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Saudi_Rahat_North_Lava", "region": "Harrat Rahat, Saudi Arabia", "lat": 23.620, "lng": 39.950, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Saudi_Kishb_Central_Tubes", "region": "Harrat Kishb, Saudi Arabia", "lat": 22.840, "lng": 41.360, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Saudi_AlHarrah_North", "region": "Harrat al-Harrah, Saudi Arabia", "lat": 31.120, "lng": 38.920, "z": 16, "mode": "cave", "radius": 3},
    # 3. Oman Dhofar / Jebel Akhdar / Selma Karst (3 sectors)
    {"name": "B15B_Oman_Jebel_Akhdar_Karst", "region": "Western Hajar, Oman", "lat": 23.095, "lng": 57.640, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Oman_Selma_East_Karst", "region": "Eastern Hajar, Oman", "lat": 22.855, "lng": 59.135, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Oman_Dhofar_West_Qamar", "region": "Dhofar, Oman", "lat": 16.920, "lng": 53.720, "z": 16, "mode": "cave", "radius": 3},
    # 4. Nullarbor Central-South Treeless Limestone Plateau (3 sectors)
    {"name": "B15B_Nullarbor_Forrest_Central", "region": "Western Australia", "lat": -31.020, "lng": 128.080, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Nullarbor_Mundrabilla_E", "region": "Western Australia", "lat": -31.640, "lng": 128.180, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B15B_Nullarbor_NullarborRH_NW", "region": "South Australia", "lat": -31.220, "lng": 130.150, "z": 16, "mode": "cave", "radius": 3},
]

PRIOR_SECTOR_CENTERS = [
    # Batch 13B (20 sectors)
    ("B13B_Iceland_Hallmundarhraun_W", 64.785, -20.520),
    ("B13B_Iceland_Hallmundarhraun_E", 64.815, -20.280),
    ("B13B_Iceland_Eldgja_Central_Tube", 63.960, -18.610),
    ("B13B_Iceland_Eldgja_NE_Flows", 64.085, -18.420),
    ("B13B_Iceland_Odadahraun_NW", 65.245, -17.160),
    ("B13B_Iceland_Krafla_North_Rift", 65.775, -16.780),
    ("B13B_Iceland_Bardarbunga_W_Troll", 64.890, -17.560),
    ("B13B_Iceland_Askja_SW_Dyngju", 64.960, -17.180),
    ("B13B_Nullarbor_Cocklebiddy_E", -31.840, 126.420),
    ("B13B_Nullarbor_Madura_South", -31.860, 127.180),
    ("B13B_Nullarbor_Loongana_SE", -31.380, 127.420),
    ("B13B_Nullarbor_Forrest_SW", -31.340, 127.940),
    ("B13B_Nullarbor_Eucla_NW", -31.420, 128.620),
    ("B13B_Nullarbor_Koonalda_SE", -31.680, 129.040),
    ("B13B_Oman_Samhan_NW_Karst", 17.380, 54.520),
    ("B13B_Oman_Dhofar_Tayq_West", 17.160, 54.840),
    ("B13B_Oman_Selma_North_Plateau", 22.880, 58.920),
    ("B13B_Oman_Selma_South_Doline", 22.760, 59.060),
    ("B13B_Saudi_Khaybar_Abyad_Tube", 25.660, 39.820),
    ("B13B_Saudi_AlUla_Harrat_Uwayrid", 26.680, 39.840),
    # Batch 14B (20 sectors)
    ("B14B_Iceland_Trolladyngja_N", 64.965, -17.360),
    ("B14B_Iceland_Odadahraun_East", 65.195, -16.450),
    ("B14B_Iceland_Kverkfjoll_N_Holuhraun", 64.855, -16.690),
    ("B14B_Iceland_Lakagigar_SW", 64.060, -18.230),
    ("B14B_Iceland_Lakagigar_NE", 64.145, -18.140),
    ("B14B_Iceland_Veidivotn_North", 64.235, -18.720),
    ("B14B_Iceland_Krafla_South_Rift", 65.650, -16.820),
    ("B14B_Iceland_Askja_SE_Vikrahraun", 65.035, -16.580),
    ("B14B_Nullarbor_Rawlinna_SE", -31.220, 125.780),
    ("B14B_Nullarbor_Haig_South", -31.320, 126.350),
    ("B14B_Nullarbor_Nurina_North", -31.280, 126.880),
    ("B14B_Nullarbor_Mundrabilla_NW", -31.520, 127.680),
    ("B14B_Nullarbor_Reid_South", -31.120, 128.450),
    ("B14B_Nullarbor_Koonalda_NE", -31.320, 129.550),
    ("B14B_Oman_Samhan_East", 17.310, 54.960),
    ("B14B_Oman_Dhofar_North_Nejd", 17.460, 54.720),
    ("B14B_Oman_Selma_West_Hajar", 22.840, 58.780),
    ("B14B_Saudi_Khaybar_North_Tubes", 25.880, 39.950),
    ("B14B_Saudi_Khaybar_South_Rift", 25.440, 39.920),
    ("B14B_Saudi_AlHarrah_Central", 30.820, 39.180),
]


def haversine_km(lat1, lng1, lat2, lng2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def verify_separation():
    with open("/tmp/terra_v7/terra_incognita_finds_v72.geojson") as f:
        gj = json.load(f)
    existing = [
        (feat["properties"]["id"], feat["geometry"]["coordinates"][1], feat["geometry"]["coordinates"][0])
        for feat in gj["features"]
    ]

    min_sep = 1e9
    closest_pair = None
    for i, s in enumerate(BATCH15B_SECTORS):
        for eid, elat, elng in existing:
            d = haversine_km(s["lat"], s["lng"], elat, elng)
            if d < min_sep:
                min_sep, closest_pair = d, (s["name"], eid)
            if d < 5.0:
                raise ValueError(f"Sector {s['name']} too close to existing find {eid}: {d:.2f} km")
        for bname, blat, blng in PRIOR_SECTOR_CENTERS:
            d = haversine_km(s["lat"], s["lng"], blat, blng)
            if d < min_sep:
                min_sep, closest_pair = d, (s["name"], bname)
            if d < 5.0:
                raise ValueError(f"Sector {s['name']} too close to prior sector {bname}: {d:.2f} km")
        for j in range(i + 1, len(BATCH15B_SECTORS)):
            s2 = BATCH15B_SECTORS[j]
            d = haversine_km(s["lat"], s["lng"], s2["lat"], s2["lng"])
            if d < min_sep:
                min_sep, closest_pair = d, (s["name"], s2["name"])
            if d < 5.0:
                raise ValueError(f"Sector {s['name']} too close to {s2['name']}: {d:.2f} km")
    print(
        f"[SEP CHECK PASS] Minimum separation across 20 B15B sectors vs {len(existing)} finds & "
        f"{len(PRIOR_SECTOR_CENTERS)} B13B/B14B sectors: {min_sep:.2f} km ({closest_pair[0]} <-> {closest_pair[1]})"
    )


def passes_cloud_gate(opt_bytes):
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return False
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 25)).mean()) <= 0.15


def analyze_tile_b15b(payload):
    """Runs v5 PitDepth+DEM analyzer plus haze-invariant BlackHatPit+DEM detector."""
    res = analyze_tile_v5(payload)
    if res is None:
        return None

    sector_name, mode, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux = payload
    bgr = cv2.imdecode(np.frombuffer(opt_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return res

    lat_c, lng_c = tile_pixel_to_latlng(tx, ty, 128, 128, z)
    px_m = mpp(lat_c, z)

    elev_grid = slope_grid = tpi_grid = civ_dist_grid = None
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

    if civ_bytes:
        civ_full = decode_civ_distance_m(civ_bytes, lat_c, z_aux)
        if civ_full is not None:
            scale = 2 ** (z - z_aux)
            sub_size = 256 // scale
            x0, y0 = (tx % scale) * sub_size, (ty % scale) * sub_size
            civ_dist_grid = cv2.resize(civ_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)

    b_ch, g_ch, r_ch = cv2.split(bgr.astype(np.float32))
    exg = (2.0 * g_ch - r_ch - b_ch) / (r_ch + g_ch + b_ch + 1.0)
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]

    # Morphological Black-Hat on L channel: finds compact dark pits/dolines/skylights regardless of albedo/haze
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    bhat = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, kern)
    bhat_thresh = max(34, int(np.percentile(bhat, 99.0)))
    mask = ((bhat >= bhat_thresh) & (L < 68)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_hit = res["hit"]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 14 or area > 2200:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 10:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.34:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        if cx < 18 or cx > 238 or cy < 18 or cy > 238:
            continue
        civ_m = float(civ_dist_grid[cy, cx]) if civ_dist_grid is not None else 9999.0
        if civ_m < 150.0:
            continue
        roi_exg = exg[max(0, y - 4):min(256, y + h + 4), max(0, x - 4):min(256, x + w + 4)]
        if float(np.percentile(roi_exg, 80)) > 0.040:
            continue
        slope_deg = float(slope_grid[cy, cx]) if slope_grid is not None else 0.0
        elev_m = float(elev_grid[cy, cx]) if elev_grid is not None else 0.0
        tpi_m = float(tpi_grid[cy, cx]) if tpi_grid is not None else 0.0
        if slope_deg > 16.0 or tpi_m > 0.60:
            continue

        inner_mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.drawContours(inner_mask, [cnt], -1, 255, -1)
        dil_ring = cv2.dilate(inner_mask, np.ones((15, 15), np.uint8)) - cv2.dilate(inner_mask, np.ones((3, 3), np.uint8))
        inner_L = float(L[inner_mask > 0].mean())
        inner_min = float(L[inner_mask > 0].min())
        ring_vals = L[dil_ring > 0]
        if ring_vals.size < 20:
            continue
        ring_L, ring_std = float(ring_vals.mean()), float(ring_vals.std())
        rim_drop = ring_L - inner_L
        if rim_drop < 28.0 or ring_std > 30.0:
            continue

        if len(contours) > 12:
            continue

        diam_m = 2.0 * math.sqrt(area / math.pi) * px_m
        tpi_bonus = max(0.0, min(14.0, -tpi_m * 6.0))
        flat_bonus = max(0.0, (12.0 - slope_deg) * 0.85)
        dark_bonus = max(0.0, (40.0 - inner_min) * 0.35)
        score = min(97.0, 20.0 + rim_drop * 0.45 + circ * 22.0 + tpi_bonus + flat_bonus + dark_bonus - ring_std * 0.30)
        if best_hit is None or score > best_hit["score"]:
            lat_h, lng_h = tile_pixel_to_latlng(tx, ty, cx, cy, z)
            best_hit = {
                "sector": sector_name, "mode": "cave", "detector": "BlackHatPit+DEM",
                "score": round(score, 1), "lat": round(lat_h, 6), "lng": round(lng_h, 6),
                "z": z, "tx": tx, "ty": ty, "cx": cx, "cy": cy,
                "diam_m": round(diam_m, 1), "elev_m": round(elev_m, 1),
                "slope_deg": round(slope_deg, 1), "tpi_m": round(tpi_m, 2),
                "civ_dist_m": round(min(9999.0, civ_m), 0), "fft_aniso": res["fft_aniso"],
                "bbox": [x, y, w, h],
            }
    res["hit"] = best_hit
    return res


def render_4panel_audit(idx, h, opt_cache, dem_cache, s2_cache, out_path):
    """4-Panel Forensic Audit: Optical RGB | CLAHE + Target | AWS DEM Relief | ESA Sentinel-2 z=13."""
    pw, ph = 256, 256
    hdr_h, ftr_h = 34, 42
    w_tot = pw * 4 + 20
    h_tot = hdr_h + ph + ftr_h
    sheet = Image.new("RGB", (w_tot, h_tot), (14, 18, 26))
    draw = ImageDraw.Draw(sheet)

    key_opt = (h["z"], h["tx"], h["ty"])
    scale14 = 2 ** (h["z"] - 14)
    key14 = (14, h["tx"] // scale14, h["ty"] // scale14)
    scale13 = 2 ** (h["z"] - 13)
    key13 = (13, h["tx"] // scale13, h["ty"] // scale13)

    # Panel 1: Optical RGB (clean)
    bgr = cv2.imdecode(np.frombuffer(opt_cache[key_opt], np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    p1 = Image.fromarray(rgb)

    # Panel 2: CLAHE + Target overlay
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    ov = cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)
    if "bbox" in h:
        bx, by, bw, bh = h["bbox"]
        cv2.rectangle(ov, (max(0, bx - 4), max(0, by - 4)), (min(255, bx + bw + 4), min(255, by + bh + 4)), (255, 80, 80), 2)
    else:
        cv2.rectangle(ov, (18, 18), (238, 238), (251, 191, 36), 2)
    cv2.drawMarker(ov, (h["cx"], h["cy"]), (52, 211, 153), cv2.MARKER_CROSS, 14, 2)
    p2 = Image.fromarray(ov)

    # Panel 3: AWS DEM Relief
    dem_b = dem_cache.get(key14)
    if dem_b:
        dem = decode_terrarium_dem(dem_b)
        sub = 256 // scale14
        x0, y0 = (h["tx"] % scale14) * sub, (h["ty"] % scale14) * sub
        crop = cv2.resize(dem[y0:y0 + sub, x0:x0 + sub], (256, 256), interpolation=cv2.INTER_LINEAR)
        norm = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        dem_rgb = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        cv2.drawMarker(dem_rgb, (h["cx"], h["cy"]), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
        p3 = Image.fromarray(dem_rgb)
    else:
        p3 = Image.new("RGB", (256, 256), (30, 35, 45))

    # Panel 4: ESA Sentinel-2 z=13 Cross-Sensor
    s2_b = s2_cache.get(key13)
    s2_ok = False
    if s2_b:
        s2_bgr = cv2.imdecode(np.frombuffer(s2_b, np.uint8), cv2.IMREAD_COLOR)
        if s2_bgr is not None:
            s2_ok = True
            s2_rgb = cv2.cvtColor(s2_bgr, cv2.COLOR_BGR2RGB)
            sub13 = max(16, 256 // scale13)
            sx0 = (h["tx"] % scale13) * (256 // scale13)
            sy0 = (h["ty"] % scale13) * (256 // scale13)
            pad = sub13
            cx0, cy0 = max(0, sx0 - pad), max(0, sy0 - pad)
            cx1, cy1 = min(256, sx0 + sub13 + pad), min(256, sy0 + sub13 + pad)
            s2_crop = cv2.resize(s2_rgb[cy0:cy1, cx0:cx1], (256, 256), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(s2_crop, (85, 85), (171, 171), (52, 211, 153), 1)
            p4 = Image.fromarray(s2_crop)
        else:
            p4 = Image.new("RGB", (256, 256), (20, 25, 35))
    else:
        p4 = Image.new("RGB", (256, 256), (20, 25, 35))

    labels = ["1. OPTICAL RGB (z=16)", "2. CLAHE + TARGET", "3. AWS DEM RELIEF", "4. ESA SENTINEL-2 (z=13)"]
    for k, (panel, lbl) in enumerate(zip((p1, p2, p3, p4), labels)):
        x_off = 4 + k * (pw + 4)
        draw.text((x_off + 4, 10), lbl, fill=(180, 205, 240))
        sheet.paste(panel, (x_off, hdr_h))

    civ_str = ">2.4 km wild" if h["civ_dist_m"] >= 9000 else f"Road {h['civ_dist_m']/1000.0:.2f} km"
    rz_str = f"OOD {h.get('rarity_z', 0)}s"
    px_stats = ""
    if "bbox" in h:
        bx, by, bw, bh = h["bbox"]
        roi = rgb[by:by + bh, bx:bx + bw]
        if roi.size > 0:
            px_stats = f" | RGBmin={int(roi.min())} mean={int(roi.mean())}"

    line1 = (
        f"#{idx:02d} [{h['detector']}] {h['sector']} ({h['region']}) | "
        f"Score {h['score']} | {rz_str} | {h['lat']:.6f}, {h['lng']:.6f}{px_stats}"
    )
    line2 = (
        f"Scale ~{h['diam_m']} m | Elev {h['elev_m']} m | Slope {h['slope_deg']} deg | "
        f"TPI {h['tpi_m']} m | {civ_str} | S2={'OK' if s2_ok else 'MISS'}"
    )
    draw.text((8, hdr_h + ph + 6), line1, fill=(240, 246, 255))
    draw.text((8, hdr_h + ph + 22), line2, fill=(165, 210, 235))

    sheet.save(out_path)
    return s2_ok


def run_batch15b(out_dir="/tmp/terra_v7/b15b", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "audit_*.png")):
        os.remove(old)
    verify_separation()
    t_start = time.time()

    region_map = {s["name"]: s["region"] for s in BATCH15B_SECTORS}
    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in BATCH15B_SECTORS:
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
        for res in pex.map(analyze_tile_b15b, payloads, chunksize=16):
            if res is not None:
                tile_records.append(res)

    ood_hits = score_sector_ood(tile_records)
    ood_map = {r["key"]: r.get("rarity_z", 0.0) for r in tile_records}

    best_cv = {}
    for r in tile_records:
        h = r["hit"]
        if h is not None:
            h["rarity_z"] = ood_map.get(r["key"], 0.0)
            h["region"] = region_map[h["sector"]]
            if h["sector"] not in best_cv or h["score"] > best_cv[h["sector"]]["score"]:
                best_cv[h["sector"]] = h

    cave_hits = sorted(best_cv.values(), key=lambda x: x["score"], reverse=True)[:10]
    top_ood = []
    for h in ood_hits:
        if h["sector"] not in best_cv:
            h["region"] = region_map[h["sector"]]
            top_ood.append(h)

    all_top = (cave_hits + top_ood)[:12]

    s2_keys = set()
    for h in all_top:
        sc13 = 2 ** (h["z"] - 13)
        s2_keys.add((13, h["tx"] // sc13, h["ty"] // sc13))
    s2_cache = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for z, x, y, d in ex.map(fetch_s2_tile, list(s2_keys)):
            if d:
                s2_cache[(z, x, y)] = d

    for idx, h in enumerate(all_top, 1):
        fname = f"audit_{idx:02d}_{h['sector']}.png"
        fpath = os.path.join(out_dir, fname)
        s2_ok = render_4panel_audit(idx, h, opt_cache, dem_cache, s2_cache, fpath)
        h["s2_verified"] = s2_ok
        h["image_path"] = fpath

    t_total = time.time() - t_start

    raw_summary = {
        "engine_version": "7.3-Batch15B-Speleology",
        "sectors": len(BATCH15B_SECTORS),
        "optical_requested": len(opt_tasks),
        "optical_valid": len(opt_cache),
        "clouds_filtered": clouds_filtered,
        "dem": len(dem_cache),
        "civmask": len(civ_cache),
        "sentinel2": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "candidates": all_top,
    }
    with open(os.path.join(out_dir, "raw_sweep.json"), "w") as f:
        json.dump(raw_summary, f, indent=2)

    print(json.dumps({k: v for k, v in raw_summary.items() if k != "candidates"}, indent=2))
    print(f"\nTop Batch 15B Candidates ({len(all_top)}):")
    for idx, h in enumerate(all_top, 1):
        print(
            f" #{idx:02d} {h['sector']} [{h['detector']}] score={h['score']} ood={h.get('rarity_z', 0)} "
            f"{h['lat']}, {h['lng']} ~{h['diam_m']}m elev={h['elev_m']}m slope={h['slope_deg']}deg "
            f"tpi={h['tpi_m']}m civ={h['civ_dist_m']}m -> {h['image_path']}"
        )


if __name__ == "__main__":
    run_batch15b()
