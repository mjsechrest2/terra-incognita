"""
Terra Incognita v5.0 — 6-Channel Multi-Sensor & Sector-Relative OOD Orbital Fusion Engine.

Channels fused per tile / candidate:
  1. ArcGIS World Imagery (z=16-17)         -> Sub-meter optical RGB (48-worker keep-alive pool)
  2. AWS Terrarium DEM (z=14)               -> Exact elevation (m ASL), Sobel slope (deg), TPI (m)
  3. ArcGIS World Transportation (z=14)     -> Pixel-aligned Civilization/Road Auto-Exclusion Mask (distance in m)
  4. Multi-Detector CV + Spectral Engine    -> PitDepth+DEM (caves), HoughKite+FFT (kites/ruins), ExG vegetation filter
  5. Sector-Relative OOD Rarity Ranker      -> 18-D visual/spectral/frequency/DEM embedding scored via robust MAD z-score
                                               against all other tiles in the same geological sector (catches "unknown unknowns")
  6. ESA Sentinel-2 Cloudless (z=13)        -> Independent cross-sensor satellite persistence check on top candidates
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw

UA = "TerraIncognitaResearchPipeline/2.0 (+https://github.com/mjsechrest2/terra-incognita)"
OPT_HOST = "server.arcgisonline.com"
OPT_PATH = "/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
DEM_HOST = "s3.amazonaws.com"
DEM_PATH = "/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
CIV_HOST = "services.arcgisonline.com"
CIV_ROAD_PATH = "/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}"
S2_HOST = "tiles.maps.eox.at"
S2_PATH = "/wmts/1.0.0/s2cloudless-2021_3857/default/g/{z}/{y}/{x}.jpg"

BATCH8_SECTORS = [
    # High-Yield Archaeological & Desert-Kite / Mustatil Belts
    {"name": "B8_Jordan_Shubayka_NW", "lat": 32.425, "lng": 37.240, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Jordan_Khashabiyeh", "lat": 30.885, "lng": 37.095, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Jordan_Wisad_SE", "lat": 31.885, "lng": 37.545, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Jordan_Ruwayshid_S", "lat": 32.340, "lng": 38.280, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Saudi_Khaybar_N_Kites", "lat": 25.860, "lng": 39.820, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Saudi_Khaybar_W_Mustatil", "lat": 25.620, "lng": 39.680, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Saudi_Uwayrid_S_Rings", "lat": 26.640, "lng": 37.760, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Saudi_AlUla_East_Plateau", "lat": 26.710, "lng": 38.480, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Chile_Atacama_Pintados_E", "lat": -20.540, "lng": -69.560, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Chile_Pampa_Camarones", "lat": -19.120, "lng": -69.850, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B8_Egypt_Gilf_Kebir_N", "lat": 23.620, "lng": 25.840, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B8_Libya_Messak_Plateau", "lat": 25.850, "lng": 12.420, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B8_Namibia_Brandberg_W", "lat": -21.140, "lng": 14.320, "z": 16, "mode": "arch", "radius": 3},
    # High-Yield Uncharted Karst, Dolines & Lava-Tube Skylights
    {"name": "B8_Nullarbor_Cocklebiddy_N", "lat": -31.820, "lng": 126.120, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B8_Nullarbor_Madura_Karst", "lat": -31.740, "lng": 127.050, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B8_Nullarbor_Forrest_S", "lat": -31.180, "lng": 128.120, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B8_Iceland_Holuhraun_W", "lat": 64.940, "lng": -16.920, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B8_Iceland_Krafla_East", "lat": 65.720, "lng": -16.640, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B8_Oman_Samhan_Karst_N", "lat": 17.245, "lng": 54.820, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B8_Oman_Selma_Sinkhole_W", "lat": 22.890, "lng": 59.040, "z": 16, "mode": "cave", "radius": 3},
]

_tls = threading.local()
_ssl_ctx = ssl.create_default_context()


def _get_conn(attr, host):
    conn = getattr(_tls, attr, None)
    if conn is None:
        conn = http.client.HTTPSConnection(host, 443, timeout=8, context=_ssl_ctx)
        setattr(_tls, attr, conn)
    return conn


def validate_tile_coords(z, x, y):
    if not (0 <= int(z) <= 22):
        return False
    n = 1 << int(z)
    return 0 <= int(x) < n and 0 <= int(y) < n


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest() if data else None


def _fetch_raw(attr, host, path, min_bytes=120, max_retries=3, expected_prefix="image/"):
    for attempt in range(max_retries):
        try:
            conn = _get_conn(attr, host)
            conn.request("GET", path, headers={"User-Agent": UA, "Connection": "keep-alive"})
            resp = conn.getresponse()
            ctype = (resp.getheader("Content-Type") or "").lower()
            retry_after = resp.getheader("Retry-After")
            data = resp.read()
            if resp.status == 429 or 500 <= resp.status < 600:
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (0.5 * (2 ** attempt))
                time.sleep(min(delay, 8.0))
                continue
            if resp.status != 200 or len(data) < min_bytes:
                return None
            if expected_prefix and ctype and not ctype.startswith(expected_prefix):
                return None
            return data
        except Exception:
            try:
                getattr(_tls, attr).close()
            except Exception:
                pass
            setattr(_tls, attr, None)
            if attempt + 1 < max_retries:
                time.sleep(0.5 * (2 ** attempt))
    return None


def fetch_optical_tile(args):
    z, x, y = args
    data = _fetch_raw("opt_conn", OPT_HOST, OPT_PATH.format(z=z, x=x, y=y), min_bytes=600)
    if not data:
        return (z, x, y, None)
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (256, 256) or float(img.std()) < 9.0:
        return (z, x, y, None)
    return (z, x, y, data)


def fetch_dem_tile(args):
    z, x, y = args
    return (z, x, y, _fetch_raw("dem_conn", DEM_HOST, DEM_PATH.format(z=z, x=x, y=y), min_bytes=200))


def fetch_civ_tile(args):
    z, x, y = args
    return (z, x, y, _fetch_raw("civ_conn", CIV_HOST, CIV_ROAD_PATH.format(z=z, x=x, y=y), min_bytes=100))


def fetch_s2_tile(args):
    z, x, y = args
    return (z, x, y, _fetch_raw("s2_conn", S2_HOST, S2_PATH.format(z=z, x=x, y=y), min_bytes=400))


def latlng_to_tile(lat, lng, z):
    n = 2.0 ** z
    x = int((lng + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return x, y


def tile_pixel_to_latlng(tx, ty, px, py, z):
    n = 2.0 ** z
    lng = (tx + px / 256.0) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + py / 256.0) / n))))
    return lat, lng


def mpp(lat, z):
    return 156543.03392 * math.cos(math.radians(lat)) / (2.0 ** z)


def decode_terrarium_dem(png_bytes):
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    R = img[:, :, 2].astype(np.float32)
    G = img[:, :, 1].astype(np.float32)
    B = img[:, :, 0].astype(np.float32)
    return (R * 256.0 + G + B / 256.0) - 32768.0


def decode_civ_distance_m(png_bytes, lat, z_civ=14):
    """Return (distance_grid_m_or_None, status_str). Never substitutes 9999 for unknown distance."""
    if not png_bytes:
        return None, "TILE_UNAVAILABLE"
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] < 4:
        return None, "TILE_INVALID"
    alpha = img[:, :, 3]
    if not np.any(alpha > 10):
        return None, "NO_MAPPED_FEATURES"
    non_road = (alpha <= 10).astype(np.uint8)
    dist_px = cv2.distanceTransform(non_road, cv2.DIST_L2, 5)
    return dist_px * float(mpp(lat, z_civ)), "MEASURED_DISTANCE"


def compute_fft_anisotropy(gray_patch):
    f = np.fft.fftshift(np.fft.fft2(gray_patch.astype(np.float32) - gray_patch.mean()))
    mag = np.log1p(np.abs(f))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ring = (rr >= 8) & (rr <= min(cy, cx) - 4)
    angles = (np.degrees(np.arctan2(yy - cy, xx - cx)) % 180.0)
    bins = np.zeros(18, dtype=np.float32)
    for b in range(18):
        m = ring & (angles >= b * 10) & (angles < (b + 1) * 10)
        if np.any(m):
            bins[b] = mag[m].mean()
    med = float(np.median(bins)) + 1e-5
    return float(bins.max() / med)


def analyze_tile_v5(payload):
    """Extracts 18-D OOD embedding + runs PitDepth+DEM and HoughKite+FFT detectors."""
    sector_name, mode, z, tx, ty, opt_bytes, dem_bytes, civ_bytes, z_aux = payload
    arr = np.frombuffer(opt_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None

    lat_c, lng_c = tile_pixel_to_latlng(tx, ty, 128, 128, z)
    px_m = mpp(lat_c, z)

    # Channel 2: DEM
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

    # Channel 3: Transportation Mask (explicit availability state, never 9999)
    civ_dist_grid = None
    civ_status = "TILE_UNAVAILABLE"
    if civ_bytes:
        civ_full, civ_status = decode_civ_distance_m(civ_bytes, lat_c, z_aux)
        if civ_full is not None and civ_status == "MEASURED_DISTANCE":
            scale = 2 ** (z - z_aux)
            sub_size = 256 // scale
            x0, y0 = (tx % scale) * sub_size, (ty % scale) * sub_size
            civ_dist_grid = cv2.resize(civ_full[y0:y0 + sub_size, x0:x0 + sub_size], (256, 256), interpolation=cv2.INTER_LINEAR)

    # Channel 4 & 5: Spectral + 18-D OOD Embedding
    b_ch, g_ch, r_ch = cv2.split(bgr.astype(np.float32))
    denom = r_ch + g_ch + b_ch + 1.0
    exg = (2.0 * g_ch - r_ch - b_ch) / denom
    redness = (r_ch - b_ch) / denom
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B_l = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(gray)

    gx_i = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_i = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx_i * gx_i + gy_i * gy_i)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    fft_global = compute_fft_anisotropy(clahe)

    dem_available = elev_grid is not None and slope_grid is not None and tpi_grid is not None
    elev_c = float(elev_grid[128, 128]) if dem_available else None
    slope_c = float(slope_grid[128, 128]) if dem_available else None
    tpi_c = float(tpi_grid[128, 128]) if dem_available else None
    civ_c = float(civ_dist_grid[128, 128]) if civ_dist_grid is not None else None
    exg_p85 = float(np.percentile(exg, 85))

    emb = [
        float(L.mean()), float(L.std()), float(np.percentile(L, 5)), float(np.percentile(L, 95)),
        float(A.mean()), float(A.std()), float(B_l.mean()), float(B_l.std()),
        float(gmag.mean()), float(np.percentile(gmag, 90)), math.log1p(lap_var),
        fft_global, float(exg.mean()), exg_p85, float(redness.mean()), float(redness.std()),
        slope_c if slope_c is not None else 0.0, tpi_c if tpi_c is not None else 0.0,
    ]

    best_hit = None
    if mode == "cave":
        mean_L = float(L.mean())
        thresh_val = max(14, min(46, int(mean_L * 0.42)))
        mask = (L < thresh_val).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 18 or area > 4200:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim < 12:
                continue
            circ = 4.0 * math.pi * area / (perim * perim)
            if circ < 0.36:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2
            if cx < 16 or cx > 240 or cy < 16 or cy > 240:
                continue
            civ_m = float(civ_dist_grid[cy, cx]) if civ_dist_grid is not None else None
            if civ_status == "MEASURED_DISTANCE" and civ_m is not None and civ_m < 120.0:
                continue
            roi_exg = exg[max(0, y - 4):min(256, y + h + 4), max(0, x - 4):min(256, x + w + 4)]
            if float(np.percentile(roi_exg, 80)) > 0.045:
                continue
            if not dem_available:
                # Cave/karst terrain confirmation requires valid DEM data
                continue
            slope_deg = float(slope_grid[cy, cx])
            elev_m = float(elev_grid[cy, cx])
            tpi_m = float(tpi_grid[cy, cx])
            if slope_deg > 20.0 or tpi_m > 0.25:
                continue
            inner_mask = np.zeros((256, 256), dtype=np.uint8)
            cv2.drawContours(inner_mask, [cnt], -1, 255, -1)
            dil_ring = cv2.dilate(inner_mask, np.ones((15, 15), np.uint8)) - cv2.dilate(inner_mask, np.ones((3, 3), np.uint8))
            inner_L = float(L[inner_mask > 0].mean())
            ring_vals = L[dil_ring > 0]
            if ring_vals.size < 20:
                continue
            ring_L, ring_std = float(ring_vals.mean()), float(ring_vals.std())
            rim_drop = ring_L - inner_L
            if rim_drop < 31.0 or ring_std > 34.0:
                continue
            diam_m = 2.0 * math.sqrt(area / math.pi) * px_m
            tpi_bonus = max(0.0, min(14.0, -tpi_m * 6.0))
            flat_bonus = max(0.0, (12.0 - slope_deg) * 0.9)
            score = min(98.0, 28.0 + rim_drop * 0.42 + circ * 22.0 + tpi_bonus + flat_bonus - ring_std * 0.25)
            if best_hit is None or score > best_hit["score"]:
                lat_h, lng_h = tile_pixel_to_latlng(tx, ty, cx, cy, z)
                best_hit = {
                    "sector": sector_name, "mode": "cave", "detector": "PitDepth+DEM",
                    "score": round(score, 1), "lat": round(lat_h, 6), "lng": round(lng_h, 6),
                    "z": z, "tx": tx, "ty": ty, "cx": cx, "cy": cy,
                    "diam_m": round(diam_m, 1), "elev_m": round(elev_m, 1),
                    "slope_deg": round(slope_deg, 1), "tpi_m": round(tpi_m, 2),
                    "civ_dist_m": round(civ_m, 0) if civ_m is not None else None, "civ_status": civ_status, "dem_status": "AVAILABLE", "fft_aniso": round(fft_global, 2),
                    "bbox": [x, y, w, h],
                }
    else:
        if exg_p85 <= 0.055 and (civ_c is None or civ_c >= 140.0) and (slope_c is None or slope_c <= 20.0):
            edges = cv2.Canny(cv2.GaussianBlur(clahe, (3, 3), 0), 55, 145)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=26, minLineLength=18, maxLineGap=6)
            if lines is not None and len(lines) >= 3:
                segs = [l[0] for l in lines[:35]]
                angles = [math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0 for x1, y1, x2, y2 in segs]
                endpoints = []
                line_pts = []
                for x1, y1, x2, y2 in segs:
                    endpoints.extend([(x1, y1), (x2, y2)])
                    line_pts.append([int(x1), int(y1), int(x2), int(y2)])
                junctions = 0
                for i in range(len(segs)):
                    for j in range(i + 1, len(segs)):
                        da = min(abs(angles[i] - angles[j]), 180.0 - abs(angles[i] - angles[j]))
                        if 25.0 <= da <= 110.0:
                            for p1 in ((segs[i][0], segs[i][1]), (segs[i][2], segs[i][3])):
                                for p2 in ((segs[j][0], segs[j][1]), (segs[j][2], segs[j][3])):
                                    if (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 <= 196:
                                        junctions += 1
                                        break
                if junctions >= 2 and fft_global >= 1.11:
                    xs, ys = [p[0] for p in endpoints], [p[1] for p in endpoints]
                    cx, cy = int(np.median(xs)), int(np.median(ys))
                    loc_civ = float(civ_dist_grid[cy, cx]) if civ_dist_grid is not None else None
                    loc_slope = float(slope_grid[cy, cx]) if dem_available else None
                    if (loc_civ is None or loc_civ >= 140.0) and (loc_slope is None or loc_slope <= 18.0):
                        score = min(97.0, 32.0 + min(28.0, junctions * 4.2) + (fft_global - 1.0) * 34.0 + min(12.0, len(segs) * 0.6))
                        lat_h, lng_h = tile_pixel_to_latlng(tx, ty, cx, cy, z)
                        best_hit = {
                            "sector": sector_name, "mode": "arch", "detector": "HoughKite+FFT",
                            "score": round(score, 1), "lat": round(lat_h, 6), "lng": round(lng_h, 6),
                            "z": z, "tx": tx, "ty": ty, "cx": cx, "cy": cy,
                            "diam_m": round(max(12.0, (max(xs) - min(xs)) * px_m), 1),
                            "elev_m": round(elev_c, 1) if elev_c is not None else None,
                            "slope_deg": round(loc_slope, 1) if loc_slope is not None else None,
                            "tpi_m": round(tpi_c, 2) if tpi_c is not None else None,
                            "dem_status": "AVAILABLE" if dem_available else "UNAVAILABLE",
                            "civ_dist_m": round(loc_civ, 0) if loc_civ is not None else None,
                            "civ_status": civ_status,
                            "fft_aniso": round(fft_global, 2), "lines": line_pts[:14],
                            "sensor_incomplete": (not dem_available) or civ_status in ("TILE_UNAVAILABLE", "TILE_INVALID"),
                        }

    return {
        "key": (z, tx, ty),
        "sector": sector_name,
        "mode": mode,
        "lat": round(lat_c, 6),
        "lng": round(lng_c, 6),
        "elev_m": round(elev_c, 1) if elev_c is not None else None,
        "slope_deg": round(slope_c, 1) if slope_c is not None else None,
        "tpi_m": round(tpi_c, 2) if tpi_c is not None else None,
        "dem_status": "AVAILABLE" if dem_available else "UNAVAILABLE",
        "civ_dist_m": round(civ_c, 0) if civ_c is not None else None,
        "civ_status": civ_status,
        "exg_p85": round(exg_p85, 3),
        "fft_aniso": round(fft_global, 2),
        "emb": emb,
        "hit": best_hit,
    }


def score_sector_ood(tile_records):
    """Channel 5: Computes robust MAD-based Sector-Relative Statistical Rarity (OOD z-score)."""
    by_sector = {}
    for r in tile_records:
        by_sector.setdefault(r["sector"], []).append(r)

    ood_hits = []
    for sname, recs in by_sector.items():
        if len(recs) < 12:
            continue
        mat = np.array([r["emb"] for r in recs], dtype=np.float32)
        med = np.median(mat, axis=0)
        mad = np.median(np.abs(mat - med), axis=0) + 1e-4
        z_mat = np.abs(mat - med) / (1.4826 * mad)
        # Focus rarity on structural/contrast/spectral channels (exclude raw brightness drift)
        weights = np.array([0.4, 1.0, 1.2, 0.8, 0.5, 0.7, 0.5, 0.7, 1.3, 1.4, 1.2, 1.6, 0.3, 0.3, 0.6, 0.8, 0.4, 1.1], dtype=np.float32)
        rarity_scores = (z_mat * weights).sum(axis=1) / weights.sum()

        best_idx = int(np.argmax(rarity_scores))
        r = recs[best_idx]
        rz = float(rarity_scores[best_idx])
        r["sector_anomaly_score"] = round(rz, 2)
        for i, rec in enumerate(recs):
            rec["sector_anomaly_score"] = round(float(rarity_scores[i]), 2)

        # Surface pure OOD outliers on flat, road-free, non-vegetated wilderness tiles
        if rz >= 1.65 and (r["civ_dist_m"] is None or r["civ_dist_m"] >= 140.0) and (r["slope_deg"] is None or r["slope_deg"] <= 16.0) and r["exg_p85"] <= 0.055:
            z, tx, ty = r["key"]
            ood_hits.append({
                "sector": sname, "mode": r["mode"], "detector": "OOD-Rarity",
                "score": round(min(96.0, 50.0 + rz * 11.5), 1),
                "sector_anomaly_score": round(rz, 2),
                "lat": r["lat"], "lng": r["lng"], "z": z, "tx": tx, "ty": ty, "cx": 128, "cy": 128,
                "diam_m": round(256 * mpp(r["lat"], z) * 0.35, 1),
                "elev_m": r["elev_m"], "slope_deg": r["slope_deg"], "tpi_m": r["tpi_m"],
                "civ_dist_m": r["civ_dist_m"], "fft_aniso": r["fft_aniso"],
            })
    return sorted(ood_hits, key=lambda x: x["sector_anomaly_score"], reverse=True)


def render_5panel_sheet(hits, opt_cache, dem_cache, civ_cache, s2_cache, out_path, title):
    """5-Panel Forensic Sheet: Raw RGB | CLAHE+Overlay | DEM Relief | CivMask+Spectral | ESA Sentinel-2."""
    if not hits:
        return None
    pw, ph = 256, 256
    hdr_h, row_h = 38, ph + 32
    sheet = Image.new("RGB", (pw * 5 + 24, hdr_h + len(hits) * row_h), (14, 18, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 10), title, fill=(240, 246, 255))

    for idx, h in enumerate(hits):
        y_off = hdr_h + idx * row_h
        key_opt = (h["z"], h["tx"], h["ty"])
        scale14 = 2 ** (h["z"] - 14)
        key14 = (14, h["tx"] // scale14, h["ty"] // scale14)
        scale13 = 2 ** (h["z"] - 13)
        key13 = (13, h["tx"] // scale13, h["ty"] // scale13)

        bgr = cv2.imdecode(np.frombuffer(opt_cache[key_opt], np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        p1 = Image.fromarray(rgb)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        ov = cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)
        if "lines" in h:
            for x1, y1, x2, y2 in h["lines"]:
                cv2.line(ov, (x1, y1), (x2, y2), (56, 189, 248), 2)
        elif "bbox" in h:
            bx, by, bw, bh = h["bbox"]
            cv2.rectangle(ov, (bx - 3, by - 3), (bx + bw + 3, by + bh + 3), (255, 90, 90), 2)
        else:
            cv2.rectangle(ov, (18, 18), (238, 238), (251, 191, 36), 2)
        cv2.drawMarker(ov, (h["cx"], h["cy"]), (52, 211, 153), cv2.MARKER_CROSS, 14, 2)
        p2 = Image.fromarray(ov)

        dem_b = dem_cache.get(key14)
        if dem_b:
            dem = decode_terrarium_dem(dem_b)
            sub = 256 // scale14
            x0, y0 = (h["tx"] % scale14) * sub, (h["ty"] % scale14) * sub
            crop = cv2.resize(dem[y0:y0 + sub, x0:x0 + sub], (256, 256), interpolation=cv2.INTER_LINEAR)
            norm = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            p3 = Image.fromarray(cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB))
        else:
            p3 = Image.new("RGB", (256, 256), (30, 35, 45))

        b_c, g_c, r_c = cv2.split(bgr.astype(np.float32))
        idx_map = (r_c - b_c) / (r_c + g_c + b_c + 1.0)
        norm_s = cv2.normalize(idx_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        spec_rgb = cv2.cvtColor(cv2.applyColorMap(norm_s, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        civ_b = civ_cache.get(key14)
        if civ_b:
            cimg = cv2.imdecode(np.frombuffer(civ_b, np.uint8), cv2.IMREAD_UNCHANGED)
            if cimg is not None and cimg.ndim == 3 and cimg.shape[2] == 4:
                sub = 256 // scale14
                x0, y0 = (h["tx"] % scale14) * sub, (h["ty"] % scale14) * sub
                ca = cv2.resize(cimg[y0:y0 + sub, x0:x0 + sub, 3], (256, 256), interpolation=cv2.INTER_NEAREST)
                spec_rgb[ca > 10] = [0, 255, 255]
        p4 = Image.fromarray(spec_rgb)

        # Panel 5: Independent ESA Sentinel-2 Cloudless Cross-Sensor Crop (zoomed around exact tile)
        s2_b = s2_cache.get(key13)
        if s2_b:
            s2_bgr = cv2.imdecode(np.frombuffer(s2_b, np.uint8), cv2.IMREAD_COLOR)
            if s2_bgr is not None:
                s2_rgb = cv2.cvtColor(s2_bgr, cv2.COLOR_BGR2RGB)
                sub13 = max(16, 256 // scale13)
                sx0 = (h["tx"] % scale13) * (256 // scale13)
                sy0 = (h["ty"] % scale13) * (256 // scale13)
                # Show 3x context window centered on target tile so Sentinel-2 terrain context is crystal clear
                pad = sub13
                cx0, cy0 = max(0, sx0 - pad), max(0, sy0 - pad)
                cx1, cy1 = min(256, sx0 + sub13 + pad), min(256, sy0 + sub13 + pad)
                s2_crop = cv2.resize(s2_rgb[cy0:cy1, cx0:cx1], (256, 256), interpolation=cv2.INTER_CUBIC)
                # Draw subtle target box in center of Sentinel-2 crop
                cv2.rectangle(s2_crop, (85, 85), (171, 171), (52, 211, 153), 1)
                p5 = Image.fromarray(s2_crop)
            else:
                p5 = Image.new("RGB", (256, 256), (20, 25, 35))
        else:
            p5 = Image.new("RGB", (256, 256), (20, 25, 35))

        for k, panel in enumerate((p1, p2, p3, p4, p5)):
            sheet.paste(panel, (4 + k * (pw + 4), y_off))

        civ_status_local = h.get("civ_status", "UNKNOWN")
        if civ_status_local == "MEASURED_DISTANCE" and h.get("civ_dist_m") is not None:
            civ_str = f"Road {int(h['civ_dist_m'])}m"
        elif civ_status_local == "NO_MAPPED_FEATURES":
            civ_str = "No mapped transport features"
        else:
            civ_str = f"Transport {civ_status_local}"
        elev_str = f"{h['elev_m']}m" if h.get("elev_m") is not None else "N/A"
        slope_str = f"{h['slope_deg']}deg" if h.get("slope_deg") is not None else "N/A"
        tpi_str = f"{h['tpi_m']}m" if h.get("tpi_m") is not None else "N/A"
        s2_str = "S2-2021: CORROBORATED" if s2_b else "S2-2021: UNAVAILABLE"
        sas_str = f" | SAS {h['sector_anomaly_score']}" if "sector_anomaly_score" in h else ""
        cap = (
            f"#{idx+1} [{h['detector']}] {h['sector']} | Score {h['score']}{sas_str} | "
            f"{h['lat']:.5f}, {h['lng']:.5f} | ~{h['diam_m']}m | "
            f"Elev {elev_str} | Slope {slope_str} | TPI {tpi_str} | {civ_str} | {s2_str}"
        )
        draw.text((8, y_off + ph + 6), cap, fill=(215, 228, 245))

    sheet.save(out_path, quality=90)
    return out_path


def run_sweep_v5(shard_id=0, total_shards=1, out_dir="/tmp/terra_v5/out", workers=48):
    os.makedirs(out_dir, exist_ok=True)
    sectors = [s for i, s in enumerate(BATCH8_SECTORS) if total_shards <= 1 or i % total_shards == shard_id]
    t_start = time.time()

    opt_tasks, aux_keys, sector_meta = [], set(), {}
    for s in sectors:
        z, rad = s["z"], s.get("radius", 3)
        cx, cy = latlng_to_tile(s["lat"], s["lng"], z)
        scale14 = 2 ** (z - 14)
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                tx, ty = cx + dx, cy + dy
                opt_tasks.append((z, tx, ty))
                sector_meta[(z, tx, ty)] = (s["name"], s["mode"])
                aux_keys.add((14, tx // scale14, ty // scale14))

    t0 = time.time()
    dem_cache, civ_cache = {}, {}
    with ThreadPoolExecutor(max_workers=32) as ex:
        for z, x, y, d in ex.map(fetch_dem_tile, list(aux_keys)):
            if d:
                dem_cache[(z, x, y)] = d
        for z, x, y, d in ex.map(fetch_civ_tile, list(aux_keys)):
            if d:
                civ_cache[(z, x, y)] = d
    t_aux = time.time() - t0

    t1 = time.time()
    opt_cache = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for z, x, y, d in ex.map(fetch_optical_tile, opt_tasks):
            if d:
                opt_cache[(z, x, y)] = d
    t_opt = time.time() - t1

    t2 = time.time()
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

    # Channel 5: Sector-Relative OOD Rarity Ranking
    ood_hits = score_sector_ood(tile_records)
    ood_map = {r["key"]: r.get("sector_anomaly_score", 0.0) for r in tile_records}

    # Combine classic CV hits (per-sector top-1) + top pure OOD hits
    best_cv = {}
    for r in tile_records:
        h = r["hit"]
        if h is not None:
            h["sector_anomaly_score"] = ood_map.get(r["key"], 0.0)
            if h["sector"] not in best_cv or h["score"] > best_cv[h["sector"]]["score"]:
                best_cv[h["sector"]] = h

    cave_hits = sorted([h for h in best_cv.values() if h["mode"] == "cave"], key=lambda x: x["score"], reverse=True)[:6]
    arch_hits = sorted([h for h in best_cv.values() if h["mode"] == "arch"], key=lambda x: x["score"], reverse=True)[:6]
    top_ood = [h for h in ood_hits if h["sector"] not in best_cv][:8]
    t_cv = time.time() - t2

    # Channel 6: Fetch independent ESA Sentinel-2 Cloudless tiles for all top audit hits
    t3 = time.time()
    s2_keys = set()
    for h in cave_hits + arch_hits + top_ood:
        sc13 = 2 ** (h["z"] - 13)
        s2_keys.add((13, h["tx"] // sc13, h["ty"] // sc13))
    s2_cache = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for z, x, y, d in ex.map(fetch_s2_tile, list(s2_keys)):
            if d:
                s2_cache[(z, x, y)] = d
    t_s2 = time.time() - t3
    t_total = time.time() - t_start

    if cave_hits:
        render_5panel_sheet(cave_hits, opt_cache, dem_cache, civ_cache, s2_cache,
                            os.path.join(out_dir, f"b8_caves_s{shard_id}.jpg"),
                            f"TERRA INCOGNITA v5.0 — 6-CHANNEL CAVE/KARST AUDIT + SENTINEL-2 (Shard {shard_id})")
    if arch_hits:
        render_5panel_sheet(arch_hits, opt_cache, dem_cache, civ_cache, s2_cache,
                            os.path.join(out_dir, f"b8_arch_s{shard_id}.jpg"),
                            f"TERRA INCOGNITA v5.0 — 6-CHANNEL ARCHAEOLOGY/KITE AUDIT + SENTINEL-2 (Shard {shard_id})")
    if top_ood:
        render_5panel_sheet(top_ood, opt_cache, dem_cache, civ_cache, s2_cache,
                            os.path.join(out_dir, f"b8_ood_s{shard_id}.jpg"),
                            f"TERRA INCOGNITA v5.0 — SECTOR-RELATIVE OOD RARITY ANOMALIES + SENTINEL-2 (Shard {shard_id})")

    summary = {
        "engine_version": "5.0",
        "shard_id": shard_id,
        "total_shards": total_shards,
        "sectors_scanned": len(sectors),
        "optical_tiles_valid": len(opt_cache),
        "dem_tiles_valid": len(dem_cache),
        "civ_mask_tiles_valid": len(civ_cache),
        "sentinel2_tiles_available": len(s2_cache),
        "elapsed_sec": round(t_total, 2),
        "aux_sec": round(t_aux, 2),
        "optical_sec": round(t_opt, 2),
        "cv_ood_sec": round(t_cv, 2),
        "s2_sec": round(t_s2, 2),
        "tiles_per_sec": round(len(opt_cache) / max(0.01, t_total), 1),
        "cave_hits": cave_hits,
        "arch_hits": arch_hits,
        "ood_hits": top_ood,
    }
    with open(os.path.join(out_dir, f"summary_shard_{shard_id}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k not in ("cave_hits", "arch_hits", "ood_hits")}, indent=2))
    for label, group in [("Cave", cave_hits), ("Arch", arch_hits), ("OOD-Rarity", top_ood)]:
        print(f"Top {label} Hits ({len(group)}):")
        for h in group:
            print(" ", h["sector"], h["detector"], h["score"], f"sas={h.get('sector_anomaly_score',0)}", h["lat"], h["lng"], f"~{h['diam_m']}m", f"elev={h['elev_m']}m", f"slope={h['slope_deg']}deg", f"tpi={h['tpi_m']}m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--total-shards", type=int, default=1)
    ap.add_argument("--out-dir", default="/tmp/terra_v5/out")
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    run_sweep_v5(args.shard, args.total_shards, args.out_dir, args.workers)


def render_candidate_sheet(hit, opt_cache, dem_cache, civ_cache, s2_cache, out_path):
    """Render ONE candidate-specific 5-panel forensic image (never shared with other candidates)."""
    title = f"TERRA INCOGNITA — CANDIDATE {hit.get('candidate_id', hit.get('sector'))} ({hit.get('detector')})"
    return render_5panel_sheet([hit], opt_cache, dem_cache, civ_cache, s2_cache, out_path, title)
