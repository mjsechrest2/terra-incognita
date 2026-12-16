"""
Terra Incognita v9.5 — Precision Targeter & False-Positive Suppression
Extends v9.4 with canyon/gully suppression, playa/salar glare & shoreline gating,
dune-field periodicity penalty, closed-wall & skylight boosts, and z=18 coverage probe.
"""
import math
import numpy as np
import cv2
import requests

USER_AGENT = 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'

# =============================================================================
# v9.4 Core Gates & Exotic Detectors (preserved for backward compatibility)
# =============================================================================

def hsv_cloud_gate(img_bgr, white_frac_thresh=0.35):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)
    frac = float(np.mean(mask))
    return frac < white_frac_thresh, frac

def canopy_exg_annulus(img_bgr, cx, cy, r_inner=6, r_outer=22):
    h, w = img_bgr.shape[:2]
    x0, x1 = max(0, cx - r_outer), min(w, cx + r_outer + 1)
    y0, y1 = max(0, cy - r_outer), min(h, cy + r_outer + 1)
    patch = img_bgr[y0:y1, x0:x1].astype(np.float32)
    if patch.size == 0:
        return 0.0, 0.0
    b, g, r = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    exg = (2.0 * g - r - b) / (r + g + b + 1e-5)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ann = (dist2 >= r_inner ** 2) & (dist2 <= r_outer ** 2)
    if not np.any(ann):
        return 0.0, 0.0
    exg_vals = exg[ann]
    return float(np.mean(exg_vals)), float(np.percentile(exg_vals, 90))

def track_anisotropy_penalty(gray_patch):
    edges = cv2.Canny(gray_patch, 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=32, minLineLength=38, maxLineGap=6)
    if lines is None:
        return 1.0
    long_lines = 0
    for ln in lines[:, 0]:
        x1, y1, x2, y2 = ln
        if math.hypot(x2 - x1, y2 - y1) >= 48:
            long_lines += 1
    if long_lines >= 4:
        return 0.25
    if long_lines >= 2:
        return 0.55
    return 1.0

def polar_radial_symmetry_score(gray_patch):
    h, w = gray_patch.shape
    cx, cy = w // 2, h // 2
    max_r = min(cx, cy) - 2
    if max_r < 12:
        return 0.0
    polar = cv2.warpPolar(gray_patch.astype(np.float32), (36, max_r), (cx, cy), max_r, cv2.WARP_POLAR_LINEAR)
    ring_profile = np.mean(polar, axis=0)
    ring_var = float(np.std(ring_profile))
    az_profile = np.mean(polar[4:max_r, :], axis=0)
    az_fft = np.abs(np.fft.rfft(az_profile - np.mean(az_profile)))
    spoke_power = float(np.max(az_fft[3:12])) / (float(np.sum(az_fft) + 1e-5))
    return ring_var * (1.0 + 3.0 * spoke_power)

def converging_wall_score(gray_patch):
    edges = cv2.Canny(gray_patch, 35, 110)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=22, minLineLength=20, maxLineGap=5)
    if lines is None or len(lines) < 2:
        return 0.0
    angles = []
    for ln in lines[:24, 0]:
        x1, y1, x2, y2 = ln
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        angles.append(ang)
    best = 0.0
    for i in range(len(angles)):
        for j in range(i + 1, len(angles)):
            diff = abs(angles[i] - angles[j])
            diff = min(diff, 180.0 - diff)
            if 15.0 <= diff <= 65.0 or 80.0 <= diff <= 100.0:
                best += 1.0
    return min(best, 12.0) * 4.0

def raised_rim_crater_score(dem_tpi, gray_patch):
    h, w = gray_patch.shape
    cx, cy = w // 2, h // 2
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    bowl = gray_patch[r <= 10]
    rim = gray_patch[(r > 10) & (r <= 22)]
    outer = gray_patch[(r > 24) & (r <= 36)]
    if bowl.size == 0 or rim.size == 0 or outer.size == 0:
        return 0.0
    rim_contrast = abs(float(np.mean(rim)) - float(np.mean(outer))) + abs(float(np.mean(rim)) - float(np.mean(bowl)))
    tpi_boost = 1.0 + min(abs(dem_tpi) / 3.0, 2.5)
    return rim_contrast * tpi_boost

# =============================================================================
# v9.5 Precision Targeter Upgrades
# =============================================================================

def canyon_gully_penalty(slope_deg, dem_tpi, is_compact_skylight=False):
    """
    Strongly downweights eroded badlands, steep canyon walls, and incised quebradas
    (slope > 11 deg or |TPI| > 15 m), unless the candidate is a compact volcanic/karst skylight.
    """
    if is_compact_skylight:
        return 0.90 if slope_deg > 18.0 else 1.0
    abs_tpi = abs(float(dem_tpi))
    if slope_deg > 18.0 or abs_tpi > 25.0:
        return 0.15
    if slope_deg > 11.0 or abs_tpi > 15.0:
        return 0.30
    return 1.0

def playa_shoreline_gate(gray_patch, mean_thresh=205.0):
    """
    Suppresses ultra-high-albedo evaporite/claypan margins (mean_L > 205) and
    bright salt-pan shoreline transitions (Uyuni, Kyzylkum, Black Rock).
    Returns (passed: bool, penalty: float, info: dict).
    """
    mean_l = float(np.mean(gray_patch))
    bright_frac = float(np.mean(gray_patch > 205))
    p10, p90 = np.percentile(gray_patch, [10, 90])
    spread = float(p90 - p10)

    is_bright_playa = mean_l > mean_thresh
    is_shoreline_transition = (bright_frac >= 0.25) and (spread > 85.0) and (mean_l > 145.0)

    if is_bright_playa:
        return False, 0.18, {"mean_L": mean_l, "bright_frac": bright_frac, "reason": "high_albedo_playa"}
    if is_shoreline_transition:
        return False, 0.25, {"mean_L": mean_l, "bright_frac": bright_frac, "reason": "playa_shoreline_transition"}
    return True, 1.0, {"mean_L": mean_l, "bright_frac": bright_frac, "reason": "clean"}

def _has_orthogonal_corners(gray_patch):
    edges = cv2.Canny(gray_patch, 35, 110)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=20, minLineLength=16, maxLineGap=5)
    if lines is None or len(lines) < 2:
        return False
    angles = [math.degrees(math.atan2(ln[0][3] - ln[0][1], ln[0][2] - ln[0][0])) % 180.0 for ln in lines[:24]]
    for i in range(len(angles)):
        for j in range(i + 1, len(angles)):
            diff = abs(angles[i] - angles[j])
            diff = min(diff, 180.0 - diff)
            if 80.0 <= diff <= 100.0:
                return True
    return False

def dune_periodicity_penalty(gray_patch):
    """
    Suppresses repetitive parallel sand-dune slipfaces that exhibit strong unidirectional
    gradient coherence and periodic 2D FFT banding while lacking orthogonal 90-deg corners.
    Returns penalty in [0.20, 1.0].
    """
    if _has_orthogonal_corners(gray_patch):
        return 1.0

    f = gray_patch.astype(np.float32) - float(np.mean(gray_patch))
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    # Structure tensor coherence
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    denom = jxx + jyy + 1e-6
    coherence = math.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / denom

    # 2D FFT spectral peakiness (excluding DC)
    fft = np.abs(np.fft.fftshift(np.fft.fft2(f)))
    h, w = fft.shape
    cy, cx = h // 2, w // 2
    fft[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] = 0.0
    peak_ratio = float(np.max(fft)) / (float(np.mean(fft)) + 1e-6)

    if coherence > 0.58 and peak_ratio > 14.0:
        return 0.22
    if coherence > 0.45 and peak_ratio > 10.0:
        return 0.45
    return 1.0

def closed_wall_and_skylight_boost(gray_patch, slope_deg, px_scale_m=1.19):
    """
    Rewards:
      1. Compact (15-120 m) closed-loop stone perimeters on flat-to-gentle terrain (0.5-8 deg)
         with relatively uniform interiors.
      2. Compact ultra-dark (L < 38) circular collapse pits / skylights on volcanic flows.
    Returns (boost_score: float, info: dict).
    """
    h, w = gray_patch.shape
    cx, cy = w // 2, h // 2
    boost = 0.0
    is_skylight = False
    is_closed_wall = False

    # 1. Compact ultra-dark circular skylight check (L < 38)
    dark_mask = (gray_patch < 38).astype(np.uint8) * 255
    contours_d, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours_d:
        area_px = cv2.contourArea(cnt)
        if area_px < 24:
            continue
        diam_m = 2.0 * math.sqrt(area_px / math.pi) * px_scale_m
        if not (12.0 <= diam_m <= 95.0):
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        circ = 4.0 * math.pi * area_px / (perim * perim)
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        mx, my = M["m10"] / M["m00"], M["m01"] / M["m00"]
        if math.hypot(mx - cx, my - cy) <= min(h, w) * 0.30 and circ >= 0.55:
            # Check sharp contrast against surrounding flow
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
            r_px = math.sqrt(area_px / math.pi)
            ring = gray_patch[(dist >= r_px + 2) & (dist <= r_px + 10)]
            if ring.size > 0 and float(np.mean(ring)) - float(np.mean(gray_patch[dist <= r_px * 0.8])) >= 28.0:
                is_skylight = True
                boost = max(boost, 55.0 * min(1.0, circ / 0.75))

    # 2. Closed-loop stone perimeter on flat-to-gentle terrain (0.5 <= slope_deg <= 8.0)
    if 0.5 <= slope_deg <= 8.0:
        blur = cv2.GaussianBlur(gray_patch, (3, 3), 0)
        edges = cv2.Canny(blur, 30, 95)
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours_w, _ = cv2.findContours(closed_edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours_w:
            area_px = cv2.contourArea(cnt)
            if area_px < 120 or area_px > (h * w * 0.65):
                continue
            diam_m = 2.0 * math.sqrt(area_px / math.pi) * px_scale_m
            if not (15.0 <= diam_m <= 120.0):
                continue
            perim = cv2.arcLength(cnt, True)
            if perim <= 0:
                continue
            circ = 4.0 * math.pi * area_px / (perim * perim)
            if circ >= 0.42:
                mask = np.zeros_like(gray_patch, dtype=np.uint8)
                cv2.drawContours(mask, [cnt], -1, 255, -1)
                eroded = cv2.erode(mask, np.ones((5, 5), np.uint8))
                interior = gray_patch[eroded > 0]
                if interior.size >= 25 and float(np.std(interior)) < 26.0:
                    is_closed_wall = True
                    boost = max(boost, 45.0 * min(1.0, circ / 0.65))

    return boost, {"is_compact_skylight": is_skylight, "is_closed_wall": is_closed_wall}

def score_candidate_v95(img_bgr, gray_patch, slope_deg, dem_tpi, px_scale_m=1.19):
    """
    Unified v9.5 Precision Targeter scoring pipeline.
    Returns (final_score: float, details: dict).
    """
    polar_s = polar_radial_symmetry_score(gray_patch)
    conv_s = converging_wall_score(gray_patch)
    rim_s = raised_rim_crater_score(dem_tpi, gray_patch)
    boost_s, boost_info = closed_wall_and_skylight_boost(gray_patch, slope_deg, px_scale_m)

    base_score = polar_s + conv_s + rim_s + boost_s

    track_pen = track_anisotropy_penalty(gray_patch)
    canyon_pen = canyon_gully_penalty(slope_deg, dem_tpi, is_compact_skylight=boost_info["is_compact_skylight"])
    playa_ok, playa_pen, playa_info = playa_shoreline_gate(gray_patch)
    dune_pen = dune_periodicity_penalty(gray_patch)

    final_score = base_score * track_pen * canyon_pen * playa_pen * dune_pen
    return float(final_score), {
        "base_score": round(base_score, 2),
        "polar_radial": round(polar_s, 2),
        "converging_wall": round(conv_s, 2),
        "raised_rim": round(rim_s, 2),
        "v95_boost": round(boost_s, 2),
        "track_pen": track_pen,
        "canyon_pen": canyon_pen,
        "playa_pen": playa_pen,
        "dune_pen": round(dune_pen, 2),
        **boost_info,
        "playa_reason": playa_info["reason"],
    }

def has_z18_coverage(lat, lng, timeout=8):
    """
    Probes ArcGIS World_Imagery z=18 once per sector to verify crisp 0.6 m/px coverage.
    """
    n = 2 ** 18
    tx = int((lng + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    ty = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/{ty}/{tx}"
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if r.status_code != 200:
            return False
        ctype = r.headers.get("Content-Type", "").lower()
        # ArcGIS returns small (~2.5KB) placeholder PNG/JPEG when z=18 imagery is absent
        return ("image" in ctype) and (len(r.content) > 4500)
    except Exception:
        return False
