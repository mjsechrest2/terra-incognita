"""
Terra Incognita v9.4 — Upstream Multi-Sensor Fusion & Exotic-Class Detectors
"""
import math
import numpy as np
import cv2

USER_AGENT = 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'

def hsv_cloud_gate(img_bgr, white_frac_thresh=0.35):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # High V, low S => bright white cloud/glare
    mask = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)
    frac = float(np.mean(mask))
    return frac < white_frac_thresh, frac

def canopy_exg_annulus(img_bgr, cx, cy, r_inner=6, r_outer=22):
    """
    Returns (exg_mean, sunward_crown_score) around (cx, cy).
    Tree-canopy shadows have high Excess Green (2G - R - B) or a bright green crown
    immediately adjacent to the dark shadow blob.
    """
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
    """
    Suppresses long straight modern tracks/roads/pipelines via Hough line density
    and dominant gradient orientation coherence. Returns penalty in [0.0, 1.0] (1.0 = clean).
    """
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
    """
    Detects concentric rings, spoked wheels, geoglyphs, and keyhole monuments
    by measuring radial-ring coherence and azimuthal spoke periodicity around center.
    """
    h, w = gray_patch.shape
    cx, cy = w // 2, h // 2
    max_r = min(cx, cy) - 2
    if max_r < 12:
        return 0.0
    polar = cv2.warpPolar(gray_patch.astype(np.float32), (36, max_r), (cx, cy), max_r, cv2.WARP_POLAR_LINEAR)
    # Concentric ring signal: variance across radii of azimuthal mean
    ring_profile = np.mean(polar, axis=0)
    ring_var = float(np.std(ring_profile))
    # Spoke signal: FFT power at k=4..16 along azimuth
    az_profile = np.mean(polar[4:max_r, :], axis=0)
    az_fft = np.abs(np.fft.rfft(az_profile - np.mean(az_profile)))
    spoke_power = float(np.max(az_fft[3:12])) / (float(np.sum(az_fft) + 1e-5))
    return ring_var * (1.0 + 3.0 * spoke_power)

def converging_wall_score(gray_patch):
    """
    Detects V-shaped converging walls (desert kites) and parallel rectilinear walls (mustatils).
    """
    edges = cv2.Canny(gray_patch, 35, 110)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=22, minLineLength=20, maxLineGap=5)
    if lines is None or len(lines) < 2:
        return 0.0
    angles = []
    for ln in lines[:24, 0]:
        x1, y1, x2, y2 = ln
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        angles.append(ang)
    # Look for pairs with 15-65 deg convergence (kite funnel) or 80-100 deg (mustatil corners)
    best = 0.0
    for i in range(len(angles)):
        for j in range(i + 1, len(angles)):
            diff = abs(angles[i] - angles[j])
            diff = min(diff, 180.0 - diff)
            if 15.0 <= diff <= 65.0 or 80.0 <= diff <= 100.0:
                best += 1.0
    return min(best, 12.0) * 4.0

def raised_rim_crater_score(dem_tpi, gray_patch):
    """
    Scores circular raised-rim + depressed-bowl craters (independent of dark interior).
    """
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
