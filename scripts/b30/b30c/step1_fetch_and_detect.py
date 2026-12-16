import os, math, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
from PIL import Image
import cv2

BASE_DIR = "/tmp/terra_v7/b30c"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
os.makedirs(OPT_DIR, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"}

# Exclusions: 18D, 21C target, all 19D, 21C, 22C, 23C, and 25C sectors + dynamic check of b23c & b25c results.json
EXCLUSIONS = [
    ("18D_FIND", 23.544, 40.065),
    ("21C_FIND", 23.015, 39.542),
    # 19D sectors
    ("19D_01", 26.38, 39.85),  ("19D_02", 26.52, 40.15),  ("19D_03", 26.78, 40.38),
    ("19D_04", 26.85, 39.92),  ("19D_05", 26.42, 40.40),  ("19D_06", 26.34, 40.02),
    ("19D_07", 26.55, 37.55),  ("19D_08", 26.82, 37.25),  ("19D_09", 27.05, 37.58),
    ("19D_10", 26.92, 37.88),  ("19D_11", 27.32, 37.45),  ("19D_12", 27.48, 37.82),
    ("19D_13", 27.18, 38.12),  ("19D_14", 27.68, 37.22),  ("19D_15", 28.05, 37.35),
    ("19D_16", 28.58, 37.65),  ("19D_17", 28.12, 38.45),  ("19D_18", 28.35, 39.15),
    ("19D_19", 28.48, 39.85),  ("19D_20", 27.45, 39.65),
    # 21C sectors
    ("21C_S01", 26.25, 38.92), ("21C_S02", 26.08, 39.08), ("21C_S03", 25.92, 38.95),
    ("21C_S04", 26.18, 39.32), ("21C_S05", 25.82, 39.42), ("21C_S06", 25.58, 39.38),
    ("21C_S07", 25.35, 39.55), ("21C_S08", 25.08, 39.68), ("21C_S09", 25.65, 40.42),
    ("21C_S10", 25.40, 40.55), ("21C_S11", 24.05, 39.42), ("21C_S12", 23.72, 39.38),
    ("21C_S13", 23.38, 39.48), ("21C_S14", 23.02, 39.55), ("21C_S15", 23.62, 40.32),
    ("21C_S16", 23.48, 41.48), ("21C_S17", 23.25, 41.58), ("21C_S18", 23.00, 41.52),
    ("21C_S19", 23.38, 40.78), ("21C_S20", 23.10, 40.82),
    # 22C sectors
    ("22C_S01", 26.35, 36.95), ("22C_S02", 26.55, 36.90), ("22C_S03", 26.75, 36.92),
    ("22C_S04", 27.05, 36.98), ("22C_S05", 27.35, 36.95), ("22C_S06", 27.60, 36.88),
    ("22C_S07", 26.32, 37.78), ("22C_S08", 26.55, 37.98), ("22C_S09", 26.72, 38.22),
    ("22C_S10", 26.95, 38.45), ("22C_S11", 27.25, 38.48), ("22C_S12", 27.52, 38.25),
    ("22C_S13", 27.72, 38.58), ("22C_S14", 26.52, 38.95), ("22C_S15", 26.68, 39.28),
    ("22C_S16", 26.55, 39.62), ("22C_S17", 26.95, 39.15), ("22C_S18", 27.15, 39.48),
    ("22C_S19", 27.45, 39.05), ("22C_S20", 27.72, 39.42),
    # 23C sectors
    ("23C_S01", 22.72, 39.42), ("23C_S02", 22.78, 39.88), ("23C_S03", 22.85, 40.28),
    ("23C_S04", 23.18, 39.22), ("23C_S05", 23.38, 39.85), ("23C_S06", 23.82, 40.12),
    ("23C_S07", 24.15, 39.75), ("23C_S08", 24.48, 39.62), ("23C_S09", 22.75, 41.05),
    ("23C_S10", 23.08, 41.22), ("23C_S11", 23.42, 41.08), ("23C_S12", 23.58, 41.25),
    ("23C_S13", 23.22, 41.72), ("23C_S14", 22.78, 41.68), ("23C_S15", 24.78, 39.88),
    ("23C_S16", 24.95, 40.32), ("23C_S17", 25.32, 39.95), ("23C_S18", 25.52, 40.18),
    ("23C_S19", 25.95, 40.12), ("23C_S20", 26.25, 38.62),
    # 25C sectors
    ("25C_S01", 25.12, 37.62), ("25C_S02", 25.25, 37.82), ("25C_S03", 25.48, 37.75),
    ("25C_S04", 25.20, 38.10), ("25C_S05", 25.02, 37.98), ("25C_S06", 26.68, 37.68),
    ("25C_S07", 26.95, 37.55), ("25C_S08", 27.22, 37.68), ("25C_S09", 27.42, 38.05),
    ("25C_S10", 26.88, 38.18), ("25C_S11", 25.45, 39.65), ("25C_S12", 25.02, 39.55),
    ("25C_S13", 25.82, 39.68), ("25C_S14", 25.68, 40.55), ("25C_S15", 25.95, 40.68),
    ("25C_S16", 22.90, 39.32), ("25C_S17", 23.48, 40.48), ("25C_S18", 23.75, 40.52),
    ("25C_S19", 24.18, 40.38), ("25C_S20", 24.38, 39.42),
]

for tag, rpath in [("B23C", "/tmp/terra_v7/b23c/results.json"), ("B25C", "/tmp/terra_v7/b25c/results.json")]:
    if os.path.exists(rpath):
        with open(rpath) as f:
            rj = json.load(f)
        for item in rj.get("retained_finds", []) + rj.get("rejected_candidates", []):
            EXCLUSIONS.append((f"{tag}_{item.get('candidate_id', item.get('id', 'X'))}", item["lat"], item["lng"]))

# 20 distinct frontier sectors across Harrat Ithnayn, Harrat Khaybar North & Harrat Uwayrid Basalt Fields
# Bounds: lat 25.00-28.00, lng 37.20-41.80
SECTORS = [
    {"id": "S01", "region": "Harrat Ithnayn South Basalt",        "lat": 26.22, "lng": 40.28},
    {"id": "S02", "region": "Harrat Ithnayn East Margin",         "lat": 26.38, "lng": 40.65},
    {"id": "S03", "region": "Harrat Ithnayn Central-East",        "lat": 26.62, "lng": 40.48},
    {"id": "S04", "region": "Harrat Ithnayn West Margin",         "lat": 26.65, "lng": 39.88},
    {"id": "S05", "region": "Harrat Ithnayn North-Central",       "lat": 26.92, "lng": 40.18},
    {"id": "S06", "region": "Harrat Ithnayn NE Basalt-Wadi",      "lat": 26.88, "lng": 40.62},
    {"id": "S07", "region": "Harrat Khaybar North-Central",       "lat": 25.92, "lng": 39.88},
    {"id": "S08", "region": "Harrat Khaybar NW Basalt-Wadi",      "lat": 26.10, "lng": 39.72},
    {"id": "S09", "region": "Harrat Khaybar North Plateau",       "lat": 26.12, "lng": 40.02},
    {"id": "S10", "region": "Harrat Khaybar North-East Margin",   "lat": 26.05, "lng": 40.32},
    {"id": "S11", "region": "Harrat Khaybar Central Lava Field",  "lat": 25.75, "lng": 39.95},
    {"id": "S12", "region": "Harrat Khaybar East-Central Basalt", "lat": 25.78, "lng": 40.35},
    {"id": "S13", "region": "Harrat Khaybar Far NW Margin",       "lat": 26.25, "lng": 39.55},
    {"id": "S14", "region": "Harrat Uwayrid NW Plateau",          "lat": 27.58, "lng": 37.55},
    {"id": "S15", "region": "Harrat Uwayrid North Basalt-Sand",   "lat": 27.72, "lng": 37.85},
    {"id": "S16", "region": "Harrat Uwayrid NE Margin",           "lat": 27.62, "lng": 38.08},
    {"id": "S17", "region": "Harrat Uwayrid Far NE Basalt",       "lat": 27.85, "lng": 38.22},
    {"id": "S18", "region": "Harrat Uwayrid West Rim",            "lat": 27.15, "lng": 37.28},
    {"id": "S19", "region": "Harrat Uwayrid SW Escarpment",       "lat": 26.78, "lng": 37.42},
    {"id": "S20", "region": "Harrat Uwayrid East Basalt-Wadi",    "lat": 27.08, "lng": 38.32},
]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))

min_excl = 9999.0
for s in SECTORS:
    assert 25.00 <= s["lat"] <= 28.00 and 37.20 <= s["lng"] <= 41.80, f"Out of bounds: {s}"
    for ename, elat, elon in EXCLUSIONS:
        d = haversine_km(s["lat"], s["lng"], elat, elon)
        min_excl = min(min_excl, d)
        assert d >= 8.0, f"Sector {s['id']} too close to {ename}: {d:.2f} km"
for i in range(len(SECTORS)):
    for j in range(i+1, len(SECTORS)):
        d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
        assert d >= 8.0, f"Sectors {SECTORS[i]['id']} and {SECTORS[j]['id']} too close: {d:.2f} km"
print(f"All 20 sectors verified: in-bounds, min exclusion distance = {min_excl:.2f} km (>= 8 km), >8 km apart.")

def deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return (xtile, ytile)

def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return (lat_deg, lon_deg)

def hsv_white_cloud_gate(img_arr):
    hsv = cv2.cvtColor(img_arr, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    white_cloud_mask = (v_ch > 228) & (s_ch < 42)
    cloud_frac = float(np.mean(white_cloud_mask))
    std_v = float(np.std(v_ch))
    if cloud_frac > 0.42 and std_v < 30.0:
        return True
    if float(np.mean(v_ch)) > 235.0 and std_v < 18.0:
        return True
    if std_v < 2.0:
        return True
    return False

def download_tile(task):
    sid, dx, dy, x, y, z = task
    out_path = os.path.join(OPT_DIR, f"{sid}_{z}_{x}_{y}.jpg")
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=15)
            if r.status_code == 200 and len(r.content) > 500:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                img = np.array(Image.open(out_path).convert("RGB"))
                cloud = hsv_white_cloud_gate(img)
                if cloud:
                    os.remove(out_path)
                return (sid, dx, dy, x, y, True, cloud)
        except Exception:
            time.sleep(0.5)
    return (sid, dx, dy, x, y, False, False)

tasks = []
sector_meta = {}
for s in SECTORS:
    cx, cy = deg2num(s["lat"], s["lng"], 17)
    sector_meta[s["id"]] = {**s, "cx": cx, "cy": cy, "tiles": {}}
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            tasks.append((s["id"], dx, dy, cx + dx, cy + dy, 17))

print(f"Downloading {len(tasks)} optical z=17 tiles across {len(SECTORS)} sectors...")
ok_count = 0
cloud_count = 0
fail_count = 0

with ThreadPoolExecutor(max_workers=16) as ex:
    futs = [ex.submit(download_tile, t) for t in tasks]
    for fut in as_completed(futs):
        sid, dx, dy, x, y, ok, cloud = fut.result()
        if not ok:
            fail_count += 1
        elif cloud:
            cloud_count += 1
        else:
            ok_count += 1
            sector_meta[sid]["tiles"][f"{dx},{dy}"] = (x, y)

print(f"Optical done: {ok_count} clean, {cloud_count} clouds filtered, {fail_count} failed.")

top_per_sector = []
sector_scores = []

for s in SECTORS:
    sid = s["id"]
    cx, cy = sector_meta[sid]["cx"], sector_meta[sid]["cy"]
    mosaic = np.zeros((7 * 256, 7 * 256, 3), dtype=np.uint8)
    clean_n = 0
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            key = f"{dx},{dy}"
            if key in sector_meta[sid]["tiles"]:
                x, y = sector_meta[sid]["tiles"][key]
                p = os.path.join(OPT_DIR, f"{sid}_17_{x}_{y}.jpg")
                img = np.array(Image.open(p).convert("RGB"))
                ry, rx = (dy + 3) * 256, (dx + 3) * 256
                mosaic[ry:ry+256, rx:rx+256] = img
                clean_n += 1

    gray = cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(mosaic, cv2.COLOR_RGB2HSV)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16)).apply(blur)
    edges = cv2.Canny(clahe, 45, 135)
    tophat = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    _, wall_mask = cv2.threshold(tophat, 22, 255, cv2.THRESH_BINARY)

    wins = []
    H, W = gray.shape
    for wy in range(64, H - 384 - 64, 192):
        for wx in range(64, W - 384 - 64, 192):
            sub_e = edges[wy:wy+384, wx:wx+384]
            sub_w = wall_mask[wy:wy+384, wx:wx+384]
            sub_g = gray[wy:wy+384, wx:wx+384]
            sub_s = hsv[wy:wy+384, wx:wx+384, 1]

            std_g = float(np.std(sub_g))
            if std_g < 6.0:
                continue

            contours, _ = cv2.findContours(
                cv2.dilate(sub_e, np.ones((3,3), np.uint8), iterations=1),
                cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            ring_score = 0.0
            n_rings = 0
            n_cells = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 180 <= area <= 25000:
                    perim = cv2.arcLength(cnt, True)
                    if perim > 0:
                        circ = 4 * math.pi * area / (perim * perim)
                        if circ > 0.35:
                            n_rings += 1
                            ring_score += circ * math.sqrt(area)
                        if 220 <= area <= 4500 and circ > 0.25:
                            n_cells += 1

            lines = cv2.HoughLinesP(sub_e, 1, np.pi/180, threshold=45, minLineLength=35, maxLineGap=10)
            n_lines = len(lines) if lines is not None else 0
            long_straight = 0
            if lines is not None:
                for l in lines:
                    x1, y1, x2, y2 = l[0]
                    if math.hypot(x2-x1, y2-y1) > 220:
                        long_straight += 1

            wall_density = float(np.mean(sub_w > 0))
            edge_density = float(np.mean(sub_e > 0))
            veg_frac = float(np.mean((sub_s > 65) & (hsv[wy:wy+384, wx:wx+384, 0] > 25) & (hsv[wy:wy+384, wx:wx+384, 0] < 85)))

            cv_score = (ring_score * 0.45) + (n_cells * 12.0) + min(n_lines, 30) * 1.5 - (long_straight * 25.0) - (veg_frac * 80.0)
            feat = [ring_score, float(n_cells), float(n_lines), wall_density * 100.0, edge_density * 100.0]
            wins.append({
                "wy": wy, "wx": wx, "cv_score": cv_score,
                "ring_score": ring_score, "n_rings": n_rings, "n_cells": n_cells,
                "n_lines": n_lines, "long_straight": long_straight,
                "std_g": std_g, "feat": feat
            })

    if not wins:
        sector_scores.append({"sector_id": sid, "region": s["region"], "lat": s["lat"], "lng": s["lng"], "clean_tiles": clean_n, "top_score": 0.0})
        continue

    feats = np.array([w["feat"] for w in wins], dtype=np.float32)
    med = np.median(feats, axis=0)
    mad = np.median(np.abs(feats - med), axis=0) + 1e-3
    ood_z = np.sqrt(np.sum(np.maximum(0.0, (feats - med) / (1.4826 * mad)) ** 2, axis=1))

    scored_wins = []
    for idx_w, w in enumerate(wins):
        ood = float(ood_z[idx_w])
        total_score = w["cv_score"] + min(ood, 12.0) * 8.0
        px_x = w["wx"] + 192
        px_y = w["wy"] + 192
        tile_x = (cx - 3) + px_x / 256.0
        tile_y = (cy - 3) + px_y / 256.0
        lat, lng = num2deg(tile_x, tile_y, 17)
        scored_wins.append({
            "sector_id": sid,
            "region": s["region"],
            "lat": round(lat, 6),
            "lng": round(lng, 6),
            "px_x": int(px_x),
            "px_y": int(px_y),
            "score": round(total_score, 2),
            "cv_score": round(w["cv_score"], 2),
            "ood_rarity": round(ood, 2),
            "n_rings": w["n_rings"],
            "n_cells": w["n_cells"],
            "n_lines": w["n_lines"],
            "long_straight": w["long_straight"],
            "std_g": round(w["std_g"], 2)
        })

    scored_wins.sort(key=lambda x: x["score"], reverse=True)
    best = scored_wins[0]
    top_per_sector.append(best)
    sector_scores.append({
        "sector_id": sid, "region": s["region"], "lat": s["lat"], "lng": s["lng"],
        "clean_tiles": clean_n, "top_score": best["score"], "ood_rarity": best["ood_rarity"]
    })

top_per_sector.sort(key=lambda x: x["score"], reverse=True)
top12 = top_per_sector[:12]

summary = {
    "sectors": len(SECTORS),
    "min_exclusion_km": round(min_excl, 2),
    "optical_clean": ok_count,
    "optical_clouds": cloud_count,
    "optical_failed": fail_count,
    "sector_scores": sorted(sector_scores, key=lambda x: x["top_score"], reverse=True),
    "top12": top12
}
with open(os.path.join(BASE_DIR, "step1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nTop 12 Distinct-Sector Candidates:")
for i, c in enumerate(top12, 1):
    print(f"  {i:2d}. {c['sector_id']} ({c['region']}) {c['lat']}, {c['lng']} | score={c['score']} (cv={c['cv_score']}, ood={c['ood_rarity']}) rings={c['n_rings']} cells={c['n_cells']} lines={c['n_lines']}")
