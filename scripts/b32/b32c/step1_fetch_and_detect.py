import os, math, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
from PIL import Image
import cv2

BASE_DIR = "/tmp/terra_v7/b32c"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
os.makedirs(OPT_DIR, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"}

# Prior Saudi finds in this zone + prior batch sectors to avoid (>= 8.0 km clear)
EXCLUSIONS = [
    ("TI-B18D-001", 23.5437, 40.0650),
    ("TI-B21C-001", 23.0147, 39.5421),
    # 21C sectors
    ("21C_S01", 26.25, 38.92), ("21C_S02", 26.08, 39.08), ("21C_S03", 25.92, 38.95),
    ("21C_S04", 26.18, 39.32), ("21C_S05", 25.82, 39.42), ("21C_S06", 25.58, 39.38),
    ("21C_S07", 25.35, 39.55), ("21C_S08", 25.08, 39.68), ("21C_S09", 25.65, 40.42),
    ("21C_S10", 25.40, 40.55), ("21C_S11", 24.05, 39.42), ("21C_S12", 23.72, 39.38),
    ("21C_S13", 23.38, 39.48), ("21C_S14", 23.02, 39.55), ("21C_S15", 23.62, 40.32),
    ("21C_S16", 23.48, 41.48), ("21C_S17", 23.25, 41.58), ("21C_S18", 23.00, 41.52),
    ("21C_S19", 23.38, 40.78), ("21C_S20", 23.10, 40.82),
    # 23C sectors
    ("23C_S01", 22.72, 39.42), ("23C_S02", 22.78, 39.88), ("23C_S03", 22.85, 40.28),
    ("23C_S04", 23.18, 39.22), ("23C_S05", 23.38, 39.85), ("23C_S06", 23.82, 40.12),
    ("23C_S07", 24.15, 39.75), ("23C_S08", 24.48, 39.62), ("23C_S09", 22.75, 41.05),
    ("23C_S10", 23.08, 41.22), ("23C_S11", 23.42, 41.08), ("23C_S12", 23.58, 41.25),
    ("23C_S13", 23.22, 41.72), ("23C_S14", 22.78, 41.68), ("23C_S15", 24.78, 39.88),
    ("23C_S16", 24.95, 40.32), ("23C_S17", 25.32, 39.95), ("23C_S18", 25.52, 40.18),
    ("23C_S19", 25.95, 40.12), ("23C_S20", 26.25, 38.62),
]

for tag, rpath in [
    ("B18D", "/tmp/terra_v7/b18d/results.json"),
    ("B21C", "/tmp/terra_v7/b21c/results.json"),
    ("B23C", "/tmp/terra_v7/b23c/results.json"),
    ("B25C", "/tmp/terra_v7/b25c/results.json"),
]:
    if os.path.exists(rpath):
        with open(rpath) as f:
            rj = json.load(f)
        for item in rj.get("retained_finds", []) + rj.get("rejected_candidates", []):
            EXCLUSIONS.append((f"{tag}_{item.get('candidate_id', item.get('id', 'X'))}", item["lat"], item["lng"]))

# 20 distinct frontier sectors across Saudi Harrat Rahat South, Harrat Kishb South & Harrat Nawasif-Buqum
# Bounds: lat 20.50-24.20, lng 39.20-42.50
SECTORS = [
    # Harrat Rahat South & Central-South (6 sectors)
    {"id": "S01", "region": "Harrat Rahat South-West Margin",      "lat": 22.15, "lng": 39.72},
    {"id": "S02", "region": "Harrat Rahat South-Central Plateau",  "lat": 22.25, "lng": 40.05},
    {"id": "S03", "region": "Harrat Rahat South-East Basalt",      "lat": 22.42, "lng": 40.32},
    {"id": "S04", "region": "Harrat Rahat Far South Lava",         "lat": 21.82, "lng": 39.85},
    {"id": "S05", "region": "Harrat Rahat Far South-East",         "lat": 21.88, "lng": 40.18},
    {"id": "S06", "region": "Harrat Rahat West Escarpment",        "lat": 22.48, "lng": 39.58},
    # Harrat Kishb South & Margins (5 sectors)
    {"id": "S07", "region": "Harrat Kishb South-West Basalt",      "lat": 22.45, "lng": 40.98},
    {"id": "S08", "region": "Harrat Kishb South-Central",          "lat": 22.48, "lng": 41.32},
    {"id": "S09", "region": "Harrat Kishb South-East Margin",      "lat": 22.52, "lng": 41.62},
    {"id": "S10", "region": "Harrat Kishb Far South Lava",         "lat": 22.25, "lng": 41.18},
    {"id": "S11", "region": "Harrat Kishb Central-West Gap",       "lat": 22.92, "lng": 40.78},
    # Harrat Nawasif-Buqum Basalt Field (9 sectors)
    {"id": "S12", "region": "Harrat Nawasif-Buqum North-West",     "lat": 21.88, "lng": 41.45},
    {"id": "S13", "region": "Harrat Nawasif-Buqum North-East",     "lat": 21.92, "lng": 41.88},
    {"id": "S14", "region": "Harrat Nawasif-Buqum Central-West",   "lat": 21.55, "lng": 41.52},
    {"id": "S15", "region": "Harrat Nawasif-Buqum Central Lava",   "lat": 21.58, "lng": 41.92},
    {"id": "S16", "region": "Harrat Nawasif-Buqum East Margin",    "lat": 21.62, "lng": 42.28},
    {"id": "S17", "region": "Harrat Nawasif-Buqum South-West",     "lat": 21.18, "lng": 41.48},
    {"id": "S18", "region": "Harrat Nawasif-Buqum South-Central",  "lat": 21.22, "lng": 41.88},
    {"id": "S19", "region": "Harrat Nawasif-Buqum South-East",     "lat": 21.15, "lng": 42.25},
    {"id": "S20", "region": "Harrat Nawasif-Buqum Far South",      "lat": 20.82, "lng": 41.78},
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
    assert 20.50 <= s["lat"] <= 24.20 and 39.20 <= s["lng"] <= 42.50, f"Out of bounds: {s}"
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
