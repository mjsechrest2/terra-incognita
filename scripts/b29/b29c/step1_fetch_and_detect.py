import os, math, json, time, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
from PIL import Image
import cv2

BASE_DIR = "/tmp/terra_v7/b29c"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
os.makedirs(OPT_DIR, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"}

# Load all prior finds across /tmp/terra_v7/b*/results.json to keep >= 8 km clear
EXCLUSIONS = []
for p in sorted(glob.glob("/tmp/terra_v7/b*/results.json")):
    if os.path.abspath(p).startswith(os.path.abspath(BASE_DIR)):
        continue
    try:
        with open(p) as f:
            d = json.load(f)
        for rf in d.get("retained_finds", []):
            if rf.get("lat") is not None and rf.get("lng") is not None:
                EXCLUSIONS.append((rf.get("id", "PRIOR"), float(rf["lat"]), float(rf["lng"])))
    except Exception:
        pass

# 20 distinct frontier sectors:
# 10 in Yemen (Hadhramaut / Shabwah / Mahra arid limestone plateaus, 14.5-17.5 N, 46.0-52.0 E)
# 10 in Saudi Najd / Tuwaiq Escarpment & Al-Aflaj (20.0-25.0 N, 44.5-47.5 E)
SECTORS = [
    # Yemen: Shabwah / Hadhramaut / Mahra
    {"id": "S01", "region": "Shabwah — Jol Plateau West Limestone Rim (Yemen)", "lat": 15.15, "lng": 46.55},
    {"id": "S02", "region": "Shabwah — Wadi Irma Limestone Escarpment (Yemen)", "lat": 15.45, "lng": 47.15},
    {"id": "S03", "region": "Hadhramaut — Wadi Do'an North Tableland (Yemen)", "lat": 15.05, "lng": 48.25},
    {"id": "S04", "region": "Hadhramaut — Wadi Amd Karst & Jol Margin (Yemen)", "lat": 15.25, "lng": 47.85},
    {"id": "S05", "region": "Hadhramaut — Thamud South Arid Limestone Steppe (Yemen)", "lat": 16.85, "lng": 49.65},
    {"id": "S06", "region": "Hadhramaut — Wadi Masilah North Plateau (Yemen)", "lat": 15.75, "lng": 49.45},
    {"id": "S07", "region": "Hadhramaut — Al-Qatn North Jol Escarpment (Yemen)", "lat": 16.05, "lng": 48.45},
    {"id": "S08", "region": "Mahra — Shahan South Karst Limestone Plateau (Yemen)", "lat": 17.15, "lng": 51.65},
    {"id": "S09", "region": "Mahra — Al-Ghaydah West Arid Tableland (Yemen)", "lat": 16.35, "lng": 51.25},
    {"id": "S10", "region": "Mahra — Wadi Jiz' North Limestone Spur (Yemen)", "lat": 16.65, "lng": 50.45},
    # Saudi Najd / Tuwaiq Escarpment & Al-Aflaj
    {"id": "S11", "region": "Tuwaiq Escarpment — Wadi ad-Dawasir North Rim (Saudi Arabia)", "lat": 20.85, "lng": 45.15},
    {"id": "S12", "region": "Al-Aflaj — Layla West Karst & Limestone Plain (Saudi Arabia)", "lat": 22.15, "lng": 46.35},
    {"id": "S13", "region": "Al-Aflaj — Al-Aflaj South Escarpment Margin (Saudi Arabia)", "lat": 21.55, "lng": 46.05},
    {"id": "S14", "region": "Tuwaiq Escarpment — Al-Hariq South Limestone Ridge (Saudi Arabia)", "lat": 23.25, "lng": 46.25},
    {"id": "S15", "region": "Tuwaiq Escarpment — Al-Muzahimiyah West Plateau (Saudi Arabia)", "lat": 24.35, "lng": 45.85},
    {"id": "S16", "region": "Tuwaiq Escarpment — Shaqra South Arid Limestone Steppe (Saudi Arabia)", "lat": 24.85, "lng": 45.25},
    {"id": "S17", "region": "Najd — Al-Quwayiyah South Limestone Pediment (Saudi Arabia)", "lat": 23.75, "lng": 45.15},
    {"id": "S18", "region": "Najd — Al-Rain West Arid Stone Plateau (Saudi Arabia)", "lat": 23.45, "lng": 44.85},
    {"id": "S19", "region": "Najd — Sulayyil North Tuwaiq Bench (Saudi Arabia)", "lat": 20.55, "lng": 45.45},
    {"id": "S20", "region": "Tuwaiq Escarpment — Hawtat Bani Tamim West Rim (Saudi Arabia)", "lat": 23.05, "lng": 46.65},
]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))

min_excl = 9999.0
for idx, s in enumerate(SECTORS):
    if idx < 10:
        assert 14.5 <= s["lat"] <= 17.5 and 46.0 <= s["lng"] <= 52.0, f"Yemen bounds fail: {s['id']}"
    else:
        assert 20.0 <= s["lat"] <= 25.0 and 44.5 <= s["lng"] <= 47.5, f"Saudi bounds fail: {s['id']}"
    for ename, elat, elon in EXCLUSIONS:
        d = haversine_km(s["lat"], s["lng"], elat, elon)
        min_excl = min(min_excl, d)
        assert d >= 8.0, f"Sector {s['id']} too close to {ename}: {d:.2f} km"
for i in range(len(SECTORS)):
    for j in range(i+1, len(SECTORS)):
        d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
        assert d >= 8.0, f"Sectors {SECTORS[i]['id']} and {SECTORS[j]['id']} too close: {d:.2f} km"
print(f"All 20 sectors verified ({len(EXCLUSIONS)} prior finds checked): min exclusion distance = {min_excl:.2f} km (>= 8 km), >8 km apart.")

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
    "exclusions_checked": len(EXCLUSIONS),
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
