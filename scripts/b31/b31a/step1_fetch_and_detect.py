import os, math, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
from PIL import Image
import cv2

BASE_DIR = "/tmp/terra_v7/b31a"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
os.makedirs(OPT_DIR, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"}

PRIOR_FINDS = [
    ("TI-B2-001",   31.9496, 37.4523),
    ("TI-B3-001",   31.9281, 37.5110),
    ("TI-B4-001",   32.6178, 37.9448),
    ("TI-B8-001",   32.4275, 37.2313),
    ("TI-B9-001",   31.9487, 37.3439),
    ("TI-B13A-001", 32.4914, 37.9402),
    ("TI-B14A-001", 32.6852, 37.8539),
    ("TI-B14A-002", 32.1489, 37.9189),
    ("TI-B14A-003", 32.5821, 37.8603),
    ("TI-B15A-001", 32.3458, 37.7746),
    ("TI-B15A-002", 32.1323, 37.3211),
    ("TI-B15A-003", 32.7807, 37.6823),
    ("TI-B17D-001", 32.9578, 37.1637),
    ("TI-B18A-001", 31.9452, 37.8864),
    ("TI-B18A-002", 31.9277, 37.6481),
    ("TI-B19A-001", 32.2432, 38.0156),
    ("TI-B19A-002", 32.2327, 38.0252),
    ("TI-B23A-001", 32.1058, 37.6543),
    ("TI-B24A-001", 32.0180, 37.7641),
    ("TI-B25A-001", 33.1987, 37.4818),
    ("TI-B26A-001", 32.9639, 37.5187),
]

EXCL_SECTORS = []
for b in ["b23a", "b24a", "b25a", "b26a", "b27a", "b28a", "b29a", "b30a"]:
    with open(f"/tmp/terra_v7/{b}/results.json") as f:
        d = json.load(f)
        EXCL_SECTORS.extend([(f"{b}_{s['sector_id']}", s["lat"], s["lng"]) for s in d["sectors"]])

SECTORS = [
    # Southern Harrat al-Sham / Wadi Sirhan & Al-Isawiyah Basalt-Wadi Margin (lat 31.42-31.76, lng 37.05-38.30)
    {"id": "S01", "region": "S Harrat al-Sham (Wadi Sirhan N-1)",     "lat": 31.520, "lng": 37.120},
    {"id": "S02", "region": "S Harrat al-Sham (Al-Isawiyah E)",       "lat": 31.680, "lng": 37.240},
    {"id": "S03", "region": "S Harrat al-Sham (Qurayyat-Haditha E)",  "lat": 31.500, "lng": 37.480},
    {"id": "S04", "region": "S Harrat al-Sham (Jabal Tubayq-S Basalt)", "lat": 31.680, "lng": 37.580},
    {"id": "S05", "region": "S Harrat al-Sham (S Basalt Escarpment)", "lat": 31.540, "lng": 37.820},
    {"id": "S06", "region": "S Harrat al-Sham (SE Basalt-Chert)",     "lat": 31.700, "lng": 37.900},
    {"id": "S07", "region": "S Harrat al-Sham (Wadi al-Hasa-SE)",     "lat": 31.580, "lng": 38.180},

    # Eastern Harrat al-Sham / Ruwayshid-Turaif Basalt-Limestone Transition (lat 31.70-32.82, lng 38.45-38.80)
    {"id": "S08", "region": "E Harrat al-Sham (Turaif-N Basalt)",     "lat": 31.820, "lng": 38.520},
    {"id": "S09", "region": "E Harrat al-Sham (Wadi al-Mirah)",       "lat": 32.040, "lng": 38.540},
    {"id": "S10", "region": "E Harrat al-Sham (Ruwayshid-SE)",        "lat": 32.260, "lng": 38.520},
    {"id": "S11", "region": "E Harrat al-Sham (Ruwayshid-E Margin)",  "lat": 32.480, "lng": 38.560},
    {"id": "S12", "region": "E Harrat al-Sham (Al-Ghusayn-E)",        "lat": 32.720, "lng": 38.540},
    {"id": "S13", "region": "E Harrat al-Sham (Wadi al-Walaj)",       "lat": 32.800, "lng": 38.760},

    # Jordan-Iraq-Saudi Tri-Border Limestone-Wadi & Hamad Frontier (lat 31.55-32.80, lng 38.80-39.18)
    {"id": "S14", "region": "Tri-Border Hamad (Wadi al-Arar-NW)",     "lat": 31.640, "lng": 38.780},
    {"id": "S15", "region": "Tri-Border Hamad (Turaif-NE Steppe)",    "lat": 31.920, "lng": 38.840},
    {"id": "S16", "region": "Tri-Border Hamad (Wadi al-Ubayyid-W)",   "lat": 32.160, "lng": 38.860},
    {"id": "S17", "region": "Tri-Border Hamad (Trebil-S Frontier)",   "lat": 32.400, "lng": 38.880},
    {"id": "S18", "region": "Tri-Border Hamad (Trebil-SW Wadi)",      "lat": 32.620, "lng": 38.920},
    {"id": "S19", "region": "Tri-Border Hamad (Iraq-Jordan Wadi-E)",  "lat": 32.300, "lng": 39.120},
    {"id": "S20", "region": "Tri-Border Hamad (Saudi-Iraq Wadi-E)",   "lat": 31.860, "lng": 39.140},
]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))

for s in SECTORS:
    assert 31.40 <= s["lat"] <= 32.85 and 37.00 <= s["lng"] <= 39.20, f"Out of box: {s}"
    for fname, flat, flon in PRIOR_FINDS:
        d = haversine_km(s["lat"], s["lng"], flat, flon)
        assert d >= 5.0, f"Sector {s['id']} too close to {fname}: {d:.2f} km"
    for bname, blat, blon in EXCL_SECTORS:
        d = haversine_km(s["lat"], s["lng"], blat, blon)
        assert d >= 5.0, f"Sector {s['id']} too close to {bname}: {d:.2f} km"
for i in range(len(SECTORS)):
    for j in range(i+1, len(SECTORS)):
        d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
        assert d >= 9.0, f"Sectors {SECTORS[i]['id']} and {SECTORS[j]['id']} too close: {d:.2f} km"

print("All 20 sectors passed strict spatial exclusion (>=5.0 km from all 21 prior finds & 160 b23a-b30a sectors).")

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

def is_cloud_tile_hsv(img_arr):
    hsv = cv2.cvtColor(img_arr, cv2.COLOR_RGB2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    white_cloud_mask = (v_ch > 230) & (s_ch < 35)
    white_frac = float(np.mean(white_cloud_mask))
    std_v = float(np.std(v_ch))
    mean_v = float(np.mean(v_ch))
    if white_frac > 0.40 and std_v < 32.0:
        return True
    if mean_v > 235.0 and std_v < 20.0:
        return True
    if std_v < 2.0:
        return True
    return False

def download_tile(task):
    sid, dx, dy, x, y, z = task
    out_path = os.path.join(OPT_DIR, f"{sid}_{z}_{x}_{y}.jpg")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
        img = np.array(Image.open(out_path).convert("RGB"))
        cloud = is_cloud_tile_hsv(img)
        if cloud:
            os.remove(out_path)
        return (sid, dx, dy, x, y, True, cloud)
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=15)
            if r.status_code == 200 and len(r.content) > 500:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                img = np.array(Image.open(out_path).convert("RGB"))
                cloud = is_cloud_tile_hsv(img)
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

all_sector_best = []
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

    lab = cv2.cvtColor(mosaic, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1].astype(np.float32)
    b_ch = lab[:, :, 2].astype(np.float32)

    blur = cv2.GaussianBlur(l_ch, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16)).apply(blur)
    edges = cv2.Canny(clahe, 45, 135)
    blackhat = cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    tophat = cv2.morphologyEx(clahe, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    wall_ridge = cv2.addWeighted(blackhat, 0.5, tophat, 0.5, 0)

    H, W = l_ch.shape
    raw_windows = []
    for wy in range(64, H - 384 - 64, 192):
        for wx in range(64, W - 384 - 64, 192):
            sub_e = edges[wy:wy+384, wx:wx+384]
            sub_w = wall_ridge[wy:wy+384, wx:wx+384]
            sub_l = l_ch[wy:wy+384, wx:wx+384]
            sub_a = a_ch[wy:wy+384, wx:wx+384]
            sub_b = b_ch[wy:wy+384, wx:wx+384]

            std_l = float(np.std(sub_l))
            if std_l < 6.0:
                continue

            contours, _ = cv2.findContours(
                cv2.dilate(sub_e, np.ones((3, 3), np.uint8), iterations=1),
                cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            ring_score = 0.0
            n_rings = 0
            n_cells = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 200 <= area <= 25000:
                    perim = cv2.arcLength(cnt, True)
                    if perim > 0:
                        circ = 4 * math.pi * area / (perim * perim)
                        if circ > 0.35:
                            n_rings += 1
                            ring_score += circ * math.sqrt(area)
                        if 250 <= area <= 4500 and circ > 0.25:
                            n_cells += 1

            lines = cv2.HoughLinesP(sub_e, 1, np.pi/180, threshold=45, minLineLength=35, maxLineGap=10)
            n_lines = len(lines) if lines is not None else 0
            long_straight = 0
            if lines is not None:
                for l in lines:
                    x1, y1, x2, y2 = l[0]
                    if math.hypot(x2 - x1, y2 - y1) > 220:
                        long_straight += 1

            wall_energy = float(np.mean(sub_w > 18))
            chroma_std = float(np.std(sub_a) + np.std(sub_b))
            base_cv = (ring_score * 0.45) + (n_cells * 12.0) + min(n_lines, 30) * 1.5 + (wall_energy * 250.0) - (long_straight * 28.0)

            raw_windows.append({
                "wy": wy, "wx": wx,
                "base_cv": base_cv,
                "ring_score": ring_score,
                "n_rings": n_rings,
                "n_cells": n_cells,
                "n_lines": n_lines,
                "long_straight": long_straight,
                "wall_energy": wall_energy,
                "chroma_std": chroma_std,
                "std_l": std_l,
            })

    if not raw_windows:
        sector_scores.append({"sector_id": sid, "region": s["region"], "lat": s["lat"], "lng": s["lng"], "clean_tiles": clean_n, "top_score": 0.0, "hits": 0})
        continue

    feats = np.array([[w["ring_score"], w["n_cells"], w["wall_energy"], w["chroma_std"]] for w in raw_windows], dtype=np.float32)
    mu = np.mean(feats, axis=0)
    sd = np.std(feats, axis=0) + 1e-5

    best_win = []
    for w, fvec in zip(raw_windows, feats):
        z = np.maximum(0.0, (fvec - mu) / sd)
        ood_rarity = float(np.linalg.norm(z))
        composite = w["base_cv"] + ood_rarity * 22.0
        if composite > 70.0:
            px_x = w["wx"] + 192
            px_y = w["wy"] + 192
            tile_x = (cx - 3) + px_x / 256.0
            tile_y = (cy - 3) + px_y / 256.0
            lat, lng = num2deg(tile_x, tile_y, 17)
            min_prior = min(haversine_km(lat, lng, flat, flon) for _, flat, flon in PRIOR_FINDS)
            if min_prior < 5.0:
                continue
            best_win.append({
                "sector_id": sid,
                "region": s["region"],
                "lat": round(lat, 6),
                "lng": round(lng, 6),
                "px_x": int(px_x),
                "px_y": int(px_y),
                "score": round(composite, 2),
                "base_cv": round(w["base_cv"], 2),
                "ood_rarity": round(ood_rarity, 2),
                "n_rings": w["n_rings"],
                "n_cells": w["n_cells"],
                "n_lines": w["n_lines"],
                "long_straight": w["long_straight"],
                "std_l": round(w["std_l"], 2),
            })

    best_win.sort(key=lambda x: x["score"], reverse=True)
    top_cand = best_win[0] if best_win else None
    top_s = top_cand["score"] if top_cand else 0.0
    sector_scores.append({
        "sector_id": sid,
        "region": s["region"],
        "lat": s["lat"],
        "lng": s["lng"],
        "clean_tiles": clean_n,
        "top_score": top_s,
        "hits": len(best_win),
    })
    if top_cand is not None:
        all_sector_best.append(top_cand)

all_sector_best.sort(key=lambda x: x["score"], reverse=True)
top12 = all_sector_best[:12]

summary = {
    "sectors": len(SECTORS),
    "optical_clean": ok_count,
    "optical_clouds": cloud_count,
    "optical_failed": fail_count,
    "sector_scores": sorted(sector_scores, key=lambda x: x["top_score"], reverse=True),
    "top12": top12,
}
with open(os.path.join(BASE_DIR, "step1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nTop 12 Distinct-Sector Candidates:")
for i, c in enumerate(top12, 1):
    print(f"  {i:2d}. {c['sector_id']} ({c['region']}) {c['lat']}, {c['lng']} | score={c['score']} (cv={c['base_cv']}, ood={c['ood_rarity']}) rings={c['n_rings']} cells={c['n_cells']} lines={c['n_lines']}")
