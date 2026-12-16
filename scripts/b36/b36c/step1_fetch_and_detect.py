import os
import sys
import math
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, "/tmp/terra_v7")
import lib_v94

BASE_DIR = "/tmp/terra_v7/b36c"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
DEM_DIR = os.path.join(BASE_DIR, "tiles_dem")
CIV_DIR = os.path.join(BASE_DIR, "tiles_civmask")
for d in [OPT_DIR, DEM_DIR, CIV_DIR]:
    os.makedirs(d, exist_ok=True)

UA = {"User-Agent": lib_v94.USER_AGENT}

PRIOR_FINDS = [
    ("TI-B1-002", -20.2773, -69.5047),
    ("TI-B3-002", -19.6228, -69.9185),
    ("TI-B14C-001", -19.8658, -69.8439),
    ("TI-B15C-001", -18.7774, -67.5449),
    ("TI-B18C-005", -19.7454, -67.6566),
    ("TI-B18C-007", -17.0515, -68.9220),
]

SECTORS = [
    # Peruvian Coastal Pampas (Geoglyphs, Desert Kites/Traps, Coastal Terraces)
    {"id": "S01", "region": "Pampa de Majes / Sihuas Terrace",       "lat": -16.48, "lng": -72.18},
    {"id": "S02", "region": "Pampa de La Joya / Vitor Plateau",       "lat": -16.65, "lng": -71.88},
    {"id": "S03", "region": "Pampa Clemesi / Moquegua Escarpment",    "lat": -17.18, "lng": -71.15},
    {"id": "S04", "region": "Pampa Sitana / Locumba Desert Ridge",    "lat": -17.62, "lng": -70.72},
    {"id": "S05", "region": "Pampa de Nazca / Ingenio Spur",          "lat": -14.68, "lng": -75.25},
    {"id": "S06", "region": "Palpa-Lomas Coastal Pampa",              "lat": -15.12, "lng": -74.85},
    {"id": "S07", "region": "Acari-Yauca Desert Pampa",               "lat": -15.62, "lng": -74.38},
    {"id": "S08", "region": "Ocona-Camana Coastal Terrace",           "lat": -16.32, "lng": -73.05},
    # Altiplano Paleoshorelines, Waru-Waru & Chullpa Clusters
    {"id": "S09", "region": "Desaguadero-Titicaca SW Ridge",          "lat": -16.82, "lng": -69.35},
    {"id": "S10", "region": "Rio Mauri / Charana High Altiplano",     "lat": -17.58, "lng": -69.25},
    {"id": "S11", "region": "Sajama-Curahuara de Carangas Spur",      "lat": -18.08, "lng": -68.62},
    {"id": "S12", "region": "Lauca-Sabaya Volcanic Margin",           "lat": -18.92, "lng": -68.42},
    {"id": "S13", "region": "Lake Poopo West Paleoshoreline",         "lat": -18.65, "lng": -67.85},
    {"id": "S14", "region": "Salar de Coipasa North Rim",             "lat": -19.15, "lng": -68.12},
    {"id": "S15", "region": "Salar de Uyuni NW Paleoshoreline",       "lat": -19.88, "lng": -67.95},
    # High-Altitude Pucara Forts, Volcanic Collapse Craters & Tarapaca/Lipez
    {"id": "S16", "region": "Pampa del Tamarugal NE Rim",             "lat": -19.35, "lng": -69.62},
    {"id": "S17", "region": "Quebrada de Tarapaca-Mamina Ridge",      "lat": -20.08, "lng": -69.22},
    {"id": "S18", "region": "Salar de Huasco / Collacagua Basin",     "lat": -20.28, "lng": -68.82},
    {"id": "S19", "region": "Ollague-Lipez Volcanic Plateau",         "lat": -21.25, "lng": -68.18},
    {"id": "S20", "region": "Sur Lipez / Laguna Colorada Rim",        "lat": -21.78, "lng": -67.65},
]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

for s in SECTORS:
    assert -22.00 <= s["lat"] <= -14.00 and -76.00 <= s["lng"] <= -67.00, f"Out of bounds: {s}"
    for fid, flat, flng in PRIOR_FINDS:
        d = haversine_km(s["lat"], s["lng"], flat, flng)
        assert d >= 8.0, f"Sector {s['id']} too close to {fid}: {d:.2f} km"

min_sep = 9999.0
for i in range(len(SECTORS)):
    for j in range(i + 1, len(SECTORS)):
        d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
        min_sep = min(min_sep, d)
        assert d >= 8.0, f"Sectors {SECTORS[i]['id']} and {SECTORS[j]['id']} too close: {d:.2f} km"

print(f"All 20 sectors verified: in-bounds, >=8 km clear of 6 prior finds, min inter-sector sep = {min_sep:.2f} km.")

def deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return (xtile, ytile)

def deg2num_float(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = (lon_deg + 180.0) / 360.0 * n
    ytile = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return (xtile, ytile)

def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return (lat_deg, lon_deg)

def download_opt_tile(task):
    sid, dx, dy, x, y, z = task
    out_path = os.path.join(OPT_DIR, f"{sid}_{z}_{x}_{y}.jpg")
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    for _ in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=15)
            if r.status_code == 200 and len(r.content) > 500:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                img_bgr = cv2.imread(out_path)
                if img_bgr is None:
                    os.remove(out_path)
                    continue
                is_clean, frac = lib_v94.hsv_cloud_gate(img_bgr, white_frac_thresh=0.35)
                if not is_clean:
                    os.remove(out_path)
                    return (sid, dx, dy, x, y, True, True)
                return (sid, dx, dy, x, y, True, False)
        except Exception:
            time.sleep(0.4)
    return (sid, dx, dy, x, y, False, False)

def fetch_file(url, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
        return True
    for _ in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=15)
            if r.status_code == 200 and len(r.content) > 100:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return True
        except Exception:
            time.sleep(0.4)
    return False

# 1. Fetch optical z=17 tiles (20 x 49 = 980)
opt_tasks = []
sector_meta = {}
for s in SECTORS:
    cx, cy = deg2num(s["lat"], s["lng"], 17)
    sector_meta[s["id"]] = {**s, "cx": cx, "cy": cy, "tiles": {}}
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            opt_tasks.append((s["id"], dx, dy, cx + dx, cy + dy, 17))

print(f"Downloading {len(opt_tasks)} optical z=17 tiles across {len(SECTORS)} sectors...")
opt_ok, opt_cloud, opt_fail = 0, 0, 0
with ThreadPoolExecutor(max_workers=20) as ex:
    for res in ex.map(download_opt_tile, opt_tasks):
        sid, dx, dy, x, y, ok, cloud = res
        if not ok:
            opt_fail += 1
        elif cloud:
            opt_cloud += 1
        else:
            opt_ok += 1
            sector_meta[sid]["tiles"][f"{dx},{dy}"] = (x, y)

print(f"Optical z=17: {opt_ok} clean, {opt_cloud} cloud-gated, {opt_fail} failed.")

# 2. Fetch upstream AWS Terrarium DEM (z=14) + CivMask (z=14) for ALL 20 sectors
dem_tasks, civ_tasks = {}, {}
for s in SECTORS:
    cx14, cy14 = deg2num(s["lat"], s["lng"], 14)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = cx14 + dx, cy14 + dy
            if abs(dx) <= 1 and abs(dy) <= 1:
                dem_tasks[(x, y)] = (
                    f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/14/{x}/{y}.png",
                    os.path.join(DEM_DIR, f"dem_14_{x}_{y}.png")
                )
            civ_tasks[(x, y)] = (
                f"https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/14/{y}/{x}",
                os.path.join(CIV_DIR, f"civ_14_{x}_{y}.png")
            )

print(f"Downloading {len(dem_tasks)} DEM (z=14) and {len(civ_tasks)} CivMask (z=14) tiles for all 20 sectors...")
with ThreadPoolExecutor(max_workers=20) as ex:
    dem_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), dem_tasks.items()) if ok)
    civ_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), civ_tasks.items()) if ok)
print(f"Upstream DEM={dem_ok}, CivMask={civ_ok}.")

def get_dem_metrics(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    fx, fy = deg2num_float(lat, lng, 14)
    arr = np.zeros((3 * 256, 3 * 256), dtype=np.float32)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            p = os.path.join(DEM_DIR, f"dem_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
                elev = (im[:, :, 0] * 256.0 + im[:, :, 1] + im[:, :, 2] / 256.0) - 32768.0
                arr[(dy+1)*256:(dy+2)*256, (dx+1)*256:(dx+2)*256] = elev
    px = int(np.clip((fx - (cx14 - 1)) * 256, 0, 767))
    py = int(np.clip((fy - (cy14 - 1)) * 256, 0, 767))
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    elev_c = float(arr[py, px])
    gy, gx = np.gradient(arr, mpp, mpp)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_c = float(np.mean(slope_deg[max(0, py-1):py+2, max(0, px-1):px+2]))
    r_px = max(5, int(300.0 / mpp))
    y0, y1 = max(0, py - r_px), min(arr.shape[0], py + r_px + 1)
    x0, x1 = max(0, px - r_px), min(arr.shape[1], px + r_px + 1)
    tpi_c = elev_c - float(np.mean(arr[y0:y1, x0:x1]))
    return elev_c, slope_c, tpi_c

def get_civ_wild_km(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    fx, fy = deg2num_float(lat, lng, 14)
    arr = np.zeros((5 * 256, 5 * 256, 4), dtype=np.uint8)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            p = os.path.join(CIV_DIR, f"civ_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGBA"))
                arr[(dy+2)*256:(dy+3)*256, (dx+2)*256:(dx+3)*256] = im
    px = int(np.clip((fx - (cx14 - 2)) * 256, 0, 5 * 256 - 1))
    py = int(np.clip((fy - (cy14 - 2)) * 256, 0, 5 * 256 - 1))
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    alpha = arr[:, :, 3] > 20
    ys, xs = np.where(alpha)
    if len(ys) == 0:
        return 5.5
    dists = np.hypot(xs - px, ys - py) * mpp / 1000.0
    return float(np.min(dists))

# 3. Score using lib_v94.py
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

    if clean_n < 10:
        sector_scores.append({"sector_id": sid, "region": s["region"], "lat": s["lat"], "lng": s["lng"], "clean_tiles": clean_n, "top_score": 0.0})
        continue

    gray = cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY)
    mosaic_bgr = cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)
    H, W = gray.shape

    wins = []
    # 192x192 or 256x256 patch for exotic detectors; use 256x256 with stride 128
    win_sz = 256
    for wy in range(128, H - win_sz - 128, 128):
        for wx in range(128, W - win_sz - 128, 128):
            sub_g = gray[wy:wy+win_sz, wx:wx+win_sz]
            sub_bgr = mosaic_bgr[wy:wy+win_sz, wx:wx+win_sz]
            if float(np.std(sub_g)) < 6.0:
                continue

            # Ensure center pixel isn't blank/cloud-gated
            if float(np.mean(sub_g)) < 5.0:
                continue

            px_x = wx + win_sz // 2
            px_y = wy + win_sz // 2
            tile_x = (cx - 3) + px_x / 256.0
            tile_y = (cy - 3) + px_y / 256.0
            lat, lng = num2deg(tile_x, tile_y, 17)

            # Check >= 8 km from prior finds
            if any(haversine_km(lat, lng, flat, flng) < 8.0 for _, flat, flng in PRIOR_FINDS):
                continue

            elev_c, slope_c, tpi_c = get_dem_metrics(lat, lng)
            wild_km = get_civ_wild_km(lat, lng)

            # lib_v94 detectors
            polar_s = lib_v94.polar_radial_symmetry_score(sub_g)
            conv_s = lib_v94.converging_wall_score(sub_g)
            crater_s = lib_v94.raised_rim_crater_score(tpi_c, sub_g)
            track_pen = lib_v94.track_anisotropy_penalty(sub_g)
            exg_mean, exg_p90 = lib_v94.canopy_exg_annulus(sub_bgr, win_sz // 2, win_sz // 2)

            # Suppress dense green agricultural fields / canopy
            veg_pen = 0.35 if exg_p90 > 0.15 else 1.0
            wild_weight = min(1.5, 0.5 + wild_km / 4.0)

            feat = [polar_s, conv_s, crater_s]
            wins.append({
                "wy": wy, "wx": wx, "px_x": px_x, "px_y": px_y,
                "lat": lat, "lng": lng,
                "elev_m": elev_c, "slope_deg": slope_c, "tpi_m": tpi_c, "wild_km": wild_km,
                "polar_s": polar_s, "conv_s": conv_s, "crater_s": crater_s,
                "track_pen": track_pen, "veg_pen": veg_pen, "wild_weight": wild_weight,
                "feat": feat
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
        base = w["polar_s"] + w["conv_s"] + w["crater_s"] + min(ood, 10.0) * 6.0
        total_score = base * w["track_pen"] * w["veg_pen"] * w["wild_weight"]
        scored_wins.append({
            "sector_id": sid,
            "region": s["region"],
            "lat": round(w["lat"], 6),
            "lng": round(w["lng"], 6),
            "px_x": int(w["px_x"]),
            "px_y": int(w["px_y"]),
            "score": round(total_score, 2),
            "polar_score": round(w["polar_s"], 2),
            "converging_score": round(w["conv_s"], 2),
            "crater_score": round(w["crater_s"], 2),
            "ood_rarity": round(ood, 2),
            "track_penalty": round(w["track_pen"], 2),
            "wild_km": round(w["wild_km"], 2),
            "elev_m": round(w["elev_m"], 1),
            "slope_deg": round(w["slope_deg"], 1),
            "tpi_m": round(w["tpi_m"], 2),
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
    "min_inter_sector_km": round(min_sep, 2),
    "optical_clean": opt_ok,
    "optical_clouds": opt_cloud,
    "optical_failed": opt_fail,
    "dem_tiles": dem_ok,
    "civmask_tiles": civ_ok,
    "sector_scores": sorted(sector_scores, key=lambda x: x["top_score"], reverse=True),
    "top12": top12
}
with open(os.path.join(BASE_DIR, "step1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nTop 12 Distinct-Sector Candidates:")
for i, c in enumerate(top12, 1):
    print(f"  {i:2d}. {c['sector_id']} ({c['region']}) {c['lat']}, {c['lng']} | score={c['score']} (polar={c['polar_score']}, conv={c['converging_score']}, crater={c['crater_score']}, ood={c['ood_rarity']}, trk={c['track_penalty']}, wild={c['wild_km']}km) elev={c['elev_m']}m")
