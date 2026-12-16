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

BASE_DIR = "/tmp/terra_v7/b37a"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
DEM_DIR = os.path.join(BASE_DIR, "tiles_dem")
CIV_DIR = os.path.join(BASE_DIR, "tiles_civmask")
for d in [OPT_DIR, DEM_DIR, CIV_DIR]:
    os.makedirs(d, exist_ok=True)

UA = {"User-Agent": lib_v94.USER_AGENT}

# Prior Arabian Harraat records to stay >= 10 km clear of
PRIOR_ARABIA = [
    ("TI-B1-001", 26.823171, 37.642658),
    ("TI-B1-CTRL", 25.662881, 39.933929),
]

# 20 distinct frontier sectors across Arabian Harraat & Harrat Khaybar-Uwayrid (lat 25.50-28.50, lng 37.50-41.00)
SECTORS = [
    # Harrat Uwayrid (West / Northwest Basaltic Plateau)
    {"id": "SA-UWY-01", "region": "Harrat Uwayrid", "name": "Uwayrid North-West Basalt Rim", "lat": 27.680, "lng": 37.680},
    {"id": "SA-UWY-02", "region": "Harrat Uwayrid", "name": "Uwayrid Central Lava Plateau", "lat": 27.280, "lng": 37.820},
    {"id": "SA-UWY-03", "region": "Harrat Uwayrid", "name": "Uwayrid North-Central Caldera Margin", "lat": 27.520, "lng": 38.050},
    {"id": "SA-UWY-04", "region": "Harrat Uwayrid", "name": "Uwayrid South-East Basalt Bench", "lat": 26.950, "lng": 38.120},
    {"id": "SA-UWY-05", "region": "Harrat Uwayrid", "name": "Uwayrid Far-North Tabuk Escarpment", "lat": 28.120, "lng": 37.750},
    {"id": "SA-UWY-06", "region": "Harrat Uwayrid", "name": "Uwayrid East Al-Ula Lava Margin", "lat": 26.620, "lng": 38.350},

    # Harrat Khaybar (South-Central Volcanic Field)
    {"id": "SA-KHY-01", "region": "Harrat Khaybar", "name": "Khaybar North-West Basalt Flow", "lat": 26.180, "lng": 39.320},
    {"id": "SA-KHY-02", "region": "Harrat Khaybar", "name": "Khaybar North-Central Lava Plain", "lat": 26.080, "lng": 39.780},
    {"id": "SA-KHY-03", "region": "Harrat Khaybar", "name": "Khaybar North-East Ash-Shield", "lat": 26.150, "lng": 40.220},
    {"id": "SA-KHY-04", "region": "Harrat Khaybar", "name": "Khaybar West-Central Basalt Terrace", "lat": 25.820, "lng": 39.480},
    {"id": "SA-KHY-05", "region": "Harrat Khaybar", "name": "Khaybar East Volcanic Margin", "lat": 25.780, "lng": 40.350},
    {"id": "SA-KHY-06", "region": "Harrat Khaybar", "name": "Khaybar South-West Harrat Edge", "lat": 25.580, "lng": 39.250},
    {"id": "SA-KHY-07", "region": "Harrat Khaybar", "name": "Khaybar South-East Basalt Steppe", "lat": 25.560, "lng": 40.580},

    # Harrat Ithnayn, Harrat Hutaymah & Northern Harraat Corridor
    {"id": "SA-ITH-01", "region": "Harrat Ithnayn", "name": "Ithnayn West Basalt Plateau", "lat": 26.480, "lng": 39.550},
    {"id": "SA-ITH-02", "region": "Harrat Ithnayn", "name": "Ithnayn Central Lava Field", "lat": 26.550, "lng": 40.050},
    {"id": "SA-ITH-03", "region": "Harrat Ithnayn", "name": "Ithnayn North-East Cinder Margin", "lat": 26.850, "lng": 40.420},
    {"id": "SA-HAR-01", "region": "Arabian Harraat", "name": "Al-Harrah South-West Basalt Sheet", "lat": 28.250, "lng": 38.450},
    {"id": "SA-HAR-02", "region": "Arabian Harraat", "name": "Nafud-Harraat Transition Bench", "lat": 27.850, "lng": 39.150},
    {"id": "SA-HAR-03", "region": "Arabian Harraat", "name": "Harrat Hutaymah West Margin", "lat": 27.150, "lng": 40.780},
    {"id": "SA-HAR-04", "region": "Arabian Harraat", "name": "Hail-Khaybar Basalt Corridor", "lat": 26.420, "lng": 40.820},
]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


for s in SECTORS:
    assert 25.50 <= s["lat"] <= 28.50 and 37.50 <= s["lng"] <= 41.00, f"Out of box: {s}"
    for pid, plat, plng in PRIOR_ARABIA:
        d = haversine_km(s["lat"], s["lng"], plat, plng)
        assert d >= 10.0, f"{s['id']} too close to {pid}: {d:.2f} km"
for i in range(len(SECTORS)):
    for j in range(i + 1, len(SECTORS)):
        d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
        assert d >= 20.0, f"Sectors {SECTORS[i]['id']} and {SECTORS[j]['id']} too close: {d:.2f} km"

print(f"Verified {len(SECTORS)} sectors inside Arabian Harraat bounds (all >=20 km apart and >=10 km clear of prior finds).")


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


def num2deg_float(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return (lat_deg, lon_deg)


def download_optical_tile(task):
    sid, dx, dy, x, y, z = task
    out_path = os.path.join(OPT_DIR, f"{sid}_{z}_{x}_{y}.jpg")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
        img_bgr = cv2.imread(out_path)
        if img_bgr is not None:
            clean, frac = lib_v94.hsv_cloud_gate(img_bgr)
            if not clean:
                os.remove(out_path)
            return (sid, dx, dy, x, y, True, not clean)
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
                clean, frac = lib_v94.hsv_cloud_gate(img_bgr)
                if not clean:
                    os.remove(out_path)
                return (sid, dx, dy, x, y, True, not clean)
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


# 1. Fetch Optical z=17 (49 tiles per sector = 980 tiles)
opt_tasks = []
sector_meta = {}
for s in SECTORS:
    cx, cy = deg2num(s["lat"], s["lng"], 17)
    sector_meta[s["id"]] = {**s, "cx": cx, "cy": cy, "tiles": {}}
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            opt_tasks.append((s["id"], dx, dy, cx + dx, cy + dy, 17))

print(f"Downloading {len(opt_tasks)} optical z=17 tiles across {len(SECTORS)} sectors...")
opt_clean = 0
opt_clouds = 0
opt_fail = 0
with ThreadPoolExecutor(max_workers=20) as ex:
    futs = [ex.submit(download_optical_tile, t) for t in opt_tasks]
    for fut in as_completed(futs):
        sid, dx, dy, x, y, ok, cloud = fut.result()
        if not ok:
            opt_fail += 1
        elif cloud:
            opt_clouds += 1
        else:
            opt_clean += 1
            sector_meta[sid]["tiles"][f"{dx},{dy}"] = (x, y)

print(f"Optical done: {opt_clean} clean, {opt_clouds} clouds filtered, {opt_fail} failed.")

# 2. Fetch upstream AWS Terrarium DEM (z=14) + CivMask (z=14) for ALL 20 sectors BEFORE ranking
dem_tasks = {}
civ_tasks = {}
for s in SECTORS:
    cx14, cy14 = deg2num(s["lat"], s["lng"], 14)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            x, y = cx14 + dx, cy14 + dy
            dem_tasks[(x, y)] = (
                f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/14/{x}/{y}.png",
                os.path.join(DEM_DIR, f"dem_14_{x}_{y}.png")
            )
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = cx14 + dx, cy14 + dy
            civ_tasks[(x, y)] = (
                f"https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/14/{y}/{x}",
                os.path.join(CIV_DIR, f"civ_14_{x}_{y}.png")
            )

print(f"Downloading {len(dem_tasks)} DEM z=14 and {len(civ_tasks)} CivMask z=14 tiles for all 20 sectors...")
with ThreadPoolExecutor(max_workers=20) as ex:
    dem_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), dem_tasks.items()) if ok)
    civ_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), civ_tasks.items()) if ok)
print(f"Upstream DEM={dem_ok}/{len(dem_tasks)}, CivMask={civ_ok}/{len(civ_tasks)}")


def build_dem_grid(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    arr = np.zeros((3 * 256, 3 * 256), dtype=np.float32)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            p = os.path.join(DEM_DIR, f"dem_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
                elev = (im[:, :, 0] * 256.0 + im[:, :, 1] + im[:, :, 2] / 256.0) - 32768.0
                arr[(dy+1)*256:(dy+2)*256, (dx+1)*256:(dx+2)*256] = elev
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    return arr, cx14, cy14, mpp


def query_dem_tpi(dem_arr, cx14, cy14, mpp, lat, lng):
    fx, fy = deg2num_float(lat, lng, 14)
    px = int(np.clip((fx - (cx14 - 1)) * 256, 0, dem_arr.shape[1] - 1))
    py = int(np.clip((fy - (cy14 - 1)) * 256, 0, dem_arr.shape[0] - 1))
    elev_c = float(dem_arr[py, px])
    r_px = max(5, int(300.0 / mpp))
    y0, y1 = max(0, py - r_px), min(dem_arr.shape[0], py + r_px + 1)
    x0, x1 = max(0, px - r_px), min(dem_arr.shape[1], px + r_px + 1)
    tpi_c = elev_c - float(np.mean(dem_arr[y0:y1, x0:x1]))
    return elev_c, tpi_c


def build_civ_grid(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    arr = np.zeros((5 * 256, 5 * 256, 4), dtype=np.uint8)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            p = os.path.join(CIV_DIR, f"civ_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGBA"))
                arr[(dy+2)*256:(dy+3)*256, (dx+2)*256:(dx+3)*256] = im
    alpha = arr[:, :, 3] > 20
    ys, xs = np.where(alpha)
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    return ys, xs, cx14, cy14, mpp


def query_wild_km(ys, xs, cx14, cy14, mpp, lat, lng):
    if len(ys) == 0:
        return 5.5
    fx, fy = deg2num_float(lat, lng, 14)
    px = (fx - (cx14 - 2)) * 256
    py = (fy - (cy14 - 2)) * 256
    dists = np.hypot(xs - px, ys - py) * mpp / 1000.0
    return float(np.min(dists))


# 3. Score all 20 sectors using lib_v94.py
sector_scores = []
top_candidates_per_sector = []
canopy_rejected = 0
track_suppressed = 0

for s in SECTORS:
    sid = s["id"]
    meta = sector_meta[sid]
    cx, cy = meta["cx"], meta["cy"]
    mosaic = np.zeros((7 * 256, 7 * 256, 3), dtype=np.uint8)
    valid_mask = np.zeros((7 * 256, 7 * 256), dtype=bool)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            key = f"{dx},{dy}"
            if key in meta["tiles"]:
                tx, ty = meta["tiles"][key]
                p = os.path.join(OPT_DIR, f"{sid}_17_{tx}_{ty}.jpg")
                im = cv2.imread(p)
                if im is not None:
                    mosaic[(dy+3)*256:(dy+4)*256, (dx+3)*256:(dx+4)*256] = im
                    valid_mask[(dy+3)*256:(dy+4)*256, (dx+3)*256:(dx+4)*256] = True

    gray_full = cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY)
    dem_arr, dcx, dcy, dmpp = build_dem_grid(s["lat"], s["lng"])
    cys, cxs, ccx, ccy, cmpp = build_civ_grid(s["lat"], s["lng"])
    mpp_opt = 156543.03 * math.cos(math.radians(s["lat"])) / (2 ** 17)

    # Scan 96x96 patches with stride 64 across the 7x7 mosaic
    patch_records = []
    feats = []
    H, W = gray_full.shape
    for py in range(48, H - 48, 64):
        for px in range(48, W - 48, 64):
            if not np.all(valid_mask[py-48:py+48, px-48:px+48]):
                continue
            patch_bgr = mosaic[py-48:py+48, px-48:px+48]
            patch_gray = gray_full[py-48:py+48, px-48:px+48]
            std_g = float(np.std(patch_gray))
            if std_g < 4.0:
                continue

            # Canopy ExG gate on patch center
            exg_mean, sunward_crown = lib_v94.canopy_exg_annulus(patch_bgr, 48, 48, r_inner=6, r_outer=22)
            if exg_mean > 0.04 or sunward_crown > 0.14:
                canopy_rejected += 1
                continue

            mean_g = float(np.mean(patch_gray))
            edges = cv2.Canny(patch_gray, 35, 110)
            edge_dens = float(np.mean(edges > 0))
            lap_var = float(np.var(cv2.Laplacian(patch_gray, cv2.CV_32F)))
            feats.append([mean_g, std_g, edge_dens, math.log1p(lap_var)])
            patch_records.append((px, py, patch_gray, exg_mean, sunward_crown, edges))

    if not patch_records:
        sector_scores.append({"sector_id": sid, "region": s["region"], "name": s["name"], "lat": s["lat"], "lng": s["lng"], "clean_tiles": len(meta["tiles"]), "top_score": 0.0, "hits": 0})
        continue

    feats_arr = np.array(feats, dtype=np.float32)
    f_mean = np.mean(feats_arr, axis=0)
    f_std = np.std(feats_arr, axis=0) + 1e-5
    z_dists = np.sqrt(np.sum(((feats_arr - f_mean) / f_std) ** 2, axis=1))

    scored_patches = []
    for idx, (px, py, patch_gray, exg_mean, sunward_crown, edges) in enumerate(patch_records):
        tx_f = (cx - 3) + px / 256.0
        ty_f = (cy - 3) + py / 256.0
        plat, plng = num2deg_float(tx_f, ty_f, 17)

        elev_c, tpi_c = query_dem_tpi(dem_arr, dcx, dcy, dmpp, plat, plng)
        wild_km = query_wild_km(cys, cxs, ccx, ccy, cmpp, plat, plng)

        p_rad = lib_v94.polar_radial_symmetry_score(patch_gray)
        c_wall = lib_v94.converging_wall_score(patch_gray)
        r_rim = lib_v94.raised_rim_crater_score(tpi_c, patch_gray)
        ood = float(min(z_dists[idx], 6.0) * 12.0)

        track_pen = lib_v94.track_anisotropy_penalty(patch_gray)
        if track_pen < 0.5:
            track_suppressed += 1
        wild_wt = 1.0 if wild_km >= 1.5 else (0.75 if wild_km >= 0.5 else 0.40)

        # Estimate dominant feature bounding box in meters from Canny edges
        eys, exs = np.where(edges > 0)
        if len(eys) > 10:
            w_m = round((int(np.percentile(exs, 90)) - int(np.percentile(exs, 10))) * mpp_opt, 1)
            h_m = round((int(np.percentile(eys, 90)) - int(np.percentile(eys, 10))) * mpp_opt, 1)
        else:
            w_m, h_m = 40.0, 40.0

        raw_score = p_rad + c_wall + r_rim + ood
        total_score = raw_score * track_pen * wild_wt

        scored_patches.append({
            "sector_id": sid,
            "region": s["region"],
            "sector_name": s["name"],
            "lat": round(plat, 6),
            "lng": round(plng, 6),
            "px_x": int(px),
            "px_y": int(py),
            "width_m": w_m,
            "height_m": h_m,
            "score": round(total_score, 2),
            "raw_score": round(raw_score, 2),
            "polar_radial": round(p_rad, 2),
            "converging_wall": round(c_wall, 2),
            "raised_rim": round(r_rim, 2),
            "ood_rarity": round(ood, 2),
            "track_pen": round(track_pen, 2),
            "exg_mean": round(exg_mean, 4),
            "sunward_crown": round(sunward_crown, 4),
            "wild_km": round(wild_km, 2),
            "elev_m": round(elev_c, 1),
            "tpi_m": round(tpi_c, 2),
        })

    scored_patches.sort(key=lambda x: x["score"], reverse=True)
    best = scored_patches[0]
    hits = sum(1 for p in scored_patches if p["score"] >= 80.0)
    sector_scores.append({
        "sector_id": sid,
        "region": s["region"],
        "name": s["name"],
        "lat": s["lat"],
        "lng": s["lng"],
        "clean_tiles": len(meta["tiles"]),
        "top_score": best["score"],
        "hits": hits,
    })
    top_candidates_per_sector.append(best)
    print(f"  {sid} ({s['region']}): top={best['score']:.2f} [rad={best['polar_radial']:.1f}, wall={best['converging_wall']:.1f}, rim={best['raised_rim']:.1f}, ood={best['ood_rarity']:.1f}, trk={best['track_pen']}, wild={best['wild_km']:.1f}km] | hits={hits}")

sector_scores.sort(key=lambda x: x["top_score"], reverse=True)
top_candidates_per_sector.sort(key=lambda x: x["score"], reverse=True)
top12 = top_candidates_per_sector[:12]

summary = {
    "optical_clean": opt_clean,
    "optical_clouds": opt_clouds,
    "optical_fail": opt_fail,
    "dem_tiles": dem_ok,
    "civmask_tiles": civ_ok,
    "canopy_rejected": canopy_rejected,
    "track_suppressed": track_suppressed,
    "sector_scores": sector_scores,
    "top12": top12,
}
with open(os.path.join(BASE_DIR, "step1_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nStep 1 complete. Canopy rejected={canopy_rejected}, Track suppressed={track_suppressed}.")
print(f"Top 12 distinct-sector candidates selected (scores {top12[0]['score']} down to {top12[-1]['score']}).")
