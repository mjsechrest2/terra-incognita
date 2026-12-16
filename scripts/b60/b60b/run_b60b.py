import os
import sys
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import cv2
from PIL import Image
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/tmp/terra_repo/scripts")
import lib_v95

BASE_DIR = "/tmp/terra_v7/b60b"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
DEM_DIR = os.path.join(BASE_DIR, "tiles_dem")
CIV_DIR = os.path.join(BASE_DIR, "tiles_civmask")
S2_DIR = os.path.join(BASE_DIR, "tiles_s2")
Z18_DIR = os.path.join(BASE_DIR, "tiles_z18")
AUDITS_DIR = os.path.join(BASE_DIR, "audits")
ZOOMS_DIR = os.path.join(BASE_DIR, "zooms")
for d in [OPT_DIR, DEM_DIR, CIV_DIR, S2_DIR, Z18_DIR, AUDITS_DIR, ZOOMS_DIR]:
    os.makedirs(d, exist_ok=True)

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
HEADERS = {"User-Agent": USER_AGENT}

# 20 Frontier Sectors in Haruj al-Aswad North & Zillah-Wau an-Namus Volcanic Shield Margin (Central Libya)
# Bounds: lat 25.00 - 28.20, lng 17.50 - 20.50
# All >= 25 km apart, >= 10 km clear of TI-B59C-001 (27.387163, 16.757412) and all finds in terra_incognita_finds.geojson
SECTORS = [
    # 1. Haruj al-Aswad North Basalt Shield
    {"id": "HRJ-NTH-01", "region": "Haruj al-Aswad North Basalt Shield", "name": "North-West Haruj Basalt Rim", "lat": 27.950, "lng": 17.600},
    {"id": "HRJ-NTH-02", "region": "Haruj al-Aswad North Basalt Shield", "name": "North Haruj Lava Terrace", "lat": 28.080, "lng": 18.080},
    {"id": "HRJ-NTH-03", "region": "Haruj al-Aswad North Basalt Shield", "name": "Al Haruj al-Aswad West Margin", "lat": 27.450, "lng": 17.620},
    {"id": "HRJ-NTH-04", "region": "Haruj al-Aswad North Basalt Shield", "name": "Upper Haruj Basalt Plateau", "lat": 27.600, "lng": 18.120},
    {"id": "HRJ-NTH-05", "region": "Haruj al-Aswad North Basalt Shield", "name": "North-Central Haruj Shield", "lat": 27.180, "lng": 18.420},

    # 2. Zillah-North-East Volcanic Margin
    {"id": "HRJ-ZIL-01", "region": "Zillah-North-East Volcanic Margin", "name": "Zillah West Basalt Margin", "lat": 28.050, "lng": 18.680},
    {"id": "HRJ-ZIL-02", "region": "Zillah-North-East Volcanic Margin", "name": "Zillah South-West Lava Plain", "lat": 27.680, "lng": 18.780},
    {"id": "HRJ-ZIL-03", "region": "Zillah-North-East Volcanic Margin", "name": "Zillah-Sarir Basalt Steppe", "lat": 28.020, "lng": 19.350},
    {"id": "HRJ-ZIL-04", "region": "Zillah-North-East Volcanic Margin", "name": "Zillah South-East Volcanic Rim", "lat": 27.520, "lng": 19.480},
    {"id": "HRJ-ZIL-05", "region": "Zillah-North-East Volcanic Margin", "name": "East Zillah Basalt Terrace", "lat": 27.850, "lng": 20.150},

    # 3. Central Haruj Plateau & Lava Flow Margin
    {"id": "HRJ-CTR-01", "region": "Central Haruj Plateau & Lava Flow Margin", "name": "Central-West Haruj Basalt Field", "lat": 26.820, "lng": 17.680},
    {"id": "HRJ-CTR-02", "region": "Central Haruj Plateau & Lava Flow Margin", "name": "Haruj Core North Basalt Flow", "lat": 26.620, "lng": 18.250},
    {"id": "HRJ-CTR-03", "region": "Central Haruj Plateau & Lava Flow Margin", "name": "Central Haruj East Lava Rim", "lat": 26.900, "lng": 18.950},
    {"id": "HRJ-CTR-04", "region": "Central Haruj Plateau & Lava Flow Margin", "name": "South-West Haruj Basalt Slope", "lat": 26.180, "lng": 17.650},
    {"id": "HRJ-CTR-05", "region": "Central Haruj Plateau & Lava Flow Margin", "name": "Central-East Haruj Basalt Steppe", "lat": 26.450, "lng": 19.150},

    # 4. Wau an-Namus-Eastern Shield Margin
    {"id": "HRJ-WAU-01", "region": "Wau an-Namus-Eastern Shield Margin", "name": "Wau an-Namus North-West Margin", "lat": 25.580, "lng": 17.850},
    {"id": "HRJ-WAU-02", "region": "Wau an-Namus-Eastern Shield Margin", "name": "Wau an-Namus North Tephra Rim", "lat": 25.850, "lng": 18.420},
    {"id": "HRJ-WAU-03", "region": "Wau an-Namus-Eastern Shield Margin", "name": "Wau an-Namus East Basalt Plain", "lat": 25.180, "lng": 18.350},
    {"id": "HRJ-WAU-04", "region": "Wau an-Namus-Eastern Shield Margin", "name": "Haruj South-East Shield Margin", "lat": 25.950, "lng": 19.820},
    {"id": "HRJ-WAU-05", "region": "Wau an-Namus-Eastern Shield Margin", "name": "Zillah-Wau Far East Basalt Rim", "lat": 26.850, "lng": 20.220},
]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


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


def fetch_file(url, out_path, min_bytes=100):
    if os.path.exists(out_path) and os.path.getsize(out_path) > min_bytes:
        return True
    for _ in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 200 and len(r.content) > min_bytes:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return True
        except Exception:
            time.sleep(0.35)
    return False


def download_optical_tile(task):
    sid, dx, dy, x, y, z = task
    out_path = os.path.join(OPT_DIR, f"{sid}_{z}_{x}_{y}.jpg")
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    if not fetch_file(url, out_path, min_bytes=500):
        return (sid, dx, dy, x, y, False, False)
    img_bgr = cv2.imread(out_path)
    if img_bgr is None:
        if os.path.exists(out_path):
            os.remove(out_path)
        return (sid, dx, dy, x, y, False, False)
    clean, frac = lib_v95.hsv_cloud_gate(img_bgr, white_frac_thresh=0.35)
    if not clean:
        os.remove(out_path)
        return (sid, dx, dy, x, y, True, True)
    return (sid, dx, dy, x, y, True, False)


def build_dem_grid(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    arr = np.zeros((3 * 256, 3 * 256), dtype=np.float32)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            p = os.path.join(DEM_DIR, f"dem_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
                elev = (im[:, :, 0] * 256.0 + im[:, :, 1] + im[:, :, 2] / 256.0) - 32768.0
                arr[(dy + 1) * 256:(dy + 2) * 256, (dx + 1) * 256:(dx + 2) * 256] = elev
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    gy, gx = np.gradient(arr, mpp, mpp)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    return arr, slope_deg, cx14, cy14, mpp


def query_dem_metrics(dem_arr, slope_arr, cx14, cy14, mpp, lat, lng):
    fx, fy = deg2num_float(lat, lng, 14)
    px = int(np.clip((fx - (cx14 - 1)) * 256, 0, dem_arr.shape[1] - 1))
    py = int(np.clip((fy - (cy14 - 1)) * 256, 0, dem_arr.shape[0] - 1))
    elev_c = float(dem_arr[py, px])
    slope_c = float(np.mean(slope_arr[max(0, py - 1):py + 2, max(0, px - 1):px + 2]))
    r_px = max(5, int(300.0 / mpp))
    y0, y1 = max(0, py - r_px), min(dem_arr.shape[0], py + r_px + 1)
    x0, x1 = max(0, px - r_px), min(dem_arr.shape[1], px + r_px + 1)
    tpi_c = elev_c - float(np.mean(dem_arr[y0:y1, x0:x1]))
    crop = dem_arr[max(0, py - 48):py + 48, max(0, px - 48):px + 48]
    return elev_c, slope_c, tpi_c, crop


def build_civ_grid(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    arr = np.zeros((5 * 256, 5 * 256, 4), dtype=np.uint8)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            p = os.path.join(CIV_DIR, f"civ_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGBA"))
                arr[(dy + 2) * 256:(dy + 3) * 256, (dx + 2) * 256:(dx + 3) * 256] = im
    alpha = (arr[:, :, 3] > 20) & ((arr[:, :, 0] > 30) | (arr[:, :, 1] > 30) | (arr[:, :, 2] > 30))
    ys, xs = np.where(alpha)
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    return ys, xs, arr, cx14, cy14, mpp


def query_wild_km(ys, xs, cx14, cy14, mpp, lat, lng):
    if len(ys) == 0:
        return 5.5
    fx, fy = deg2num_float(lat, lng, 14)
    px = (fx - (cx14 - 2)) * 256
    py = (fy - (cy14 - 2)) * 256
    dists = np.hypot(xs - px, ys - py) * mpp / 1000.0
    return float(np.min(dists))


def main():
    with open("/tmp/terra_repo/terra_incognita_finds.geojson") as f:
        gj = json.load(f)
    prior_pts = [
        (feat["properties"].get("id", "prior"), feat["geometry"]["coordinates"][1], feat["geometry"]["coordinates"][0])
        for feat in gj["features"]
    ]
    prior_pts.append(("TI-B59C-001", 27.387163, 16.757412))

    for s in SECTORS:
        assert 25.00 <= s["lat"] <= 28.20, f"{s['id']} lat out of bounds"
        assert 17.50 <= s["lng"] <= 20.50, f"{s['id']} lng out of bounds"
        for pid, plat, plng in prior_pts:
            d = haversine_km(s["lat"], s["lng"], plat, plng)
            assert d >= 10.0, f"{s['id']} too close to {pid}: {d:.2f} km"
    for i in range(len(SECTORS)):
        for j in range(i + 1, len(SECTORS)):
            d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
            assert d >= 25.0, f"{SECTORS[i]['id']} and {SECTORS[j]['id']} too close: {d:.2f} km"

    print(f"Verified {len(SECTORS)} sectors in Haruj al-Aswad North & Zillah-Wau an-Namus Volcanic Shield Margin (all >=25 km apart, >=10 km clear of {len(prior_pts)} prior finds incl. TI-B59C-001).")

    z18_verified_sectors = 0
    for s in SECTORS:
        s["has_z18"] = lib_v95.has_z18_coverage(s["lat"], s["lng"])
        if s["has_z18"]:
            z18_verified_sectors += 1
    print(f"z=18 coverage verified: {z18_verified_sectors}/{len(SECTORS)} sectors.")

    opt_tasks = []
    sector_meta = {}
    for s in SECTORS:
        cx, cy = deg2num(s["lat"], s["lng"], 17)
        sector_meta[s["id"]] = {**s, "cx": cx, "cy": cy, "tiles": {}}
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                opt_tasks.append((s["id"], dx, dy, cx + dx, cy + dy, 17))

    print(f"Fetching {len(opt_tasks)} optical z=17 tiles across {len(SECTORS)} sectors...")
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

    print(f"Optical done: {opt_clean} clean, {opt_clouds} cloud-gated, {opt_fail} failed.")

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

    print(f"Fetching {len(dem_tasks)} DEM z=14 and {len(civ_tasks)} CivMask z=14 tiles...")
    with ThreadPoolExecutor(max_workers=20) as ex:
        dem_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), dem_tasks.items()) if ok)
        civ_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), civ_tasks.items()) if ok)
    print(f"Upstream DEM={dem_ok}/{len(dem_tasks)}, CivMask={civ_ok}/{len(civ_tasks)}")

    canopy_rejected = 0
    track_suppressed = 0
    canyon_suppressed = 0
    playa_suppressed = 0
    dune_suppressed = 0
    v95_boost_count = 0
    skylight_boost_count = 0
    closed_wall_boost_count = 0
    total_patches_scored = 0

    sector_scores = []
    top_candidates_per_sector = []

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
                        mosaic[(dy + 3) * 256:(dy + 4) * 256, (dx + 3) * 256:(dx + 4) * 256] = im
                        valid_mask[(dy + 3) * 256:(dy + 4) * 256, (dx + 3) * 256:(dx + 4) * 256] = True

        gray_full = cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY)
        dem_arr, slope_arr, dcx, dcy, dmpp = build_dem_grid(s["lat"], s["lng"])
        cys, cxs, civ_arr, ccx, ccy, cmpp = build_civ_grid(s["lat"], s["lng"])

        patch_records = []
        feats = []
        H, W = gray_full.shape
        for py in range(48, H - 48, 64):
            for px in range(48, W - 48, 64):
                if not np.all(valid_mask[py - 48:py + 48, px - 48:px + 48]):
                    continue
                patch_gray = gray_full[py - 48:py + 48, px - 48:px + 48]
                std_g = float(np.std(patch_gray))
                if std_g < 4.5:
                    continue
                mean_g = float(np.mean(patch_gray))
                edges = cv2.Canny(patch_gray, 35, 110)
                edge_dens = float(np.mean(edges > 0))
                lap_var = float(np.var(cv2.Laplacian(patch_gray, cv2.CV_32F)))
                feats.append([mean_g, std_g, edge_dens, math.log1p(lap_var)])
                patch_records.append((px, py, patch_gray))

        if not patch_records:
            sector_scores.append({
                "sector_id": sid, "region": s["region"], "lat": s["lat"], "lng": s["lng"],
                "clean_tiles": len(meta["tiles"]), "has_z18": s["has_z18"], "top_score": 0.0, "hits": 0
            })
            continue

        feats_arr = np.array(feats, dtype=np.float32)
        f_mean = np.mean(feats_arr, axis=0)
        f_std = np.std(feats_arr, axis=0) + 1e-5
        z_dists = np.sqrt(np.sum(((feats_arr - f_mean) / f_std) ** 2, axis=1))

        scored_patches = []
        for idx, (px, py, patch_gray) in enumerate(patch_records):
            exg_mean, sunward_crown = lib_v95.canopy_exg_annulus(mosaic, px, py, r_inner=6, r_outer=22)
            if exg_mean > 0.04 or sunward_crown > 0.14:
                canopy_rejected += 1
                continue

            tx_f = (cx - 3) + px / 256.0
            ty_f = (cy - 3) + py / 256.0
            plat, plng = num2deg_float(tx_f, ty_f, 17)

            elev_c, slope_c, tpi_c, _ = query_dem_metrics(dem_arr, slope_arr, dcx, dcy, dmpp, plat, plng)
            wild_km = query_wild_km(cys, cxs, ccx, ccy, cmpp, plat, plng)

            mpp_opt = 156543.03 * math.cos(math.radians(plat)) / (2 ** 17)
            patch_bgr = mosaic[py - 48:py + 48, px - 48:px + 48]

            v95_score, v95_info = lib_v95.score_candidate_v95(
                patch_bgr, patch_gray, slope_c, tpi_c, px_scale_m=mpp_opt
            )
            total_patches_scored += 1

            if v95_info["track_pen"] < 0.9:
                track_suppressed += 1
            if v95_info["canyon_pen"] < 0.9:
                canyon_suppressed += 1
            if v95_info["playa_pen"] < 0.9:
                playa_suppressed += 1
            if v95_info["dune_pen"] < 0.9:
                dune_suppressed += 1
            if v95_info["v95_boost"] > 0.0:
                v95_boost_count += 1
            if v95_info["is_compact_skylight"]:
                skylight_boost_count += 1
            if v95_info["is_closed_wall"]:
                closed_wall_boost_count += 1

            ood = float(min(z_dists[idx], 6.0) * 12.0)
            wild_wt = 1.0 if wild_km >= 1.5 else (0.75 if wild_km >= 0.5 else 0.40)
            terrace_wt = 1.10 if (0.5 <= slope_c <= 8.0) else (0.85 if slope_c < 0.3 else 1.0)
            z18_wt = 1.0 if s["has_z18"] else 0.65

            pen_prod = (
                v95_info["track_pen"]
                * v95_info["canyon_pen"]
                * v95_info["playa_pen"]
                * v95_info["dune_pen"]
            )
            raw_score = v95_info["base_score"] + ood
            total_score = (v95_score + ood * pen_prod) * wild_wt * terrace_wt * z18_wt
            patch_m = round(96 * mpp_opt, 1)

            scored_patches.append({
                "sector_id": sid,
                "region": s["region"],
                "sector_name": s["name"],
                "lat": round(plat, 6),
                "lng": round(plng, 6),
                "px_x": int(px),
                "px_y": int(py),
                "patch_m": patch_m,
                "score": round(total_score, 2),
                "v95_score": round(v95_score, 2),
                "raw_score": round(raw_score, 2),
                "polar_radial": v95_info["polar_radial"],
                "converging_wall": v95_info["converging_wall"],
                "raised_rim": v95_info["raised_rim"],
                "v95_boost": v95_info["v95_boost"],
                "is_compact_skylight": v95_info["is_compact_skylight"],
                "is_closed_wall": v95_info["is_closed_wall"],
                "ood_rarity": round(ood, 2),
                "track_pen": v95_info["track_pen"],
                "canyon_pen": v95_info["canyon_pen"],
                "playa_pen": v95_info["playa_pen"],
                "dune_pen": v95_info["dune_pen"],
                "playa_reason": v95_info["playa_reason"],
                "exg_mean": round(exg_mean, 4),
                "sunward_crown": round(sunward_crown, 4),
                "wild_km": round(wild_km, 2),
                "elev_m": round(elev_c, 1),
                "slope_deg": round(slope_c, 1),
                "tpi_m": round(tpi_c, 2),
                "has_z18": s["has_z18"],
            })

        if not scored_patches:
            sector_scores.append({
                "sector_id": sid, "region": s["region"], "lat": s["lat"], "lng": s["lng"],
                "clean_tiles": len(meta["tiles"]), "has_z18": s["has_z18"], "top_score": 0.0, "hits": 0
            })
            continue

        scored_patches.sort(key=lambda x: x["score"], reverse=True)
        best = scored_patches[0]
        hits = sum(1 for p in scored_patches if p["score"] >= 80.0)
        sector_scores.append({
            "sector_id": sid,
            "region": s["region"],
            "lat": s["lat"],
            "lng": s["lng"],
            "clean_tiles": len(meta["tiles"]),
            "has_z18": s["has_z18"],
            "top_score": best["score"],
            "hits": hits,
        })
        top_candidates_per_sector.append(best)
        print(
            f"  {sid} ({s['region']}): top={best['score']:.2f} "
            f"[rad={best['polar_radial']:.1f}, wall={best['converging_wall']:.1f}, rim={best['raised_rim']:.1f}, "
            f"boost={best['v95_boost']:.1f}, ood={best['ood_rarity']:.1f}, trk={best['track_pen']}, "
            f"slope={best['slope_deg']}°, wild={best['wild_km']:.1f}km] | hits={hits}"
        )

    sector_scores.sort(key=lambda x: x["top_score"], reverse=True)
    top_candidates_per_sector.sort(key=lambda x: x["score"], reverse=True)
    top12 = top_candidates_per_sector[:12]

    s2_tasks = {}
    for c in top12:
        cx13, cy13 = deg2num(c["lat"], c["lng"], 13)
        s2_tasks[(cx13, cy13)] = (
            f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/13/{cy13}/{cx13}.jpg",
            os.path.join(S2_DIR, f"s2_13_{cx13}_{cy13}.jpg")
        )

    print(f"Fetching {len(s2_tasks)} ESA Sentinel-2 Cloudless z=13 tiles...")
    with ThreadPoolExecutor(max_workers=12) as ex:
        s2_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), s2_tasks.items()) if ok)
    print(f"Downloaded S2={s2_ok}/{len(s2_tasks)}")

    sector_lookup = {s["id"]: s for s in SECTORS}
    audited_candidates = []
    total_z18_tiles = 0

    for idx, c in enumerate(top12, 1):
        cid = f"CAND-{idx:02d}"
        lat, lng = c["lat"], c["lng"]
        sec = sector_lookup[c["sector_id"]]

        cx17, cy17 = deg2num(sec["lat"], sec["lng"], 17)
        mosaic = np.zeros((7 * 256, 7 * 256, 3), dtype=np.uint8)
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                p = os.path.join(OPT_DIR, f"{c['sector_id']}_17_{cx17+dx}_{cy17+dy}.jpg")
                if os.path.exists(p):
                    mosaic[(dy + 3) * 256:(dy + 4) * 256, (dx + 3) * 256:(dx + 4) * 256] = np.array(Image.open(p).convert("RGB"))
        px, py = c["px_x"], c["px_y"]
        opt_crop = mosaic[max(0, py - 192):min(mosaic.shape[0], py + 192), max(0, px - 192):min(mosaic.shape[1], px + 192)]

        dem_arr, slope_arr, dcx, dcy, dmpp = build_dem_grid(sec["lat"], sec["lng"])
        elev, slope, tpi, dem_crop = query_dem_metrics(dem_arr, slope_arr, dcx, dcy, dmpp, lat, lng)

        cys, cxs, civ_arr, ccx, ccy, cmpp = build_civ_grid(sec["lat"], sec["lng"])
        wild_km = query_wild_km(cys, cxs, ccx, ccy, cmpp, lat, lng)
        wild_str = ">5.0 km" if wild_km > 5.0 else f"{wild_km:.2f} km"

        cx13, cy13 = deg2num(lat, lng, 13)
        s2_path = os.path.join(S2_DIR, f"s2_13_{cx13}_{cy13}.jpg")
        s2_img = np.array(Image.open(s2_path).convert("RGB")) if os.path.exists(s2_path) else np.zeros((256, 256, 3), dtype=np.uint8)
        fx13, fy13 = deg2num_float(lat, lng, 13)
        sx13 = int(np.clip((fx13 - cx13) * 256, 0, 255))
        sy13 = int(np.clip((fy13 - cy13) * 256, 0, 255))
        s2_mean = float(np.mean(s2_img))

        cx18, cy18 = deg2num(lat, lng, 18)
        fx18, fy18 = deg2num_float(lat, lng, 18)
        z18_mosaic = np.zeros((3 * 256, 3 * 256, 3), dtype=np.uint8)
        z18_ok = 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                x18, y18 = cx18 + dx, cy18 + dy
                p18 = os.path.join(Z18_DIR, f"{cid}_18_{x18}_{y18}.jpg")
                url18 = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/{y18}/{x18}"
                if fetch_file(url18, p18, min_bytes=500):
                    z18_mosaic[(dy + 1) * 256:(dy + 2) * 256, (dx + 1) * 256:(dx + 2) * 256] = np.array(Image.open(p18).convert("RGB"))
                    z18_ok += 1
        total_z18_tiles += z18_ok
        px18 = int((fx18 - (cx18 - 1)) * 256)
        py18 = int((fy18 - (cy18 - 1)) * 256)
        z18_crop = z18_mosaic[max(0, py18 - 220):min(768, py18 + 220), max(0, px18 - 220):min(768, px18 + 220)]

        out_z18 = os.path.join(ZOOMS_DIR, f"{cid}_z18.png")
        fig_z, ax_z = plt.subplots(figsize=(5.5, 5.5), dpi=130)
        ax_z.imshow(z18_crop)
        zh, zw = z18_crop.shape[:2]
        ax_z.axhline(zh // 2, color="cyan", lw=0.6, alpha=0.6)
        ax_z.axvline(zw // 2, color="cyan", lw=0.6, alpha=0.6)
        mpp18 = 156543.03 * math.cos(math.radians(lat)) / (2 ** 18)
        bar_px = 50.0 / mpp18
        ax_z.plot([20, 20 + bar_px], [zh - 25, zh - 25], color="yellow", lw=3)
        ax_z.text(20, zh - 33, f"50 m ({mpp18:.2f} m/px)", color="yellow", fontsize=8, fontweight="bold")
        ax_z.set_title(f"{cid} z=18 | {lat:.6f}, {lng:.6f}", fontsize=10, fontweight="bold")
        ax_z.axis("off")
        plt.tight_layout(pad=0.3)
        plt.savefig(out_z18, dpi=130)
        plt.close(fig_z)

        audit_path = os.path.join(AUDITS_DIR, f"{cid}_audit.png")
        fig, axes = plt.subplots(2, 2, figsize=(10, 9.2), dpi=130)
        fig.suptitle(
            f"{cid} | {c['sector_id']} ({c['region']}) | v9.5 Score {c['score']}\n"
            f"Lat {lat:.6f}, Lng {lng:.6f} | Patch ~{c['patch_m']}m | "
            f"ASL {elev:.1f}m | Slope {slope:.1f}° | TPI {tpi:+.2f}m | Wild {wild_str} | OOD {c['ood_rarity']}",
            fontsize=10, fontweight="bold"
        )

        axes[0, 0].imshow(opt_crop)
        axes[0, 0].axhline(opt_crop.shape[0] // 2, color="lime", lw=0.7, alpha=0.7)
        axes[0, 0].axvline(opt_crop.shape[1] // 2, color="lime", lw=0.7, alpha=0.7)
        axes[0, 0].set_title(
            f"1. Optical z=17 | rad={c['polar_radial']} wall={c['converging_wall']} rim={c['raised_rim']} boost={c['v95_boost']}",
            fontsize=8.5
        )
        axes[0, 0].axis("off")

        axes[0, 1].imshow(z18_crop)
        axes[0, 1].axhline(zh // 2, color="cyan", lw=0.7, alpha=0.7)
        axes[0, 1].axvline(zw // 2, color="cyan", lw=0.7, alpha=0.7)
        axes[0, 1].plot([20, 20 + bar_px], [zh - 25, zh - 25], color="yellow", lw=3)
        axes[0, 1].text(20, zh - 33, "50 m", color="yellow", fontsize=8, fontweight="bold")
        axes[0, 1].set_title(f"2. High-Res Verification z=18 ({mpp18:.2f} m/px)", fontsize=8.5)
        axes[0, 1].axis("off")

        im_dem = axes[1, 0].imshow(dem_crop, cmap="terrain")
        axes[1, 0].plot(dem_crop.shape[1] // 2, dem_crop.shape[0] // 2, "ko", markersize=7, fillstyle="none", markeredgewidth=1.8)
        axes[1, 0].set_title(f"3. Terrarium DEM z=14 | ASL {elev:.1f}m | Slope {slope:.1f}° | TPI {tpi:+.2f}m", fontsize=8.5)
        axes[1, 0].axis("off")
        plt.colorbar(im_dem, ax=axes[1, 0], fraction=0.046, pad=0.04)

        axes[1, 1].imshow(s2_img)
        axes[1, 1].plot(sx13, sy13, "y+", markersize=12, markeredgewidth=2)
        axes[1, 1].set_title(f"4. ESA S2 z=13 (mean={s2_mean:.1f}) | CivMask Wild {wild_str}", fontsize=8.5)
        axes[1, 1].axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(audit_path, dpi=130)
        plt.close(fig)

        rec = {
            **c,
            "cand_id": cid,
            "elev_m": round(elev, 1),
            "slope_deg": round(slope, 1),
            "tpi_m": round(tpi, 2),
            "wild_km": round(wild_km, 2),
            "wild_str": wild_str,
            "s2_mean": round(s2_mean, 1),
            "audit_png": audit_path,
            "z18_crop": out_z18,
            "verdict": "PENDING_VISUAL_AUDIT",
            "audit_notes": "",
        }
        audited_candidates.append(rec)

    total_fused = opt_clean + dem_ok + civ_ok + s2_ok + total_z18_tiles
    summary = {
        "batch": "60B",
        "targeter_version": "v9.5",
        "region": "Haruj al-Aswad North & Zillah-Wau an-Namus Volcanic Shield Margin (Central Libya)",
        "sectors_scanned": len(SECTORS),
        "z18_verified_sectors": z18_verified_sectors,
        "patches_scored": total_patches_scored,
        "tiles": {
            "opt": opt_clean,
            "opt_clouds_gated": opt_clouds,
            "opt_failed": opt_fail,
            "dem": dem_ok,
            "civ": civ_ok,
            "s2": s2_ok,
            "z18_separate": total_z18_tiles,
            "total_fused": total_fused,
        },
        "v95_detector_stats": {
            "canopy_exg_gated": canopy_rejected,
            "track_anisotropy_gated": track_suppressed,
            "canyon_gully_gated": canyon_suppressed,
            "playa_shoreline_gated": playa_suppressed,
            "dune_periodicity_gated": dune_suppressed,
            "v95_boost_total": v95_boost_count,
            "skylight_boost": skylight_boost_count,
            "closed_wall_boost": closed_wall_boost_count,
        },
        "audited": len(audited_candidates),
        "retained": 0,
        "rejected": 0,
        "sector_scores": sector_scores,
        "candidates": audited_candidates,
    }
    with open(os.path.join(BASE_DIR, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSweep complete! Total fused tiles: {total_fused} (opt={opt_clean}, dem={dem_ok}, civ={civ_ok}, s2={s2_ok}, z18={total_z18_tiles})")
    print(f"Cloud-gated: {opt_clouds}, Failed: {opt_fail}")
    print(f"Canopy ExG gated: {canopy_rejected}, Track anisotropy gated: {track_suppressed}, Canyon gated: {canyon_suppressed}, Playa gated: {playa_suppressed}, Dune gated: {dune_suppressed}")
    print(f"v9.5 boosts: total={v95_boost_count} (skylight={skylight_boost_count}, closed_wall={closed_wall_boost_count})")
    print(f"Audited {len(audited_candidates)} candidates saved to {os.path.join(BASE_DIR, 'results.json')}")


if __name__ == "__main__":
    main()
