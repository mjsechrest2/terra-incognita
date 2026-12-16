import os
import sys
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import cv2
from PIL import Image, ImageDraw
import requests
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, "/tmp/terra_v7")
import lib_v94

BASE_DIR = "/tmp/terra_v7/b37c"
TILES_DIR = os.path.join(BASE_DIR, "tiles")
AUDITS_DIR = os.path.join(BASE_DIR, "audits")
ZOOMS_DIR = os.path.join(BASE_DIR, "zooms")
for d in [TILES_DIR, AUDITS_DIR, ZOOMS_DIR]:
    os.makedirs(d, exist_ok=True)

HEADERS = {
    'User-Agent': lib_v94.USER_AGENT
}

# Prior Mongolia / Gobi sectors to stay >= 5 km clear of
PRIOR_GOBI = [
    ("MG-01", 44.685, 98.425),
    ("MG-02", 44.345, 99.385),
    ("MG-03", 44.925, 100.845),
    ("MG-04", 45.485, 95.825),
    ("MG-05", 46.085, 96.485),
    ("B11-GA", 45.840, 96.320),
]

SECTORS = [
    # 1. Govi-Altai & Bayankhongor Steppe-Desert Transition (6 sectors)
    {"id": "GB-ALT-01", "region": "Govi-Altai Steppe", "name": "Bayan-Olgii East Pediment", "lat": 46.850, "lng": 96.450},
    {"id": "GB-ALT-02", "region": "Govi-Altai Steppe", "name": "Taishir South Basalt Terrace", "lat": 46.420, "lng": 97.350},
    {"id": "GB-ALT-03", "region": "Govi-Altai Steppe", "name": "Biger-Chandmani Steppe Basin", "lat": 45.650, "lng": 97.650},
    {"id": "GB-ALT-04", "region": "Bayankhongor Steppe", "name": "Bayan-Tsagaan Dry Terrace", "lat": 45.250, "lng": 99.150},
    {"id": "GB-ALT-05", "region": "Bayankhongor Steppe", "name": "Buutsagaan Steppe Bench", "lat": 46.150, "lng": 98.850},
    {"id": "GB-ALT-06", "region": "Bayankhongor Steppe", "name": "Jinst-Bayanlig North Apron", "lat": 45.450, "lng": 100.650},

    # 2. Ovorkhangai & Dundgovi Central Steppe (5 sectors)
    {"id": "GB-CEN-01", "region": "Central Gobi Steppe", "name": "Guchin-Us Steppe Pediment", "lat": 45.550, "lng": 102.350},
    {"id": "GB-CEN-02", "region": "Central Gobi Steppe", "name": "Bogd-Arts Bogd North Rim", "lat": 44.850, "lng": 102.950},
    {"id": "GB-CEN-03", "region": "Dundgovi Steppe", "name": "Saikhan-Ovoo Ongi Terrace", "lat": 45.450, "lng": 103.850},
    {"id": "GB-CEN-04", "region": "Dundgovi Steppe", "name": "Delgerkhangai Granite Plain", "lat": 45.150, "lng": 104.950},
    {"id": "GB-CEN-05", "region": "Dundgovi Steppe", "name": "Ulziit-Gobi East Steppe", "lat": 44.950, "lng": 106.550},

    # 3. Omnogovi (South Gobi) Gravel Pediments & Basins (5 sectors)
    {"id": "GB-SOU-01", "region": "South Gobi Desert", "name": "Gurvantes Nemegt North Apron", "lat": 43.650, "lng": 101.250},
    {"id": "GB-SOU-02", "region": "South Gobi Desert", "name": "Sevrei-Noyon Gravel Plain", "lat": 43.350, "lng": 102.450},
    {"id": "GB-SOU-03", "region": "South Gobi Desert", "name": "Bulgan Bayanzag North Steppe", "lat": 44.250, "lng": 103.650},
    {"id": "GB-SOU-04", "region": "South Gobi Desert", "name": "Khanbogd East Gobi Pediment", "lat": 43.250, "lng": 107.150},
    {"id": "GB-SOU-05", "region": "South Gobi Desert", "name": "Nomgon South Basin Margin", "lat": 42.850, "lng": 105.250},

    # 4. West Gobi & Inner Mongolia Border Steppe (4 sectors)
    {"id": "GB-WRN-01", "region": "West Gobi Desert", "name": "Tost-Uul West Gravel Plain", "lat": 43.150, "lng": 99.850},
    {"id": "GB-WRN-02", "region": "West Gobi Desert", "name": "Edren-Nuruu South Pediment", "lat": 43.450, "lng": 97.650},
    {"id": "GB-IMN-01", "region": "Inner Mongolia Steppe", "name": "Ejin North Black Gobi Plain", "lat": 42.650, "lng": 101.650},
    {"id": "GB-IMN-02", "region": "Inner Mongolia Steppe", "name": "Urad North Desert-Steppe", "lat": 42.750, "lng": 106.850},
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


def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return (lat_deg, lon_deg)


def pixel_to_latlng(xtile, ytile, px, py, zoom):
    return num2deg(xtile + px / 256.0, ytile + py / 256.0, zoom)


def fetch_tile(layer, z, x, y):
    sub = os.path.join(TILES_DIR, layer)
    os.makedirs(sub, exist_ok=True)
    ext = "png" if layer in ("dem", "civmask") else "jpg"
    fpath = os.path.join(sub, f"{z}_{x}_{y}.{ext}")
    if os.path.exists(fpath) and os.path.getsize(fpath) > 100:
        return fpath, True

    if layer in ("optical", "zoom"):
        url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    elif layer == "dem":
        url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
    elif layer == "civmask":
        url = f"https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}"
    elif layer == "s2":
        url = f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg"
    else:
        raise ValueError(layer)

    for _ in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            if r.status_code == 200 and len(r.content) > 100:
                with open(fpath, "wb") as f:
                    f.write(r.content)
                return fpath, False
        except Exception:
            time.sleep(0.3)
    return None, False


def decode_terrarium(img_path):
    arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    return (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0


def main():
    for sec in SECTORS:
        assert 42.50 <= sec["lat"] <= 47.50, f"{sec['id']} lat out of bounds"
        assert 96.00 <= sec["lng"] <= 108.00, f"{sec['id']} lng out of bounds"
        for pid, plat, plng in PRIOR_GOBI:
            d = haversine_km(sec["lat"], sec["lng"], plat, plng)
            assert d >= 5.0, f"{sec['id']} within 5km of {pid} ({d:.2f} km)"
    for i in range(len(SECTORS)):
        for j in range(i + 1, len(SECTORS)):
            d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
            assert d >= 5.0, f"{SECTORS[i]['id']} and {SECTORS[j]['id']} too close ({d:.2f} km)"
    print(f"Verified {len(SECTORS)} sectors in Gobi/Mongolia bounds and >= 5km clear.")

    z_opt = 17
    z_dem = 14
    z_civ = 14
    z_s2 = 13

    dem_div = 2 ** (z_opt - z_dem)  # 8
    s2_div = 2 ** (z_opt - z_s2)    # 16

    optical_tasks = []
    dem_keys = set()
    civ_keys = set()
    sector_meta = {}

    for sec in SECTORS:
        cx, cy = deg2num(sec["lat"], sec["lng"], z_opt)
        tiles = []
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                tx, ty = cx + dx, cy + dy
                tiles.append((tx, ty))
                optical_tasks.append((sec["id"], z_opt, tx, ty))
                dem_keys.add((z_dem, tx // dem_div, ty // dem_div))
                civ_keys.add((z_civ, tx // dem_div, ty // dem_div))
        sector_meta[sec["id"]] = {**sec, "cx": cx, "cy": cy, "tiles": tiles}

    print(f"Planned: {len(SECTORS)} sectors, {len(optical_tasks)} optical (z={z_opt}), {len(dem_keys)} DEM (z={z_dem}), {len(civ_keys)} CivMask (z={z_civ})")

    opt_paths = {}
    dem_paths = {}
    civ_paths = {}

    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {}
        for sid, z, x, y in optical_tasks:
            futs[ex.submit(fetch_tile, "optical", z, x, y)] = ("optical", (sid, z, x, y))
        for z, x, y in dem_keys:
            futs[ex.submit(fetch_tile, "dem", z, x, y)] = ("dem", (z, x, y))
        for z, x, y in civ_keys:
            futs[ex.submit(fetch_tile, "civmask", z, x, y)] = ("civmask", (z, x, y))

        for fut in as_completed(futs):
            kind, key = futs[fut]
            fpath, _ = fut.result()
            if fpath:
                if kind == "optical":
                    opt_paths[key] = fpath
                elif kind == "dem":
                    dem_paths[key] = fpath
                elif kind == "civmask":
                    civ_paths[key] = fpath

    print(f"Downloaded: optical={len(opt_paths)}, dem={len(dem_paths)}, civmask={len(civ_paths)}")

    dem_cache = {}
    for (z, x, y), fpath in dem_paths.items():
        elev = decode_terrarium(fpath)
        lat_c, _ = num2deg(x + 0.5, y + 0.5, z)
        res_m = 156543.03 * math.cos(math.radians(lat_c)) / (2 ** z)
        gy, gx = np.gradient(elev, res_m)
        slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        mean_nb = ndimage.uniform_filter(elev, size=21, mode='nearest')
        tpi = elev - mean_nb
        dem_cache[(z, x, y)] = (elev, slope_deg, tpi, res_m)

    civ_cache = {}
    for (z, x, y), fpath in civ_paths.items():
        img = Image.open(fpath).convert("RGBA")
        arr = np.array(img)
        road_mask = (arr[:, :, 3] > 20) & ((arr[:, :, 0] > 30) | (arr[:, :, 1] > 30) | (arr[:, :, 2] > 30))
        civ_cache[(z, x, y)] = road_mask

    cloud_tiles = 0
    valid_optical = 0
    canopy_rejected = 0
    track_suppressed = 0
    civ_rejected = 0
    dem_rejected = 0
    sector_bg_means = {s["id"]: [] for s in SECTORS}
    sector_bg_stds = {s["id"]: [] for s in SECTORS}
    raw_candidates = []

    for (sid, z, x, y), fpath in opt_paths.items():
        img_bgr = cv2.imread(fpath)
        if img_bgr is None:
            continue
        ok_cloud, white_frac = lib_v94.hsv_cloud_gate(img_bgr, white_frac_thresh=0.35)
        if not ok_cloud:
            cloud_tiles += 1
            continue
        valid_optical += 1

        arr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = gray_u8.astype(np.float32)
        sector_bg_means[sid].append(float(np.mean(gray)))
        sector_bg_stds[sid].append(float(np.std(gray)))

        dem_key = (z_dem, x // dem_div, y // dem_div)
        if dem_key not in dem_cache:
            continue
        elev_map, slope_map, tpi_map, res_m_14 = dem_cache[dem_key]

        lat_tile, _ = num2deg(x + 0.5, y + 0.5, z)
        res_m_opt = 156543.03 * math.cos(math.radians(lat_tile)) / (2 ** z)

        civ_key = (z_civ, x // dem_div, y // dem_div)
        road_mask = civ_cache.get(civ_key, None)

        # Dual detection:
        # 1) Dark-core pits/craters/shadowed enclosures
        mn = np.min(arr, axis=2)
        mx = np.max(arr, axis=2)
        dark_mask = (mn <= 40) & (mx <= 82)
        # 2) High-contrast stone mounds / ring structures (local anomaly vs 35px median)
        bg_blur = cv2.GaussianBlur(gray, (35, 35), 0)
        abs_diff = np.abs(gray - bg_blur)
        struct_mask = abs_diff > 28.0

        combined_mask = ndimage.binary_closing(dark_mask | struct_mask, structure=np.ones((3, 3)))
        labeled, n_comp = ndimage.label(combined_mask)
        if n_comp == 0:
            continue

        objs = ndimage.find_objects(labeled)
        for comp_id, slc in enumerate(objs, start=1):
            if slc is None:
                continue
            ys, xs = slc
            comp_mask = (labeled[ys, xs] == comp_id)
            area_px = int(np.sum(comp_mask))
            if area_px < 20 or area_px > 12000:
                continue

            h_px = ys.stop - ys.start
            w_px = xs.stop - xs.start
            aspect = max(h_px, w_px) / max(1, min(h_px, w_px))
            if aspect > 3.8:
                continue

            cy_px = (ys.start + ys.stop) / 2.0
            cx_px = (xs.start + xs.stop) / 2.0
            if cy_px < 20 or cy_px > 236 or cx_px < 20 or cx_px > 236:
                continue

            # Upstream z=14 DEM + CivMask gating
            dx14 = max(0, min(255, int(((x % dem_div) * 256 + cx_px) / dem_div)))
            dy14 = max(0, min(255, int(((y % dem_div) * 256 + cy_px) / dem_div)))

            elev = float(elev_map[dy14, dx14])
            slope = float(slope_map[dy14, dx14])
            tpi = float(tpi_map[dy14, dx14])

            # Reject steep mountain cliffs/gorges
            if slope > 28.0 or abs(tpi) > 25.0:
                dem_rejected += 1
                continue

            wild_km = 5.0
            if road_mask is not None and np.any(road_mask):
                ry, rx = np.where(road_mask)
                min_px = float(np.min(np.hypot(ry - dy14, rx - dx14)))
                wild_km = round(min_px * res_m_14 / 1000.0, 2)
            else:
                wild_km = round(256 * res_m_14 / 1000.0, 2)

            if wild_km < 0.15:
                civ_rejected += 1
                continue

            # Vegetation / canopy shadow gate
            exg_mean, sunward_crown = lib_v94.canopy_exg_annulus(img_bgr, int(cx_px), int(cy_px), r_inner=6, r_outer=22)
            if exg_mean > 0.04 or sunward_crown > 0.14:
                canopy_rejected += 1
                continue

            # Local 80x80 patch for exotic detectors
            py0 = max(0, int(cy_px) - 40)
            py1 = min(256, int(cy_px) + 40)
            px0 = max(0, int(cx_px) - 40)
            px1 = min(256, int(cx_px) + 40)
            patch_u8 = gray_u8[py0:py1, px0:px1]

            track_pen = lib_v94.track_anisotropy_penalty(patch_u8)
            if track_pen < 0.5:
                track_suppressed += 1
                continue

            polar_score = lib_v94.polar_radial_symmetry_score(patch_u8)
            wall_score = lib_v94.converging_wall_score(patch_u8)
            rim_score = lib_v94.raised_rim_crater_score(tpi, patch_u8)

            y0 = max(0, ys.start - 14)
            y1 = min(256, ys.stop + 14)
            x0 = max(0, xs.start - 14)
            x1 = min(256, xs.stop + 14)
            ring = gray[y0:y1, x0:x1]

            core_mean = float(np.mean(gray[ys, xs][comp_mask]))
            ring_p75 = float(np.percentile(ring, 75))
            ring_p25 = float(np.percentile(ring, 25))
            contrast = max(abs(ring_p75 - core_mean), abs(core_mean - ring_p25))
            if contrast < 24.0:
                continue

            lat, lng = pixel_to_latlng(x, y, cx_px, cy_px, z)
            if any(haversine_km(lat, lng, plat, plng) < 5.0 for _, plat, plng in PRIOR_GOBI):
                continue

            width_m = round(w_px * res_m_opt, 1)
            height_m = round(h_px * res_m_opt, 1)
            compactness = (4 * math.pi * area_px) / ((2 * (w_px + h_px)) ** 2 + 1e-6) * 4.0

            s2_key = (z_s2, x // s2_div, y // s2_div)

            raw_candidates.append({
                "sector_id": sid,
                "region": sector_meta[sid]["region"],
                "sector_name": sector_meta[sid]["name"],
                "tile_z": z,
                "tile_x": x,
                "tile_y": y,
                "px_x": round(cx_px, 1),
                "px_y": round(cy_px, 1),
                "lat": round(lat, 6),
                "lng": round(lng, 6),
                "area_px": area_px,
                "width_m": width_m,
                "height_m": height_m,
                "core_rgb_mean": round(core_mean, 2),
                "ring_p75": round(ring_p75, 2),
                "contrast": round(contrast, 2),
                "compactness": round(compactness, 3),
                "exg_mean": round(exg_mean, 4),
                "sunward_crown": round(sunward_crown, 4),
                "track_pen": round(track_pen, 2),
                "polar_score": round(polar_score, 2),
                "wall_score": round(wall_score, 2),
                "rim_score": round(rim_score, 2),
                "elev_m": round(elev, 1),
                "slope_deg": round(slope, 1),
                "tpi": round(tpi, 2),
                "wild_km": wild_km,
                "opt_path": fpath,
                "dem_key": list(dem_key),
                "civ_key": list(civ_key),
                "s2_key": list(s2_key),
            })

    for c in raw_candidates:
        sid = c["sector_id"]
        bg_mu = float(np.mean(sector_bg_means[sid])) if sector_bg_means[sid] else 120.0
        bg_sd = max(12.0, float(np.mean(sector_bg_stds[sid])) if sector_bg_stds[sid] else 25.0)
        ood_z = abs(bg_mu - c["core_rgb_mean"]) / bg_sd
        ood_rarity = min(ood_z * 6.0, 24.0)

        exotic_score = (
            min(c["polar_score"], 50.0) * 0.65 +
            min(c["wall_score"], 48.0) * 0.45 +
            min(c["rim_score"], 80.0) * 0.35 +
            min(c["contrast"], 120.0) * 0.25 +
            min(c["wild_km"], 3.0) * 3.0 +
            min(c["compactness"], 1.0) * 10.0 -
            max(0, c["slope_deg"] - 18.0) * 0.8
        )
        c["ood_rarity"] = round(ood_rarity, 2)
        c["score"] = round((exotic_score + ood_rarity) * c["track_pen"], 2)

    raw_candidates.sort(key=lambda c: c["score"], reverse=True)
    deduped = []
    for c in raw_candidates:
        if any(haversine_km(c["lat"], c["lng"], d["lat"], d["lng"]) < 0.08 for d in deduped):
            continue
        deduped.append(c)

    top12 = []
    seen_sectors = set()
    for c in deduped:
        if c["sector_id"] not in seen_sectors:
            top12.append(c)
            seen_sectors.add(c["sector_id"])
        if len(top12) == 12:
            break
    if len(top12) < 12:
        for c in deduped:
            if c not in top12:
                top12.append(c)
            if len(top12) == 12:
                break

    print(
        f"Scored: valid_optical={valid_optical}, cloud_tiles={cloud_tiles}, "
        f"canopy_rejected={canopy_rejected}, track_suppressed={track_suppressed}, "
        f"civ_rejected={civ_rejected}, dem_rejected={dem_rejected}, "
        f"raw_hits={len(raw_candidates)}, deduped={len(deduped)}, "
        f"top12={len(top12)} across {len(set(c['sector_id'] for c in top12))} distinct sectors"
    )

    s2_keys_needed = set(tuple(c["s2_key"]) for c in top12)
    s2_paths = {}
    z18_paths = {}

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {}
        for z, x, y in s2_keys_needed:
            futs[ex.submit(fetch_tile, "s2", z, x, y)] = ("s2", (z, x, y))
        for idx, c in enumerate(top12, start=1):
            z18_x, z18_y = deg2num(c["lat"], c["lng"], 18)
            futs[ex.submit(fetch_tile, "zoom", 18, z18_x, z18_y)] = ("zoom", (idx - 1, z18_x, z18_y))

        for fut in as_completed(futs):
            kind, key = futs[fut]
            fpath, _ = fut.result()
            if fpath:
                if kind == "s2":
                    s2_paths[key] = fpath
                else:
                    z18_paths[key[0]] = (fpath, key[1], key[2])

    zoom_count = 0
    for idx, c in enumerate(top12, start=1):
        cid = f"CAND-{idx:02d}"
        c["cand_id"] = cid

        sk = tuple(c["s2_key"])
        s2_val = -1.0
        if sk in s2_paths:
            s2_arr = np.array(Image.open(s2_paths[sk]).convert("RGB"))
            sx13 = max(0, min(255, int(((c["tile_x"] % s2_div) * 256 + c["px_x"]) / s2_div)))
            sy13 = max(0, min(255, int(((c["tile_y"] % s2_div) * 256 + c["px_y"]) / s2_div)))
            s2_val = float(np.mean(s2_arr[sy13, sx13]))
        c["s2_mean"] = round(s2_val, 1)

        if (idx - 1) in z18_paths:
            z18_path, z18_x, z18_y = z18_paths[idx - 1]
            im = Image.open(z18_path).convert("RGB")
            n = 2.0 ** 18
            fx = (c["lng"] + 180.0) / 360.0 * n
            lat_rad = math.radians(c["lat"])
            fy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
            px = int((fx - z18_x) * 256)
            py = int((fy - z18_y) * 256)
            draw = ImageDraw.Draw(im)
            draw.rectangle([px - 20, py - 20, px + 20, py + 20], outline=(255, 60, 60), width=2)
            out_z = os.path.join(ZOOMS_DIR, f"{cid}_z18.png")
            im.save(out_z)
            c["z18_crop"] = out_z
            zoom_count += 1

        fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=130)
        fig.suptitle(
            f"{cid} | {c['sector_id']} ({c['region']})\n"
            f"Lat {c['lat']}, Lng {c['lng']} | Dim ~{c['width_m']}x{c['height_m']}m | "
            f"ASL {c['elev_m']}m | Slope {c['slope_deg']}° | TPI {c['tpi']} | Wild {c['wild_km']}km | OOD {c['ood_rarity']}\n"
            f"Polar {c['polar_score']} | Wall {c['wall_score']} | Rim {c['rim_score']} | Score {c['score']}",
            fontsize=9.5, fontweight='bold'
        )

        opt_im = Image.open(c["opt_path"]).convert("RGB")
        axes[0, 0].imshow(opt_im)
        axes[0, 0].plot(c["px_x"], c["px_y"], 'r+', markersize=14, markeredgewidth=2)
        axes[0, 0].set_title(f"1. Optical z=17 (Contrast {c['contrast']}, TrackPen {c['track_pen']})")
        axes[0, 0].axis('off')

        if c.get("z18_crop"):
            axes[0, 1].imshow(Image.open(c["z18_crop"]))
        axes[0, 1].set_title("2. High-Res Zoom (z=18)")
        axes[0, 1].axis('off')

        dk = tuple(c["dem_key"])
        elev_map, slope_map, tpi_map, _ = dem_cache[dk]
        dx14 = int(((c["tile_x"] % dem_div) * 256 + c["px_x"]) / dem_div)
        dy14 = int(((c["tile_y"] % dem_div) * 256 + c["px_y"]) / dem_div)
        axes[1, 0].imshow(tpi_map, cmap='coolwarm', vmin=-10, vmax=10)
        axes[1, 0].plot(dx14, dy14, 'ko', markersize=8, fillstyle='none', markeredgewidth=2)
        axes[1, 0].set_title(f"3. Terrarium DEM TPI (TPI={c['tpi']}, Slope={c['slope_deg']}°)")
        axes[1, 0].axis('off')

        if sk in s2_paths:
            s2_im = Image.open(s2_paths[sk]).convert("RGB")
            axes[1, 1].imshow(s2_im)
            sx13 = int(((c["tile_x"] % s2_div) * 256 + c["px_x"]) / s2_div)
            sy13 = int(((c["tile_y"] % s2_div) * 256 + c["px_y"]) / s2_div)
            axes[1, 1].plot(sx13, sy13, 'y+', markersize=14, markeredgewidth=2)
        axes[1, 1].set_title(f"4. ESA Sentinel-2 (Mean {c['s2_mean']}) | Wild {c['wild_km']}km")
        axes[1, 1].axis('off')

        plt.tight_layout()
        audit_path = os.path.join(AUDITS_DIR, f"{cid}_audit.png")
        plt.savefig(audit_path, bbox_inches='tight')
        plt.close(fig)
        c["audit_png"] = audit_path

    summary = {
        "sectors": len(SECTORS),
        "optical_downloaded": len(opt_paths),
        "optical_valid": valid_optical,
        "cloud_tiles": cloud_tiles,
        "dem_tiles": len(dem_paths),
        "civmask_tiles": len(civ_paths),
        "s2_tiles": len(s2_paths),
        "total_fused": len(opt_paths) + len(dem_paths) + len(civ_paths) + len(s2_paths),
        "audited_count": len(top12),
        "zoom_count": zoom_count,
        "canopy_rejected": canopy_rejected,
        "track_suppressed": track_suppressed,
        "civ_rejected": civ_rejected,
        "dem_rejected": dem_rejected,
        "candidates": top12,
    }
    with open(os.path.join(BASE_DIR, "candidates.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved candidates.json successfully.")


if __name__ == "__main__":
    main()
