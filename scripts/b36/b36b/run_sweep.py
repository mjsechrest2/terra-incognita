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

BASE_DIR = "/tmp/terra_v7/b36b"
TILES_DIR = os.path.join(BASE_DIR, "tiles")
AUDITS_DIR = os.path.join(BASE_DIR, "audits")
ZOOMS_DIR = os.path.join(BASE_DIR, "zooms")
for d in [TILES_DIR, AUDITS_DIR, ZOOMS_DIR]:
    os.makedirs(d, exist_ok=True)

HEADERS = {
    'User-Agent': lib_v94.USER_AGENT
}

# Prior WA coordinates from b21d and b24b to stay >= 5 km clear of
PRIOR_WA = [
    ("TI-B21D-C01", -30.627286, 127.252235),
    ("TI-B21D-C02", -21.441844, 120.845071),
    ("TI-B21D-C03", -31.382658, 127.950833),
    ("TI-B21D-C04", -31.177211, 126.843971),
    ("TI-B21D-C05", -24.776010, 126.121105),
    ("TI-B21D-C06", -21.913815, 119.360758),
    ("TI-B21D-C07", -31.312362, 126.182184),
    ("TI-B21D-C08", -31.217417, 129.172590),
    ("TI-B21D-C09", -24.655111, 124.843515),
    ("TI-B21D-C10", -25.118496, 125.443182),
    ("TI-B21D-C11", -22.574152, 118.429388),
    ("TI-B21D-C12", -24.350576, 126.956956),
    ("B24B-CAND06", -31.584965, 129.348414),
]

SECTORS = [
    # Nullarbor Plain Calcrete Karst (10 sectors)
    {"id": "WA-NUL-01", "region": "Nullarbor Plain", "name": "Nullarbor West-Central Calcrete Plain", "lat": -30.950, "lng": 125.450},
    {"id": "WA-NUL-02", "region": "Nullarbor Plain", "name": "Nullarbor North-Central Carlisle Plain", "lat": -29.850, "lng": 126.250},
    {"id": "WA-NUL-03", "region": "Nullarbor Plain", "name": "Nullarbor Central-North Karst Margin", "lat": -30.150, "lng": 127.650},
    {"id": "WA-NUL-04", "region": "Nullarbor Plain", "name": "Nullarbor East-Central Loongana Margin", "lat": -30.450, "lng": 128.450},
    {"id": "WA-NUL-05", "region": "Nullarbor Plain", "name": "Nullarbor South-Central Mundrabilla Karst", "lat": -31.420, "lng": 127.420},
    {"id": "WA-NUL-06", "region": "Nullarbor Plain", "name": "Nullarbor South-West Cocklebiddy North", "lat": -31.650, "lng": 126.050},
    {"id": "WA-NUL-07", "region": "Nullarbor Plain", "name": "Nullarbor West-Northwest Rawlinna Margin", "lat": -30.520, "lng": 125.120},
    {"id": "WA-NUL-08", "region": "Nullarbor Plain", "name": "Nullarbor North-East Forrest Karst", "lat": -30.250, "lng": 128.850},
    {"id": "WA-NUL-09", "region": "Nullarbor Plain", "name": "Nullarbor East-Southeast Eucla North", "lat": -31.320, "lng": 128.720},
    {"id": "WA-NUL-10", "region": "Nullarbor Plain", "name": "Nullarbor Far-East Border Karst", "lat": -30.880, "lng": 129.650},

    # Pilbara Shield Bare Ironstone & Craton (10 sectors)
    {"id": "WA-PIL-01", "region": "Pilbara Shield", "name": "Pilbara West Chichester Bare Ironstone", "lat": -21.850, "lng": 117.650},
    {"id": "WA-PIL-02", "region": "Pilbara Shield", "name": "Pilbara Central Fortescue North Escarpment", "lat": -22.150, "lng": 118.250},
    {"id": "WA-PIL-03", "region": "Pilbara Shield", "name": "Pilbara Hamersley Range West Bare Gorge", "lat": -22.420, "lng": 117.450},
    {"id": "WA-PIL-04", "region": "Pilbara Shield", "name": "Pilbara Hamersley East Bare Ironstone", "lat": -22.850, "lng": 119.150},
    {"id": "WA-PIL-05", "region": "Pilbara Shield", "name": "Pilbara East Nullagine Craton Margin", "lat": -21.950, "lng": 120.350},
    {"id": "WA-PIL-06", "region": "Pilbara Shield", "name": "Pilbara North-East Marble Bar South Ridge", "lat": -21.450, "lng": 119.950},
    {"id": "WA-PIL-07", "region": "Pilbara Shield", "name": "Pilbara South-East Balfour Downs Bare Margin", "lat": -22.650, "lng": 120.950},
    {"id": "WA-PIL-08", "region": "Pilbara Shield", "name": "Pilbara Far-East Rudall River Bare Outcrop", "lat": -22.350, "lng": 122.150},
    {"id": "WA-PIL-09", "region": "Pilbara Shield", "name": "Pilbara South-West Ashburton Bare Calcrete", "lat": -23.250, "lng": 117.850},
    {"id": "WA-PIL-10", "region": "Pilbara Shield", "name": "Pilbara South-Central Newman South Margin", "lat": -23.550, "lng": 119.650},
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
    # Verify bounds & 5km clearance
    for sec in SECTORS:
        assert -32.00 <= sec["lat"] <= -21.00, f"{sec['id']} lat out of bounds"
        assert 117.00 <= sec["lng"] <= 131.00, f"{sec['id']} lng out of bounds"
        for pid, plat, plng in PRIOR_WA:
            d = haversine_km(sec["lat"], sec["lng"], plat, plng)
            assert d >= 5.0, f"{sec['id']} within 5km of {pid} ({d:.2f} km)"
    for i in range(len(SECTORS)):
        for j in range(i + 1, len(SECTORS)):
            d = haversine_km(SECTORS[i]["lat"], SECTORS[i]["lng"], SECTORS[j]["lat"], SECTORS[j]["lng"])
            assert d >= 5.0, f"{SECTORS[i]['id']} and {SECTORS[j]['id']} too close ({d:.2f} km)"
    print(f"Verified {len(SECTORS)} sectors in WA bounds and >= 5km clear of prior WA records and each other.")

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

    print(f"Step 1 Planned: {len(SECTORS)} sectors, {len(optical_tasks)} optical (z={z_opt}), {len(dem_keys)} DEM (z={z_dem}), {len(civ_keys)} CivMask (z={z_civ})")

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

    print(f"Step 1 Downloaded: optical={len(opt_paths)}, dem={len(dem_paths)}, civmask={len(civ_paths)}")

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

        # Pit/skylight dark core detection
        mn = np.min(arr, axis=2)
        mx = np.max(arr, axis=2)
        dark_mask = (mn <= 32) & (mx <= 68)
        closed = ndimage.binary_closing(dark_mask, structure=np.ones((3, 3)))
        labeled, n_comp = ndimage.label(closed)
        if n_comp == 0:
            continue

        objs = ndimage.find_objects(labeled)
        for comp_id, slc in enumerate(objs, start=1):
            if slc is None:
                continue
            ys, xs = slc
            comp_mask = (labeled[ys, xs] == comp_id)
            area_px = int(np.sum(comp_mask))
            if area_px < 16 or area_px > 12000:
                continue

            h_px = ys.stop - ys.start
            w_px = xs.stop - xs.start
            aspect = max(h_px, w_px) / max(1, min(h_px, w_px))
            if aspect > 4.5:
                continue

            cy_px = (ys.start + ys.stop) / 2.0
            cx_px = (xs.start + xs.stop) / 2.0
            if cy_px < 16 or cy_px > 240 or cx_px < 16 or cx_px > 240:
                continue

            # Strictly apply canopy_exg_annulus to reject tree-canopy shadows
            exg_mean, sunward_crown = lib_v94.canopy_exg_annulus(img_bgr, int(cx_px), int(cy_px), r_inner=6, r_outer=22)
            if exg_mean > 0.04 or sunward_crown > 0.14:
                canopy_rejected += 1
                continue

            # Local patch for track_anisotropy_penalty and raised_rim_crater_score
            py0 = max(0, int(cy_px) - 40)
            py1 = min(256, int(cy_px) + 40)
            px0 = max(0, int(cx_px) - 40)
            px1 = min(256, int(cx_px) + 40)
            patch_u8 = gray_u8[py0:py1, px0:px1]

            track_pen = lib_v94.track_anisotropy_penalty(patch_u8)
            if track_pen < 0.5:
                track_suppressed += 1

            y0 = max(0, ys.start - 14)
            y1 = min(256, ys.stop + 14)
            x0 = max(0, xs.start - 14)
            x1 = min(256, xs.stop + 14)
            ring = gray[y0:y1, x0:x1]

            core_mean = float(np.mean(gray[ys, xs][comp_mask]))
            ring_p75 = float(np.percentile(ring, 75))
            contrast = ring_p75 - core_mean
            if contrast < 28.0:
                continue

            dx14 = max(0, min(255, int(((x % dem_div) * 256 + cx_px) / dem_div)))
            dy14 = max(0, min(255, int(((y % dem_div) * 256 + cy_px) / dem_div)))

            elev = float(elev_map[dy14, dx14])
            slope = float(slope_map[dy14, dx14])
            tpi = float(tpi_map[dy14, dx14])

            # Allow negative TPI (depression/pit) or crater-like TPI
            if tpi > 0.5:
                continue

            rim_score = lib_v94.raised_rim_crater_score(tpi, patch_u8)

            lat, lng = pixel_to_latlng(x, y, cx_px, cy_px, z)
            if any(haversine_km(lat, lng, plat, plng) < 5.0 for _, plat, plng in PRIOR_WA):
                continue

            wild_km = 5.0
            if road_mask is not None and np.any(road_mask):
                ry, rx = np.where(road_mask)
                min_px = float(np.min(np.hypot(ry - dy14, rx - dx14)))
                wild_km = round(min_px * res_m_14 / 1000.0, 2)
            else:
                wild_km = round(256 * res_m_14 / 1000.0, 2)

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
        ood_z = max(0.0, (bg_mu - c["core_rgb_mean"]) / bg_sd)
        ood_rarity = min(ood_z * 6.0, 24.0)

        cv_score = (
            max(0.0, -c["tpi"]) * 2.8 +
            min(c["contrast"], 120.0) * 0.35 +
            (55.0 - min(c["core_rgb_mean"], 55.0)) * 0.8 +
            min(c["wild_km"], 3.0) * 3.5 +
            min(c["compactness"], 1.0) * 14.0 +
            min(c["rim_score"], 80.0) * 0.25 -
            max(0, c["slope_deg"] - 25.0) * 0.8
        )
        c["ood_rarity"] = round(ood_rarity, 2)
        c["score"] = round((cv_score + ood_rarity) * c["track_pen"], 2)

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
        f"Step 2 Scored: valid_optical={valid_optical}, cloud_tiles={cloud_tiles}, "
        f"canopy_rejected={canopy_rejected}, track_suppressed={track_suppressed}, "
        f"raw_hits={len(raw_candidates)}, deduped={len(deduped)}, "
        f"top12={len(top12)} across {len(set(c['sector_id'] for c in top12))} distinct sectors"
    )

    # Step 3: Fuse Sentinel-2 Cloudless (z=13) + z=18 high-zoom verification tiles for top 12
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
            f"Elev {c['elev_m']}m | Slope {c['slope_deg']}° | TPI {c['tpi']} | Wild {c['wild_km']}km | OOD {c['ood_rarity']}",
            fontsize=10, fontweight='bold'
        )

        opt_im = Image.open(c["opt_path"]).convert("RGB")
        axes[0, 0].imshow(opt_im)
        axes[0, 0].plot(c["px_x"], c["px_y"], 'r+', markersize=14, markeredgewidth=2)
        axes[0, 0].set_title(f"1. Optical z=17 (Contrast {c['contrast']}, Rim {c['rim_score']})")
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
        "candidates": top12,
    }
    with open(os.path.join(BASE_DIR, "candidates.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved candidates.json successfully.")


if __name__ == "__main__":
    main()
