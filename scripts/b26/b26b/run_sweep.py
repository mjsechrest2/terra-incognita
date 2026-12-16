import os
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageDraw
import requests
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = "/tmp/terra_v7/b26b"
TILES_DIR = os.path.join(BASE_DIR, "tiles")
AUDITS_DIR = os.path.join(BASE_DIR, "audits")
ZOOMS_DIR = os.path.join(BASE_DIR, "zooms")
for d in [TILES_DIR, AUDITS_DIR, ZOOMS_DIR]:
    os.makedirs(d, exist_ok=True)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'
}

# Strictly keep >= 5 km clear of all prior finds:
AVOID_COORDS = [
    ("TI-B19B-001", 43.0311, -113.3866),
    ("TI-B21B-001", 42.9719, -113.2266),
    ("TI-B23B-001", 42.7886, -113.2130),
    ("TI-B22B-001", 63.9394, -21.7889),
    ("TI-B17E-001", 19.2099, -155.7350),
    ("TI-B17E-002", 19.6000, -155.4370),
    ("TI-B18B-001", 19.7365, -155.9438),
    ("TI-B18B-006", 19.5292, -155.3389),
    ("TI-B18B-008", 19.6497, -155.9038),
    # Askja B4/B7/B9/B10/B13B/B14B/B15B
    ("TI-B4-002", 65.0786, -16.8150),
    ("TI-B7-001", 65.1353, -16.7313),
    ("TI-B9-002", 64.8531, -17.3567),
    ("TI-B10-001", 65.0540, -16.9315),
    ("TI-B13B-001", 64.9600, -17.1888),
    ("TI-B14B-001", 64.9592, -17.3546),
    ("TI-B15B-001", 64.8018, -17.2258),
]

# Askja box: 64.80-65.14, -17.36 to -16.73 (keep >= 5km clear of box)
ASKJA_BOX = (64.80, 65.14, -17.36, -16.73)

# Prior sectors from b23b, b24b, b25b
PRIOR_SECTORS = [
    # b23b
    ("b23b:HI-MLO-01", 19.16, -155.64),
    ("b23b:HI-MLO-02", 19.295, -155.575),
    ("b23b:HI-MLO-03", 19.635, -155.31),
    ("b23b:HI-KIL-01", 19.335, -155.415),
    ("b23b:HI-KIL-02", 19.372, -155.145),
    ("b23b:HI-HUA-01", 19.775, -155.865),
    ("b23b:HI-HUA-02", 19.765, -155.785),
    ("b23b:IS-ASK-01", 65.215, -16.615),
    ("b23b:IS-ASK-02", 65.065, -16.515),
    ("b23b:IS-VAT-01", 64.735, -16.645),
    ("b23b:IS-VAT-02", 64.055, -18.245),
    ("b23b:IS-VAT-03", 64.185, -18.715),
    ("b23b:IS-REY-03", 63.845, -22.215),
    ("b23b:IS-REY-04", 63.995, -22.145),
    ("b23b:ID-SRP-01", 42.785, -113.215),
    ("b23b:ID-SRP-02", 42.815, -113.585),
    ("b23b:ID-SRP-03", 42.965, -114.235),
    ("b23b:ID-SRP-04", 42.885, -114.125),
    ("b23b:ID-SRP-05", 42.875, -114.435),
    ("b23b:ID-SRP-06", 43.185, -115.855),
    # b25b Iceland
    ("b25b:IS-KRA-01", 65.765, -16.795),
    ("b25b:IS-KRA-02", 65.585, -16.865),
    ("b25b:IS-KRA-03", 65.615, -16.645),
    ("b25b:IS-ASK-03", 65.255, -17.125),
    ("b25b:IS-REY-05", 63.855, -22.525),
    ("b25b:IS-REY-06", 63.915, -21.955),
]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def dist_to_askja_box_km(lat, lng):
    min_lat, max_lat, min_lng, max_lng = ASKJA_BOX
    clat = min(max(lat, min_lat), max_lat)
    clng = min(max(lng, min_lng), max_lng)
    return haversine_km(lat, lng, clat, clng)


def is_avoided(lat, lng):
    if any(haversine_km(lat, lng, alat, alng) < 5.0 for _, alat, alng in AVOID_COORDS):
        return True
    if dist_to_askja_box_km(lat, lng) < 5.0:
        return True
    return False


SECTORS = [
    # 1. Idaho Snake River Plain (Hell's Half Acre / Cerro Grande / Craters of the Moon bare-lava margins, 42.5-43.6 N, -113.8 to -112.1 W)
    {"id": "ID-HHA-01", "region": "Idaho Snake River Plain", "name": "Hells Half Acre North Basalt Margin", "lat": 43.445, "lng": -112.415},
    {"id": "ID-HHA-02", "region": "Idaho Snake River Plain", "name": "Hells Half Acre South Flow Rim", "lat": 43.325, "lng": -112.345},
    {"id": "ID-CER-01", "region": "Idaho Snake River Plain", "name": "Cerro Grande Basalt Shield East", "lat": 43.455, "lng": -112.745},
    {"id": "ID-CER-02", "region": "Idaho Snake River Plain", "name": "Cerro Grande South Pahoehoe Margin", "lat": 43.365, "lng": -112.785},
    {"id": "ID-COT-01", "region": "Idaho Snake River Plain", "name": "Craters of the Moon Trench Mortar Flow", "lat": 43.385, "lng": -113.525},
    {"id": "ID-COT-02", "region": "Idaho Snake River Plain", "name": "Craters of the Moon Kings Bowl North Rift", "lat": 43.135, "lng": -113.245},
    {"id": "ID-WAP-01", "region": "Idaho Snake River Plain", "name": "Wapi Lava Field North Basalt Margin", "lat": 42.915, "lng": -113.145},

    # 2. Hawaii (Mauna Loa / Hualalai bare high-altitude lava flanks above tree line)
    {"id": "HI-MLO-04", "region": "Hawaii (Mauna Loa/Hualalai High-Altitude)", "name": "Mauna Loa Southwest Rift Upper Flow", "lat": 19.345, "lng": -155.665},
    {"id": "HI-MLO-05", "region": "Hawaii (Mauna Loa/Hualalai High-Altitude)", "name": "Mauna Loa North Flank 1859 Lava Margin", "lat": 19.685, "lng": -155.625},
    {"id": "HI-MLO-06", "region": "Hawaii (Mauna Loa/Hualalai High-Altitude)", "name": "Mauna Loa Northwest Saddle Bare Flow", "lat": 19.645, "lng": -155.545},
    {"id": "HI-MLO-07", "region": "Hawaii (Mauna Loa/Hualalai High-Altitude)", "name": "Mauna Loa East Flank 1984 Flow Margin", "lat": 19.525, "lng": -155.445},
    {"id": "HI-MLO-08", "region": "Hawaii (Mauna Loa/Hualalai High-Altitude)", "name": "Mauna Loa South Summit Caldera Margin", "lat": 19.415, "lng": -155.615},
    {"id": "HI-HUA-03", "region": "Hawaii (Mauna Loa/Hualalai High-Altitude)", "name": "Hualalai Summit West Rift Zone", "lat": 19.695, "lng": -155.845},
    {"id": "HI-HUA-04", "region": "Hawaii (Mauna Loa/Hualalai High-Altitude)", "name": "Hualalai Southeast Puu Laalaau Flank", "lat": 19.645, "lng": -155.805},

    # 3. Iceland (Vatnajokull / Askja / Reykjanes unsearched bare-lava margins)
    {"id": "IS-VAT-04", "region": "Iceland (Vatnajokull/Askja/Reykjanes)", "name": "Vatnajokull Holuhraun East Lava Margin", "lat": 64.865, "lng": -16.585},
    {"id": "IS-VAT-05", "region": "Iceland (Vatnajokull/Askja/Reykjanes)", "name": "Vatnajokull Dyngjuhals West Basalt Field", "lat": 64.725, "lng": -17.465},
    {"id": "IS-VAT-06", "region": "Iceland (Vatnajokull/Askja/Reykjanes)", "name": "Vatnajokull Vonarskard North Lava Margin", "lat": 64.715, "lng": -17.785},
    {"id": "IS-ASK-04", "region": "Iceland (Vatnajokull/Askja/Reykjanes)", "name": "Askja Frambruni South Basalt Plain", "lat": 65.245, "lng": -17.345},
    {"id": "IS-ASK-05", "region": "Iceland (Vatnajokull/Askja/Reykjanes)", "name": "Askja Herdubreidarlindir East Lava", "lat": 65.185, "lng": -16.285},
    {"id": "IS-REY-07", "region": "Iceland (Vatnajokull/Askja/Reykjanes)", "name": "Reykjanes Fagradalsfjall North Basalt Margin", "lat": 63.925, "lng": -22.265},
]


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


def is_cloud_tile_hsv(arr):
    """HSV White-Cloud Gate: rejects tiles with >35% low-saturation, high-value white pixels."""
    rgb = arr.astype(np.float32) / 255.0
    mx = np.max(rgb, axis=2)
    mn = np.min(rgb, axis=2)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    v = mx
    white_cloud = (v > 0.82) & (s < 0.16)
    return float(np.mean(white_cloud)) > 0.35


def decode_terrarium(img_path):
    arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    return (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0


def main():
    for sec in SECTORS:
        assert not is_avoided(sec["lat"], sec["lng"]), f"Sector {sec['id']} violates 5km exclusion!"
        for pid, plat, plng in PRIOR_SECTORS:
            d = haversine_km(sec["lat"], sec["lng"], plat, plng)
            assert d >= 5.0, f"Sector {sec['id']} too close ({d:.2f} km) to {pid}!"
    print("All 20 sectors verified >= 5 km clear of all prior finds, Askja box, and prior sectors.")

    z_opt = 17
    z_dem = 14
    z_civ = 14
    z_s2 = 13

    dem_div = 2 ** (z_opt - z_dem)  # 8
    s2_div = 2 ** (z_opt - z_s2)    # 16

    optical_tasks = []
    dem_keys = set()
    civ_keys = set()
    s2_keys = set()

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
                s2_keys.add((z_s2, tx // s2_div, ty // s2_div))
        sector_meta[sec["id"]] = {**sec, "cx": cx, "cy": cy, "tiles": tiles}

    print(f"Planned: {len(SECTORS)} sectors, {len(optical_tasks)} optical (z={z_opt}), {len(dem_keys)} DEM, {len(civ_keys)} CivMask, {len(s2_keys)} S2")

    opt_paths = {}
    dem_paths = {}
    civ_paths = {}
    s2_paths = {}

    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {}
        for sid, z, x, y in optical_tasks:
            futs[ex.submit(fetch_tile, "optical", z, x, y)] = ("optical", (sid, z, x, y))
        for z, x, y in dem_keys:
            futs[ex.submit(fetch_tile, "dem", z, x, y)] = ("dem", (z, x, y))
        for z, x, y in civ_keys:
            futs[ex.submit(fetch_tile, "civmask", z, x, y)] = ("civmask", (z, x, y))
        for z, x, y in s2_keys:
            futs[ex.submit(fetch_tile, "s2", z, x, y)] = ("s2", (z, x, y))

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
                elif kind == "s2":
                    s2_paths[key] = fpath

    print(f"Downloaded: optical={len(opt_paths)}, dem={len(dem_paths)}, civ={len(civ_paths)}, s2={len(s2_paths)}")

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
    sector_bg_means = {s["id"]: [] for s in SECTORS}
    sector_bg_stds = {s["id"]: [] for s in SECTORS}
    raw_candidates = []

    for (sid, z, x, y), fpath in opt_paths.items():
        arr = np.array(Image.open(fpath).convert("RGB"))
        if is_cloud_tile_hsv(arr):
            cloud_tiles += 1
            continue
        valid_optical += 1

        gray = np.mean(arr, axis=2)
        sector_bg_means[sid].append(float(np.mean(gray)))
        sector_bg_stds[sid].append(float(np.std(gray)))

        mn = np.min(arr, axis=2)
        mx = np.max(arr, axis=2)
        dark_mask = (mn <= 2) & (mx <= 22)
        closed = ndimage.binary_closing(dark_mask, structure=np.ones((3, 3)))
        labeled, n_comp = ndimage.label(closed)
        if n_comp == 0:
            continue

        dem_key = (z_dem, x // dem_div, y // dem_div)
        if dem_key not in dem_cache:
            continue
        elev_map, slope_map, tpi_map, res_m_14 = dem_cache[dem_key]

        lat_tile, _ = num2deg(x + 0.5, y + 0.5, z)
        res_m_opt = 156543.03 * math.cos(math.radians(lat_tile)) / (2 ** z)

        civ_key = (z_civ, x // dem_div, y // dem_div)
        road_mask = civ_cache.get(civ_key, None)

        s2_key = (z_s2, x // s2_div, y // s2_div)
        s2_path = s2_paths.get(s2_key, None)
        s2_arr = np.array(Image.open(s2_path).convert("RGB")) if s2_path else None

        objs = ndimage.find_objects(labeled)
        for comp_id, slc in enumerate(objs, start=1):
            if slc is None:
                continue
            ys, xs = slc
            comp_mask = (labeled[ys, xs] == comp_id)
            area_px = int(np.sum(comp_mask))
            if area_px < 28 or area_px > 12000:
                continue

            h_px = ys.stop - ys.start
            w_px = xs.stop - xs.start
            aspect = max(h_px, w_px) / max(1, min(h_px, w_px))
            if aspect > 5.0:
                continue

            cy_px = (ys.start + ys.stop) / 2.0
            cx_px = (xs.start + xs.stop) / 2.0
            if cy_px < 10 or cy_px > 246 or cx_px < 10 or cx_px > 246:
                continue

            y0 = max(0, ys.start - 14)
            y1 = min(256, ys.stop + 14)
            x0 = max(0, xs.start - 14)
            x1 = min(256, xs.stop + 14)
            ring = gray[y0:y1, x0:x1]
            core_mean = float(np.mean(gray[ys, xs][comp_mask]))
            ring_p75 = float(np.percentile(ring, 75))
            contrast = ring_p75 - core_mean
            if contrast < 35.0:
                continue

            dx14 = max(0, min(255, int(((x % dem_div) * 256 + cx_px) / dem_div)))
            dy14 = max(0, min(255, int(((y % dem_div) * 256 + cy_px) / dem_div)))

            elev = float(elev_map[dy14, dx14])
            slope = float(slope_map[dy14, dx14])
            tpi = float(tpi_map[dy14, dx14])

            if tpi >= -0.3:
                continue

            lat, lng = pixel_to_latlng(x, y, cx_px, cy_px, z)
            if is_avoided(lat, lng):
                continue

            wild_km = 5.0
            if road_mask is not None and np.any(road_mask):
                ry, rx = np.where(road_mask)
                min_px = float(np.min(np.hypot(ry - dy14, rx - dx14)))
                wild_km = round(min_px * res_m_14 / 1000.0, 2)
            else:
                wild_km = round(256 * res_m_14 / 1000.0, 2)

            s2_val = -1.0
            if s2_arr is not None:
                sx13 = max(0, min(255, int(((x % s2_div) * 256 + cx_px) / s2_div)))
                sy13 = max(0, min(255, int(((y % s2_div) * 256 + cy_px) / s2_div)))
                s2_val = float(np.mean(s2_arr[sy13, sx13]))

            width_m = round(w_px * res_m_opt, 1)
            height_m = round(h_px * res_m_opt, 1)
            compactness = (4 * math.pi * area_px) / ((2 * (w_px + h_px)) ** 2 + 1e-6) * 4.0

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
                "elev_m": round(elev, 1),
                "slope_deg": round(slope, 1),
                "tpi": round(tpi, 2),
                "wild_km": wild_km,
                "s2_mean": round(s2_val, 1),
                "opt_path": fpath,
                "dem_key": list(dem_key),
                "civ_key": list(civ_key),
                "s2_key": list(s2_key),
            })

    for c in raw_candidates:
        sid = c["sector_id"]
        bg_mu = float(np.mean(sector_bg_means[sid])) if sector_bg_means[sid] else 110.0
        bg_sd = max(12.0, float(np.mean(sector_bg_stds[sid])) if sector_bg_stds[sid] else 25.0)
        ood_z = max(0.0, (bg_mu - c["core_rgb_mean"]) / bg_sd)
        ood_rarity = min(ood_z * 6.0, 24.0)

        cv_score = (
            min(abs(c["tpi"]), 15.0) * 2.8 +
            min(c["contrast"], 120.0) * 0.35 +
            (22.0 - min(c["core_rgb_mean"], 22.0)) * 1.3 +
            min(c["wild_km"], 3.0) * 4.0 +
            min(c["compactness"], 1.0) * 16.0 -
            max(0, c["slope_deg"] - 25.0) * 0.8
        )
        c["ood_rarity"] = round(ood_rarity, 2)
        c["score"] = round(cv_score + ood_rarity, 2)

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

    print(f"Valid optical={valid_optical}, cloud_tiles={cloud_tiles}, raw_hits={len(raw_candidates)}, deduped={len(deduped)}, selected_top={len(top12)} across {len(set(c['sector_id'] for c in top12))} distinct sectors")

    zoom_count = 0
    for idx, c in enumerate(top12, start=1):
        cid = f"CAND-{idx:02d}"
        c["cand_id"] = cid

        z18_x, z18_y = deg2num(c["lat"], c["lng"], 18)
        z18_path, _ = fetch_tile("zoom", 18, z18_x, z18_y)

        if z18_path:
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
        axes[0, 0].set_title(f"1. Optical z=17 (Contrast {c['contrast']}, Core {c['core_rgb_mean']})")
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

        sk = tuple(c["s2_key"])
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
        "candidates": top12,
    }
    with open(os.path.join(BASE_DIR, "candidates.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved candidates.json successfully.")


if __name__ == "__main__":
    main()
