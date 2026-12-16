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

BASE_DIR = "/tmp/terra_v7/b25b"
TILES_DIR = os.path.join(BASE_DIR, "tiles")
AUDITS_DIR = os.path.join(BASE_DIR, "audits")
ZOOMS_DIR = os.path.join(BASE_DIR, "zooms")
for d in [TILES_DIR, AUDITS_DIR, ZOOMS_DIR]:
    os.makedirs(d, exist_ok=True)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'
}

# Strictly keep >= 5 km clear of all prior karst/lava-tube finds:
AVOID_COORDS = [
    ("TI-B2-002", 17.2846, 54.6779),
    ("TI-B4-003", 17.3348, 54.7788),
    ("TI-B2-003", 20.7081, -89.3091),
    ("TI-B4-002", 65.0786, -16.8150),
    ("TI-B7-001", 65.1353, -16.7313),
    ("TI-B9-002", 64.8531, -17.3567),
    ("TI-B10-001", 65.0540, -16.9315),
    ("TI-B13B-001", 64.9600, -17.1888),
    ("TI-B14B-001", 64.9592, -17.3546),
    ("TI-B15B-001", 64.8018, -17.2258),
    ("TI-B22B-001", 63.9394, -21.7889),
]

# Also avoid b23b & b24b sector centers
PRIOR_SECTORS = [
    ("b23b:IS-ASK-01", 65.215, -16.615),
    ("b23b:IS-ASK-02", 65.065, -16.515),
    ("b23b:IS-VAT-01", 64.735, -16.645),
    ("b23b:IS-VAT-02", 64.055, -18.245),
    ("b23b:IS-VAT-03", 64.185, -18.715),
    ("b23b:IS-REY-03", 63.845, -22.215),
    ("b23b:IS-REY-04", 63.995, -22.145),
]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def is_avoided(lat, lng):
    return any(haversine_km(lat, lng, alat, alng) < 5.0 for _, alat, alng in AVOID_COORDS)


SECTORS = [
    # 1. Oman Dhofar / Jebel Samhan / Selma Plateau (17.0-21.0 N, 54.0-59.2 E) - 7 sectors
    {"id": "OM-DHO-01", "region": "Oman (Dhofar/Jebel Samhan/Selma Plateau)", "name": "Dhofar Jebel Qamar East Karst Escarpment", "lat": 17.055, "lng": 54.085},
    {"id": "OM-DHO-02", "region": "Oman (Dhofar/Jebel Samhan/Selma Plateau)", "name": "Dhofar Jebel Qara North Limestone Plateau", "lat": 17.185, "lng": 54.455},
    {"id": "OM-SAM-01", "region": "Oman (Dhofar/Jebel Samhan/Selma Plateau)", "name": "Jebel Samhan North Karst Rim", "lat": 17.445, "lng": 54.925},
    {"id": "OM-SAM-02", "region": "Oman (Dhofar/Jebel Samhan/Selma Plateau)", "name": "Jebel Samhan East Hasik Plateau", "lat": 17.465, "lng": 55.185},
    {"id": "OM-SHU-01", "region": "Oman (Dhofar/Jebel Samhan/Selma Plateau)", "name": "Wadi Shuwaymiyah Limestone Karst", "lat": 17.925, "lng": 55.585},
    {"id": "OM-JID-01", "region": "Oman (Dhofar/Jebel Samhan/Selma Plateau)", "name": "Jiddat al Harasis South Karst Margin", "lat": 19.655, "lng": 56.455},
    {"id": "OM-HUQ-01", "region": "Oman (Dhofar/Jebel Samhan/Selma Plateau)", "name": "Huqf Anticline Limestone Sinkhole Zone", "lat": 20.155, "lng": 57.625},

    # 2. Yucatán Karst Margin (20.2-21.2 N, -90.0 to -88.2 W) - 7 sectors
    {"id": "MX-YUC-01", "region": "Yucatan Karst Margin", "name": "Yucatan Maxcanu West Karst Margin", "lat": 20.585, "lng": -89.945},
    {"id": "MX-YUC-02", "region": "Yucatan Karst Margin", "name": "Yucatan Ticul Puuc Karst Escarpment", "lat": 20.365, "lng": -89.545},
    {"id": "MX-YUC-03", "region": "Yucatan Karst Margin", "name": "Yucatan Homun East Cenote Margin", "lat": 20.735, "lng": -89.185},
    {"id": "MX-YUC-04", "region": "Yucatan Karst Margin", "name": "Yucatan Izamal North Limestone Plain", "lat": 20.965, "lng": -89.015},
    {"id": "MX-YUC-05", "region": "Yucatan Karst Margin", "name": "Yucatan Sotuta Central Karst Belt", "lat": 20.545, "lng": -88.955},
    {"id": "MX-YUC-06", "region": "Yucatan Karst Margin", "name": "Yucatan Dzilam South Karst Scrub", "lat": 21.125, "lng": -88.785},
    {"id": "MX-YUC-07", "region": "Yucatan Karst Margin", "name": "Yucatan Valladolid West Karst Plateau", "lat": 20.685, "lng": -88.345},

    # 3. Iceland Krafla / Askja / Reykjanes unsearched margins - 6 sectors
    {"id": "IS-KRA-01", "region": "Iceland (Krafla/Askja/Reykjanes)", "name": "Krafla Gjastykki North Basalt Rift", "lat": 65.765, "lng": -16.795},
    {"id": "IS-KRA-02", "region": "Iceland (Krafla/Askja/Reykjanes)", "name": "Krafla Dimmuborgir South Lava Margin", "lat": 65.585, "lng": -16.865},
    {"id": "IS-KRA-03", "region": "Iceland (Krafla/Askja/Reykjanes)", "name": "Krafla Burfellshraun East Basalt Flow", "lat": 65.615, "lng": -16.645},
    {"id": "IS-ASK-03", "region": "Iceland (Krafla/Askja/Reykjanes)", "name": "Askja Dyngjufjoll North Lava Margin", "lat": 65.255, "lng": -17.125},
    {"id": "IS-REY-05", "region": "Iceland (Krafla/Askja/Reykjanes)", "name": "Reykjanes Eldvorp West Basalt Field", "lat": 63.855, "lng": -22.525},
    {"id": "IS-REY-06", "region": "Iceland (Krafla/Askja/Reykjanes)", "name": "Reykjanes Krysuvik East Lava Margin", "lat": 63.915, "lng": -21.955},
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
