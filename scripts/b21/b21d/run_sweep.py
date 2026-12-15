#!/usr/bin/env python3
"""
Terra Incognita Scout 21D — Nullarbor Plain & Western Australian / Pilbara Karst & Desert Frontiers
Autonomous 20-sector orbital satellite reconnaissance sweep (Batch 21D)
"""
import os
import json
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import requests

BASE_DIR = Path("/tmp/terra_v7/b21d")
TILES_OPT = BASE_DIR / "tiles" / "opt"
TILES_DEM = BASE_DIR / "tiles" / "dem"
TILES_CIV = BASE_DIR / "tiles" / "civ"
TILES_S2 = BASE_DIR / "tiles" / "s2"
AUDITS_DIR = BASE_DIR / "audits"
ZOOMS_DIR = BASE_DIR / "zooms"

for d in [TILES_OPT, TILES_DEM, TILES_CIV, TILES_S2, AUDITS_DIR, ZOOMS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
}

# Strictly avoid TI-B6-001 (-31.5325, 128.8680) and TI-B8-002 (-31.8146, 126.1038)
AVOID_COORDS = [
    ("TI-B6-001", -31.5325, 128.8680),
    ("TI-B8-002", -31.8146, 126.1038),
]

# 20 distinct frontier sectors:
# 12 sectors in Nullarbor Plain (lat -31.70 to -30.50, lng 125.00 to 130.50)
# 4 sectors in Pilbara Karst / Hamersley & Chichester Margins
# 4 sectors in Gibson Desert Laterite / Sandstone Breakaways
SECTORS = [
    # Nullarbor Plain Western & Central Karst Belt (12 sectors)
    {"id": "AU-NUL-01", "region": "Nullarbor Western Karst Plain", "lat": -31.4200, "lon": 125.2500},
    {"id": "AU-NUL-02", "region": "Nullarbor Caiguna North Karst", "lat": -31.5500, "lon": 125.7200},
    {"id": "AU-NUL-03", "region": "Nullarbor Arubiddy North Plain", "lat": -31.3200, "lon": 126.1800},
    {"id": "AU-NUL-04", "region": "Nullarbor Central Dolines", "lat": -31.1800, "lon": 126.8500},
    {"id": "AU-NUL-05", "region": "Nullarbor Forrest South Karst", "lat": -31.2600, "lon": 127.4500},
    {"id": "AU-NUL-06", "region": "Nullarbor Mundrabilla North", "lat": -31.3800, "lon": 127.9500},
    {"id": "AU-NUL-07", "region": "Nullarbor Deakin South Plain", "lat": -31.1500, "lon": 128.4200},
    {"id": "AU-NUL-08", "region": "Nullarbor Eucla North Karst", "lat": -31.2200, "lon": 129.1800},
    {"id": "AU-NUL-09", "region": "Nullarbor Border Plateau", "lat": -31.3500, "lon": 129.6500},
    {"id": "AU-NUL-10", "region": "Nullarbor SA Eastern Karst", "lat": -31.1200, "lon": 130.2200},
    {"id": "AU-NUL-11", "region": "Nullarbor Northern Bunda Margin", "lat": -30.6200, "lon": 127.2500},
    {"id": "AU-NUL-12", "region": "Nullarbor Cook North Karst", "lat": -30.5800, "lon": 129.8500},

    # Pilbara Karst & Gorge Frontiers (4 sectors)
    {"id": "AU-PIL-01", "region": "Pilbara Hamersley Karst Plateau", "lat": -22.5800, "lon": 118.4200},
    {"id": "AU-PIL-02", "region": "Pilbara Chichester Range Margin", "lat": -21.9200, "lon": 119.3500},
    {"id": "AU-PIL-03", "region": "Pilbara Oakover River Karst", "lat": -21.4500, "lon": 120.8500},
    {"id": "AU-PIL-04", "region": "Pilbara Rudall River Desert Margin", "lat": -22.6500, "lon": 122.1500},

    # Gibson Desert Breakaways & Karst Margins (4 sectors)
    {"id": "AU-GIB-01", "region": "Gibson Desert Western Breakaways", "lat": -24.6500, "lon": 124.8500},
    {"id": "AU-GIB-02", "region": "Gibson Desert Young Range Margin", "lat": -25.1200, "lon": 125.4500},
    {"id": "AU-GIB-03", "region": "Gibson Desert Alfred & Marie Range", "lat": -24.7800, "lon": 126.1200},
    {"id": "AU-GIB-04", "region": "Gibson Desert Eastern Laterite", "lat": -24.3500, "lon": 126.9500},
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

def tile_center_latlon(xtile, ytile, zoom):
    lat1, lon1 = num2deg(xtile, ytile, zoom)
    lat2, lon2 = num2deg(xtile + 1, ytile + 1, zoom)
    return (lat1 + lat2) / 2.0, (lon1 + lon2) / 2.0

def fetch_url(url, out_path, timeout=15):
    if out_path.exists() and out_path.stat().st_size > 200:
        return True
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 200:
                out_path.write_bytes(r.content)
                return True
        except Exception:
            pass
        time.sleep(0.3 * (attempt + 1))
    return False

def is_cloud_or_blank_hsv(pil_img):
    """HSV White-Cloud Gate + uniform/blank tile filter."""
    rgb = np.array(pil_img.convert("RGB"))
    if rgb.std() < 3.5:
        return True
    hsv = np.array(pil_img.convert("HSV"))
    # H: 0-255, S: 0-255, V: 0-255
    # White cloud: low saturation (S < 38) and high value (V > 225)
    white_cloud_frac = float(np.mean((hsv[:, :, 1] < 38) & (hsv[:, :, 2] > 225)))
    if white_cloud_frac > 0.35:
        return True
    return False

def download_all_tiles():
    opt_tasks = []
    dem_coords = set()
    civ_coords = set()
    s2_coords = set()

    for sec in SECTORS:
        cx, cy = deg2num(sec["lat"], sec["lon"], 17)
        sec["cx17"] = cx
        sec["cy17"] = cy
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                tx, ty = cx + dx, cy + dy
                url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/17/{ty}/{tx}"
                out = TILES_OPT / f"{sec['id']}_17_{tx}_{ty}.jpg"
                opt_tasks.append((sec["id"], tx, ty, url, out))

                x14, y14 = tx // 8, ty // 8
                for ddx in (-1, 0, 1):
                    for ddy in (-1, 0, 1):
                        dem_coords.add((x14 + ddx, y14 + ddy))
                        civ_coords.add((x14 + ddx, y14 + ddy))

                x13, y13 = tx // 16, ty // 16
                s2_coords.add((x13, y13))

    print(f"Downloading {len(opt_tasks)} optical z=17 tiles...")
    opt_ok = 0
    cloud_cnt = 0
    valid_opt = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {ex.submit(fetch_url, t[3], t[4]): t for t in opt_tasks}
        for fut in as_completed(futs):
            sec_id, tx, ty, url, out = futs[fut]
            if fut.result():
                try:
                    im = Image.open(out)
                    if is_cloud_or_blank_hsv(im):
                        cloud_cnt += 1
                        out.unlink(missing_ok=True)
                    else:
                        opt_ok += 1
                        valid_opt.append((sec_id, tx, ty, out))
                except Exception:
                    out.unlink(missing_ok=True)

    print(f"Optical: {opt_ok} valid, {cloud_cnt} cloud/blank filtered.")

    print(f"Downloading {len(dem_coords)} DEM z=14 tiles...")
    dem_ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {
            ex.submit(
                fetch_url,
                f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/14/{x}/{y}.png",
                TILES_DEM / f"14_{x}_{y}.png"
            ): (x, y) for x, y in dem_coords
        }
        for fut in as_completed(futs):
            if fut.result():
                dem_ok += 1

    print(f"Downloading {len(civ_coords)} CivMask z=14 tiles...")
    civ_ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {
            ex.submit(
                fetch_url,
                f"https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/14/{y}/{x}",
                TILES_CIV / f"14_{x}_{y}.png"
            ): (x, y) for x, y in civ_coords
        }
        for fut in as_completed(futs):
            if fut.result():
                civ_ok += 1

    print(f"Downloading {len(s2_coords)} Sentinel-2 z=13 tiles...")
    s2_ok = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {
            ex.submit(
                fetch_url,
                f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/g/13/{y}/{x}.jpg",
                TILES_S2 / f"13_{x}_{y}.jpg"
            ): (x, y) for x, y in s2_coords
        }
        for fut in as_completed(futs):
            if fut.result():
                s2_ok += 1

    tile_counts = {
        "optical": opt_ok,
        "clouds": cloud_cnt,
        "dem": dem_ok,
        "civmask": civ_ok,
        "s2": s2_ok,
        "total_fused": opt_ok + dem_ok + civ_ok + s2_ok
    }
    print("Tile counts:", tile_counts)
    return valid_opt, tile_counts

def get_dem_metrics(lat, lon):
    x14, y14 = deg2num(lat, lon, 14)
    p = TILES_DEM / f"14_{x14}_{y14}.png"
    if not p.exists():
        return 150.0, 1.5, 0.0
    arr = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
    elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
    n = 2.0 ** 14
    fx = ((lon + 180.0) / 360.0 * n) - x14
    lat_rad = math.radians(lat)
    fy = ((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n) - y14
    px = int(np.clip(fx * 256, 4, 251))
    py = int(np.clip(fy * 256, 4, 251))
    e_center = float(elev[py, px])
    res_m = (40075016.686 * math.cos(lat_rad)) / (256.0 * n)
    gy, gx = np.gradient(elev, res_m)
    slope_deg = float(np.degrees(np.arctan(np.hypot(gx[py, px], gy[py, px]))))
    y0, y1 = max(0, py - 16), min(256, py + 17)
    x0, x1 = max(0, px - 16), min(256, px + 17)
    tpi = float(e_center - np.mean(elev[y0:y1, x0:x1]))
    return round(e_center, 1), round(slope_deg, 1), round(tpi, 2)

def get_wild_km(lat, lon):
    x14, y14 = deg2num(lat, lon, 14)
    min_dist_km = 5.0
    road_hits = 0
    n = 2.0 ** 14
    lat_rad = math.radians(lat)
    res_m = (40075016.686 * math.cos(lat_rad)) / (256.0 * n)
    cx_global = ((lon + 180.0) / 360.0 * n) * 256.0
    cy_global = ((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n) * 256.0

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            p = TILES_CIV / f"14_{x14+dx}_{y14+dy}.png"
            if not p.exists():
                continue
            arr = np.array(Image.open(p).convert("RGBA"))
            mask = arr[:, :, 3] > 20
            if np.any(mask):
                ys, xs = np.where(mask)
                road_hits += len(ys)
                gx = (x14 + dx) * 256.0 + xs
                gy = (y14 + dy) * 256.0 + ys
                dists_km = np.hypot(gx - cx_global, gy - cy_global) * res_m / 1000.0
                dmin = float(np.min(dists_km))
                if dmin < min_dist_km:
                    min_dist_km = dmin
    if road_hits == 0:
        return 5.0, ">5.0 km (0 CivMask roads in 3x3 z=14 grid)"
    return round(min_dist_km, 2), f"{round(min_dist_km, 2)} km to nearest CivMask road"

def extract_tile_features(sec_id, tx, ty, path):
    """Multi-channel CV feature extraction + local anomaly metrics for OOD-Rarity."""
    im = Image.open(path)
    arr = np.array(im.convert("RGB"), dtype=np.float32)
    hsv = np.array(im.convert("HSV"), dtype=np.float32)

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sat = hsv[:, :, 1]
    red_blue = arr[:, :, 0] - arr[:, :, 2]

    # Multi-channel DoG (luminance + red-blue mineral contrast)
    dog_gray = ndimage.gaussian_filter(gray, 1.2) - ndimage.gaussian_filter(gray, 8.0)
    dog_rb = ndimage.gaussian_filter(red_blue, 1.2) - ndimage.gaussian_filter(red_blue, 8.0)

    pos_mask = dog_gray > (np.std(dog_gray) * 2.3 + 4.5)
    neg_mask = (-dog_gray) > (np.std(dog_gray) * 2.3 + 4.5)  # Dark shadow / doline / cave pit
    rb_mask = np.abs(dog_rb) > (np.std(dog_rb) * 2.5 + 3.0)
    comb = ndimage.binary_opening(pos_mask | neg_mask | rb_mask, iterations=1)

    lbl, ncomp = ndimage.label(comb)
    if ncomp < 2 or ncomp > 190:
        return None

    lat, lon = tile_center_latlon(tx, ty, 17)
    # Strictly avoid TI-B6-001 and TI-B8-002
    for name, alat, alon in AVOID_COORDS:
        if math.hypot(lat - alat, lon - alon) < 0.08:
            return None

    elev, slope, tpi = get_dem_metrics(lat, lon)
    if slope > 16.0:
        return None

    wild_km, wild_note = get_wild_km(lat, lon)
    if wild_km < 0.8:
        return None

    objs = ndimage.find_objects(lbl)
    cairn_pts = []
    enclosure_score = 0.0
    doline_score = 0.0
    best_pt = (128, 128)
    best_area = 0

    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        sub = (lbl[sl] == i)
        area = int(np.sum(sub))
        h, w = sub.shape
        # Dark pit / doline check
        neg_frac = float(np.mean(neg_mask[sl][sub]))
        if 8 <= area <= 50 and max(h, w) <= 15:
            cy_loc = (sl[0].start + sl[0].stop) / 2.0
            cx_loc = (sl[1].start + sl[1].stop) / 2.0
            cairn_pts.append((cx_loc, cy_loc, area))
        elif 50 < area <= 2200 and min(h, w) >= 8 and max(h, w) <= 150:
            bbox_area = h * w
            fill = area / float(bbox_area)
            if 0.14 <= fill <= 0.78:
                sc = math.sqrt(area) * 2.5
                if neg_frac > 0.55:
                    doline_score += sc * 1.25
                else:
                    enclosure_score += sc
                if area > best_area:
                    best_area = area
                    best_pt = (int((sl[1].start + sl[1].stop) / 2.0), int((sl[0].start + sl[0].stop) / 2.0))

    align_score = 0.0
    if len(cairn_pts) >= 4:
        pts = np.array([(p[0], p[1]) for p in cairn_pts])
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        near_pairs = np.sum((dists > 6) & (dists < 45)) / 2.0
        align_score = near_pairs * 4.2
        if best_area == 0:
            counts = np.sum(dists < 45, axis=1)
            idx = int(np.argmax(counts))
            best_pt = (int(pts[idx, 0]), int(pts[idx, 1]))

    green_excess = float(np.mean(arr[:, :, 1] - 0.5 * (arr[:, :, 0] + arr[:, :, 2])))
    if green_excess > 7.0:
        return None

    cv_base = enclosure_score + doline_score + align_score + min(len(cairn_pts), 20) * 1.1
    if cv_base < 18.0:
        return None

    # Feature vector for OOD-Rarity scoring within sector
    feat_vec = np.array([
        float(np.std(dog_gray)),
        float(np.std(dog_rb)),
        float(np.mean(sat)),
        float(np.percentile(gray, 5) - np.mean(gray)),  # dark pit depth
        float(ncomp)
    ], dtype=np.float32)

    n = 2.0 ** 17
    lon_pt = (tx + best_pt[0] / 256.0) / n * 360.0 - 180.0
    lat_pt = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + best_pt[1] / 256.0) / n))))

    return {
        "sector_id": sec_id,
        "tx": tx,
        "ty": ty,
        "px": best_pt[0],
        "py": best_pt[1],
        "lat": round(lat_pt, 6),
        "lng": round(lon_pt, 6),
        "elevation_m": elev,
        "slope_deg": slope,
        "tpi_m": tpi,
        "wild_km": wild_km,
        "wild_note": wild_note,
        "cv_base": round(cv_base, 2),
        "n_cairns": len(cairn_pts),
        "enclosure_score": round(enclosure_score, 1),
        "doline_score": round(doline_score, 1),
        "align_score": round(align_score, 1),
        "feat_vec": feat_vec,
        "opt_path": str(path)
    }

def score_all_with_ood(valid_opt):
    raw = []
    for sec_id, tx, ty, out in valid_opt:
        r = extract_tile_features(sec_id, tx, ty, out)
        if r is not None:
            raw.append(r)

    if not raw:
        return []

    # Compute per-sector OOD-Rarity (z-score distance from sector median feature vector)
    by_sec = {}
    for r in raw:
        by_sec.setdefault(r["sector_id"], []).append(r)

    scored = []
    for sec_id, items in by_sec.items():
        vecs = np.stack([x["feat_vec"] for x in items], axis=0)
        med = np.median(vecs, axis=0)
        mad = np.median(np.abs(vecs - med), axis=0) + 1e-3
        for x in items:
            z_dist = float(np.sqrt(np.mean(((x["feat_vec"] - med) / mad) ** 2)))
            ood_mult = min(1.8, 1.0 + 0.15 * z_dist)
            cv_score = x["cv_base"] * ood_mult
            if x["wild_km"] >= 3.0:
                cv_score *= 1.15
            if x["slope_deg"] < 6.0:
                cv_score *= 1.10
            x["ood_rarity"] = round(z_dist, 2)
            x["cv_score"] = round(cv_score, 2)
            del x["feat_vec"]
            if cv_score >= 28.0:
                scored.append(x)

    scored.sort(key=lambda x: x["cv_score"], reverse=True)
    return scored

def build_audit_and_zooms(cands):
    zoom_count = 0
    for idx, c in enumerate(cands, 1):
        cid = f"TI-B21D-C{idx:02d}"
        c["cand_id"] = cid
        sec_id = c["sector_id"]
        tx, ty = c["tx"], c["ty"]

        mosaic17 = Image.new("RGB", (768, 768))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                p = TILES_OPT / f"{sec_id}_17_{tx+dx}_{ty+dy}.jpg"
                if not p.exists():
                    fetch_url(f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/17/{ty+dy}/{tx+dx}", p)
                if p.exists():
                    mosaic17.paste(Image.open(p).convert("RGB"), ((dx + 1) * 256, (dy + 1) * 256))

        cx17 = 256 + c["px"]
        cy17 = 256 + c["py"]
        crop17 = mosaic17.crop((cx17 - 200, cy17 - 200, cx17 + 200, cy17 + 200)).resize((512, 512), Image.BICUBIC)
        z17_path = ZOOMS_DIR / f"{cid}_{sec_id}_z17.png"
        crop17.save(z17_path)
        c["z17_png"] = str(z17_path)
        zoom_count += 1

        x18, y18 = deg2num(c["lat"], c["lng"], 18)
        n18 = 2.0 ** 18
        fx18 = ((c["lng"] + 180.0) / 360.0 * n18) - x18
        fy18 = ((1.0 - math.asinh(math.tan(math.radians(c["lat"]))) / math.pi) / 2.0 * n18) - y18
        mosaic18 = Image.new("RGB", (768, 768))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                p18 = ZOOMS_DIR / f"tmp_18_{x18+dx}_{y18+dy}.jpg"
                if fetch_url(f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/{y18+dy}/{x18+dx}", p18):
                    mosaic18.paste(Image.open(p18).convert("RGB"), ((dx + 1) * 256, (dy + 1) * 256))
                    p18.unlink(missing_ok=True)
        cx18 = int(256 + fx18 * 256)
        cy18 = int(256 + fy18 * 256)
        crop18 = mosaic18.crop((cx18 - 192, cy18 - 192, cx18 + 192, cy18 + 192)).resize((512, 512), Image.BICUBIC)
        draw18 = ImageDraw.Draw(crop18)
        draw18.rectangle([8, 8, 250, 32], fill=(0, 0, 0))
        draw18.text((14, 14), f"{cid} | {c['lat']:.5f}, {c['lng']:.5f} (z18)", fill=(255, 255, 0))
        z18_path = ZOOMS_DIR / f"{cid}_{sec_id}_z18.png"
        crop18.save(z18_path)
        c["z18_png"] = str(z18_path)
        zoom_count += 1

        opt_tile = Image.open(c["opt_path"]).convert("RGB").resize((256, 256))
        arr = np.array(opt_tile, dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        dog = ndimage.gaussian_filter(gray, 1.2) - ndimage.gaussian_filter(gray, 8.0)
        dog_norm = np.clip((dog - dog.min()) / (dog.max() - dog.min() + 1e-5) * 255.0, 0, 255).astype(np.uint8)
        cv_img = Image.fromarray(np.stack([dog_norm, dog_norm, dog_norm], axis=-1))

        x14, y14 = deg2num(c["lat"], c["lng"], 14)
        dem_p = TILES_DEM / f"14_{x14}_{y14}.png"
        if dem_p.exists():
            d_arr = np.array(Image.open(dem_p).convert("RGB"), dtype=np.float32)
            elev = (d_arr[:, :, 0] * 256.0 + d_arr[:, :, 1] + d_arr[:, :, 2] / 256.0) - 32768.0
            en = np.clip((elev - elev.min()) / (elev.max() - elev.min() + 1e-5) * 255.0, 0, 255).astype(np.uint8)
            dem_img = Image.fromarray(np.stack([en, 255 - np.abs(en - 128) * 2, 255 - en], axis=-1))
        else:
            dem_img = Image.new("RGB", (256, 256), (40, 40, 40))

        x13, y13 = deg2num(c["lat"], c["lng"], 13)
        s2_p = TILES_S2 / f"13_{x13}_{y13}.jpg"
        c["s2_verified"] = s2_p.exists()
        if s2_p.exists():
            s2_img = Image.open(s2_p).convert("RGB").resize((256, 256))
        else:
            s2_img = Image.new("RGB", (256, 256), (30, 30, 30))

        audit = Image.new("RGB", (512, 540), (18, 18, 22))
        audit.paste(opt_tile, (0, 28))
        audit.paste(cv_img, (256, 28))
        audit.paste(dem_img, (0, 284))
        audit.paste(s2_img, (256, 284))

        dr = ImageDraw.Draw(audit)
        dr.text((8, 6), f"{cid} ({sec_id}) | CV:{c['cv_score']} OOD:{c['ood_rarity']} | E:{c['elevation_m']}m S:{c['slope_deg']}deg TPI:{c['tpi_m']}m | W:{c['wild_km']}km", fill=(255, 255, 255))
        dr.ellipse([c["px"] - 12, 28 + c["py"] - 12, c["px"] + 12, 28 + c["py"] + 12], outline=(255, 50, 50), width=2)
        dr.text((6, 32), "Optical z=17", fill=(255, 255, 0))
        dr.text((262, 32), "DoG Structure", fill=(255, 255, 0))
        dr.text((6, 288), "DEM z=14", fill=(255, 255, 0))
        dr.text((262, 288), "Sentinel-2 z=13", fill=(255, 255, 0))

        audit_path = AUDITS_DIR / f"{cid}_{sec_id}_audit.png"
        audit.save(audit_path)
        c["audit_png"] = str(audit_path)

    return zoom_count

def main():
    valid_opt, tile_counts = download_all_tiles()
    print("Scoring optical tiles with Multi-Channel CV + OOD-Rarity...")
    scored = score_all_with_ood(valid_opt)
    print(f"Total scored candidates above threshold: {len(scored)}")

    # Select top 12 distinct-sector candidates
    selected = []
    seen_sectors = set()
    for c in scored:
        if c["sector_id"] in seen_sectors:
            continue
        selected.append(c)
        seen_sectors.add(c["sector_id"])
        if len(selected) == 12:
            break

    zoom_count = build_audit_and_zooms(selected)
    out_data = {
        "sectors_count": len(SECTORS),
        "tiles": tile_counts,
        "audited_count": len(selected),
        "zoom_count": zoom_count,
        "candidates": selected
    }
    (BASE_DIR / "candidates.json").write_text(json.dumps(out_data, indent=2))
    print(f"Done! Audited {len(selected)} distinct-sector candidates, generated {zoom_count} zooms.")
    for c in selected:
        print(f"  {c['cand_id']} | {c['sector_id']} | {c['lat']}, {c['lng']} | CV={c['cv_score']} OOD={c['ood_rarity']} | Slp={c['slope_deg']} | Dol={c['doline_score']} Encl={c['enclosure_score']}")

if __name__ == "__main__":
    main()
