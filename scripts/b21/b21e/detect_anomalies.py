import os
import math
import json
import numpy as np
from PIL import Image, ImageDraw
import cv2

BASE_DIR = "/tmp/terra_v7/b21e"

from download_tiles import SECTORS, deg2num, num2deg, download_tile, is_cloud_tile

def tile_px_to_latlon(x_tile_float, y_tile_float, zoom):
    n = 2.0 ** zoom
    lon = x_tile_float / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y_tile_float / n)))
    lat = math.degrees(lat_rad)
    return lat, lon

def latlon_to_tile_float(lat, lon, zoom):
    lat_rad = math.radians(lat)
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y

def get_dem_metrics(lat, lon):
    x14f, y14f = latlon_to_tile_float(lat, lon, 14)
    x14, y14 = int(x14f), int(y14f)
    tiles = {}
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            p = f"{BASE_DIR}/tiles_dem/14_{x14+dx}_{y14+dy}.png"
            if os.path.exists(p):
                arr = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
                elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
                tiles[(dx, dy)] = elev
    if (0, 0) not in tiles:
        return 0.0, 0.0, 0.0
    mosaic = np.zeros((768, 768), dtype=np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            sub = tiles.get((dx, dy), tiles[(0, 0)])
            mosaic[(dy+1)*256:(dy+2)*256, (dx+1)*256:(dx+2)*256] = sub

    px = int(256 + (x14f - x14) * 256)
    py = int(256 + (y14f - y14) * 256)
    elev_center = float(mosaic[py, px])

    res_m = 156543.03392 * math.cos(math.radians(lat)) / (2 ** 14)
    dz_dx = (mosaic[py, px+1] - mosaic[py, px-1]) / (2.0 * res_m)
    dz_dy = (mosaic[py+1, px] - mosaic[py-1, px]) / (2.0 * res_m)
    slope_deg = float(math.degrees(math.atan(math.sqrt(dz_dx**2 + dz_dy**2))))

    r_px = max(15, int(400.0 / res_m))
    y0, y1 = max(0, py - r_px), min(768, py + r_px + 1)
    x0, x1 = max(0, px - r_px), min(768, px + r_px + 1)
    mean_elev = float(np.mean(mosaic[y0:y1, x0:x1]))
    tpi = elev_center - mean_elev
    return round(elev_center, 1), round(slope_deg, 1), round(tpi, 1)

def get_wild_km(lat, lon):
    x14f, y14f = latlon_to_tile_float(lat, lon, 14)
    x14, y14 = int(x14f), int(y14f)
    res_m = 156543.03392 * math.cos(math.radians(lat)) / (2 ** 14)
    min_dist_km = None
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            p = f"{BASE_DIR}/tiles_civ/14_{x14+dx}_{y14+dy}.png"
            if not os.path.exists(p):
                continue
            im = Image.open(p).convert("RGBA")
            arr = np.array(im)
            alpha = arr[:, :, 3]
            ys, xs = np.where(alpha > 25)
            if len(xs) > 0:
                xs = xs[::4]
                ys = ys[::4]
                gx = (x14 + dx) + xs / 256.0
                gy = (y14 + dy) + ys / 256.0
                dx_m = (gx - x14f) * 256.0 * res_m
                dy_m = (gy - y14f) * 256.0 * res_m
                d_km = float(np.min(np.sqrt(dx_m**2 + dy_m**2)) / 1000.0)
                if min_dist_km is None or d_km < min_dist_km:
                    min_dist_km = d_km
    if min_dist_km is None:
        return round((256 * 1.5 * res_m) / 1000.0, 2), False
    return round(min_dist_km, 2), True

def detect_sector_candidates(sec):
    cx, cy = deg2num(sec["lat"], sec["lon"], 17)
    mosaic = np.zeros((7 * 256, 7 * 256, 3), dtype=np.uint8)
    cloud_mask = np.zeros((7 * 256, 7 * 256), dtype=bool)
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            p = f"{BASE_DIR}/tiles_opt/17_{cx+dx}_{cy+dy}.jpg"
            if os.path.exists(p):
                if is_cloud_tile(p):
                    cloud_mask[(dy+3)*256:(dy+4)*256, (dx+3)*256:(dx+4)*256] = True
                im = np.array(Image.open(p).convert("RGB"))
                mosaic[(dy+3)*256:(dy+4)*256, (dx+3)*256:(dx+4)*256] = im

    gray = cv2.cvtColor(mosaic, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(mosaic, cv2.COLOR_RGB2LAB).astype(np.float32)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(16, 16))
    enh = clahe.apply(gray)

    edges = cv2.Canny(enh, 45, 130)
    corners = cv2.goodFeaturesToTrack(enh, maxCorners=1500, qualityLevel=0.04, minDistance=8)
    corner_map = np.zeros_like(gray, dtype=np.float32)
    if corners is not None:
        for c in corners:
            x, y = int(c[0][0]), int(c[0][1])
            corner_map[y, x] = 1.0

    win = 192
    stride = 96
    raw_patches = []
    feats = []
    for y0 in range(64, mosaic.shape[0] - win - 64, stride):
        for x0 in range(64, mosaic.shape[1] - win - 64, stride):
            if np.mean(cloud_mask[y0:y0+win, x0:x0+win]) > 0.1:
                continue
            patch_e = edges[y0:y0+win, x0:x0+win]
            patch_c = corner_map[y0:y0+win, x0:x0+win]
            patch_g = enh[y0:y0+win, x0:x0+win]
            patch_lab = lab[y0:y0+win, x0:x0+win]

            edge_dens = float(np.mean(patch_e > 0))
            corner_cnt = float(np.sum(patch_c))
            std_val = float(np.std(patch_g))
            l_mean, a_mean, b_mean = np.mean(patch_lab, axis=(0, 1))
            lab_std = float(np.mean(np.std(patch_lab, axis=(0, 1))))

            feats.append([edge_dens, corner_cnt, std_val, l_mean, a_mean, b_mean, lab_std])
            raw_patches.append((x0, y0, patch_e, edge_dens, corner_cnt, std_val))

    if not feats:
        return [], mosaic, enh

    feat_arr = np.array(feats, dtype=np.float32)
    mu = np.mean(feat_arr, axis=0)
    sigma = np.std(feat_arr, axis=0) + 1e-5

    cands = []
    for idx_p, (x0, y0, patch_e, edge_dens, corner_cnt, std_val) in enumerate(raw_patches):
        if edge_dens < 0.022 or edge_dens > 0.28 or corner_cnt < 10:
            continue

        # OOD-Rarity: L2 z-score distance from sector background distribution
        z_vec = np.abs(feat_arr[idx_p] - mu) / sigma
        ood_rarity = float(np.sqrt(np.mean(z_vec ** 2)))

        dil = cv2.dilate(patch_e, np.ones((3, 3), np.uint8), iterations=1)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dil)
        med_comps = 0
        ring_bonus = 0.0
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            w_bb = stats[i, cv2.CC_STAT_WIDTH]
            h_bb = stats[i, cv2.CC_STAT_HEIGHT]
            if 45 <= area <= 4500:
                med_comps += 1
                aspect = min(w_bb, h_bb) / max(1.0, max(w_bb, h_bb))
                fill = area / max(1.0, w_bb * h_bb)
                if aspect > 0.45 and 0.12 <= fill <= 0.55 and w_bb >= 12 and h_bb >= 12:
                    ring_bonus += 2.2

        cv_base = (corner_cnt * 0.55) + (med_comps * 1.3) + ring_bonus + (std_val * 0.22) - abs(edge_dens - 0.10) * 110.0
        score = cv_base + (ood_rarity * 6.5)

        px_c = x0 + win / 2.0
        py_c = y0 + win / 2.0
        x17f = (cx - 3) + px_c / 256.0
        y17f = (cy - 3) + py_c / 256.0
        lat, lon = tile_px_to_latlon(x17f, y17f, 17)

        wild_km, exact_road = get_wild_km(lat, lon)
        if wild_km < 0.25:
            continue

        elev, slope, tpi = get_dem_metrics(lat, lon)
        res_m = 156543.03392 * math.cos(math.radians(lat)) / (2 ** 17)
        w_m = round(win * 0.55 * res_m)
        h_m = round(win * 0.55 * res_m)

        cands.append({
            "sector_id": sec["id"],
            "sector_name": sec["name"],
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "score": round(score, 2),
            "ood_rarity": round(ood_rarity, 2),
            "edge_dens": round(edge_dens, 3),
            "corners": int(corner_cnt),
            "med_comps": int(med_comps),
            "ring_bonus": round(ring_bonus, 1),
            "elev_m": elev,
            "slope_deg": slope,
            "tpi_m": tpi,
            "wild_km": wild_km,
            "wild_exact_road": exact_road,
            "dim_m": f"{w_m}x{h_m}m",
            "x0": x0,
            "y0": y0,
            "win": win,
        })

    cands.sort(key=lambda d: d["score"], reverse=True)
    kept = []
    for c in cands:
        if all(math.hypot(c["x0"] - k["x0"], c["y0"] - k["y0"]) > 260 for k in kept):
            kept.append(c)
        if len(kept) >= 2:
            break
    return kept, mosaic, enh

def build_audit_and_zooms(idx, cand, mosaic, enh):
    cid = f"TI-B21E-{idx:03d}"
    cand["id"] = cid
    x0, y0, win = cand["x0"], cand["y0"], cand["win"]
    pad = 96
    cx0 = max(0, x0 - pad)
    cy0 = max(0, y0 - pad)
    cx1 = min(mosaic.shape[1], x0 + win + pad)
    cy1 = min(mosaic.shape[0], y0 + win + pad)

    crop_opt = mosaic[cy0:cy1, cx0:cx1].copy()
    bx0, by0 = x0 - cx0, y0 - cy0
    cv2.rectangle(crop_opt, (bx0, by0), (bx0 + win, by0 + win), (255, 220, 0), 2)
    p1 = cv2.resize(crop_opt, (384, 384), interpolation=cv2.INTER_AREA)

    crop_enh = enh[cy0:cy1, cx0:cx1]
    crop_edges = cv2.Canny(crop_enh, 45, 130)
    p2_rgb = cv2.cvtColor(crop_enh, cv2.COLOR_GRAY2RGB)
    p2_rgb[crop_edges > 0] = [0, 255, 180]
    p2 = cv2.resize(p2_rgb, (384, 384), interpolation=cv2.INTER_AREA)

    x14f, y14f = latlon_to_tile_float(cand["lat"], cand["lon"], 14)
    x14, y14 = int(x14f), int(y14f)
    dem_path = f"{BASE_DIR}/tiles_dem/14_{x14}_{y14}.png"
    if os.path.exists(dem_path):
        d_arr = np.array(Image.open(dem_path).convert("RGB"), dtype=np.float32)
        elev = (d_arr[:, :, 0] * 256.0 + d_arr[:, :, 1] + d_arr[:, :, 2] / 256.0) - 32768.0
        emin, emax = np.min(elev), np.max(elev)
        norm = ((elev - emin) / max(1.0, emax - emin) * 255.0).astype(np.uint8)
        p3 = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        p3 = cv2.cvtColor(p3, cv2.COLOR_BGR2RGB)
        px = int((x14f - x14) * 256)
        py = int((y14f - y14) * 256)
        cv2.circle(p3, (px, py), 8, (255, 0, 0), 2)
        p3 = cv2.resize(p3, (384, 384), interpolation=cv2.INTER_NEAREST)
    else:
        p3 = np.zeros((384, 384, 3), dtype=np.uint8)

    x13f, y13f = latlon_to_tile_float(cand["lat"], cand["lon"], 13)
    x13, y13 = int(x13f), int(y13f)
    s2_path = f"{BASE_DIR}/tiles_s2/13_{x13}_{y13}.jpg"
    if os.path.exists(s2_path):
        p4 = np.array(Image.open(s2_path).convert("RGB"))
        px = int((x13f - x13) * 256)
        py = int((y13f - y13) * 256)
        cv2.drawMarker(p4, (px, py), (255, 60, 60), cv2.MARKER_CROSS, 18, 2)
        p4 = cv2.resize(p4, (384, 384), interpolation=cv2.INTER_AREA)
    else:
        p4 = np.zeros((384, 384, 3), dtype=np.uint8)

    canvas = np.zeros((820, 780, 3), dtype=np.uint8)
    canvas[:] = (20, 24, 30)
    canvas[48:432, 6:390] = p1
    canvas[48:432, 396:780] = p2
    canvas[436:820, 6:390] = p3
    canvas[436:820, 396:780] = p4

    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)
    header = (
        f"{cid} | {cand['sector_name']} | ({cand['lat']}, {cand['lon']}) | "
        f"Elev {cand['elev_m']}m | Slope {cand['slope_deg']}deg | TPI {cand['tpi_m']}m | Wild {cand['wild_km']}km"
    )
    draw.text((10, 14), header, fill=(240, 245, 255))
    draw.text((12, 52), "1. Optical z=17", fill=(255, 230, 80))
    draw.text((402, 52), "2. CLAHE + Canny Edges", fill=(0, 255, 180))
    draw.text((12, 440), "3. AWS Terrarium DEM z=14", fill=(255, 255, 255))
    draw.text((402, 440), "4. ESA Sentinel-2 z=13", fill=(255, 120, 120))

    audit_path = f"{BASE_DIR}/audits/{cid}_audit.png"
    pil_img.save(audit_path)

    zx0 = max(0, x0 + win//2 - 128)
    zy0 = max(0, y0 + win//2 - 128)
    z17_crop = mosaic[zy0:zy0+256, zx0:zx0+256]
    z17_path = f"{BASE_DIR}/zooms/{cid}_z17.png"
    Image.fromarray(z17_crop).save(z17_path)

    x18f, y18f = latlon_to_tile_float(cand["lat"], cand["lon"], 18)
    cx18, cy18 = int(round(x18f)), int(round(y18f))
    z18_mos = np.zeros((512, 512, 3), dtype=np.uint8)
    z18_ok = 0
    for dx in (-1, 0):
        for dy in (-1, 0):
            tx, ty = cx18 + dx, cy18 + dy
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/{ty}/{tx}"
            tp = f"{BASE_DIR}/zooms/{cid}_tmp18_{tx}_{ty}.jpg"
            ok, _ = download_tile(url, tp)
            if ok:
                z18_ok += 1
                im18 = np.array(Image.open(tp).convert("RGB"))
                z18_mos[(dy+1)*256:(dy+2)*256, (dx+1)*256:(dx+2)*256] = im18
                os.remove(tp)
    px18 = int((x18f - (cx18 - 1)) * 256)
    py18 = int((y18f - (cy18 - 1)) * 256)
    sx0 = max(0, min(512 - 256, px18 - 128))
    sy0 = max(0, min(512 - 256, py18 - 128))
    z18_crop = z18_mos[sy0:sy0+256, sx0:sx0+256]
    z18_path = f"{BASE_DIR}/zooms/{cid}_z18.png"
    Image.fromarray(z18_crop).save(z18_path)

    cand["audit_path"] = audit_path
    cand["z17_path"] = z17_path
    cand["z18_path"] = z18_path
    cand["z18_tiles_ok"] = z18_ok

def main():
    all_cands = []
    sector_data = {}
    for sec in SECTORS:
        cands, mosaic, enh = detect_sector_candidates(sec)
        sector_data[sec["id"]] = (mosaic, enh)
        all_cands.extend(cands)
        print(f"{sec['id']} ({sec['name']}): {len(cands)} cands, top score={cands[0]['score'] if cands else 0}")

    all_cands.sort(key=lambda d: d["score"], reverse=True)
    selected = []
    seen_sec = set()
    for c in all_cands:
        if c["sector_id"] not in seen_sec:
            selected.append(c)
            seen_sec.add(c["sector_id"])
        if len(selected) == 12:
            break
    if len(selected) < 12:
        for c in all_cands:
            if c not in selected:
                selected.append(c)
            if len(selected) == 12:
                break

    for idx, cand in enumerate(selected, 1):
        mosaic, enh = sector_data[cand["sector_id"]]
        build_audit_and_zooms(idx, cand, mosaic, enh)

    with open(f"{BASE_DIR}/candidates_top12.json", "w") as f:
        json.dump(selected, f, indent=2)
    print(f"Generated {len(selected)} audits and {len(selected)*2} zoom crops.")

if __name__ == "__main__":
    main()
