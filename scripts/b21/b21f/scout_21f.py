import os, math, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import numpy as np
from PIL import Image, ImageDraw
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = '/tmp/terra_v7/b21f'
UA = {'User-Agent': 'Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'}

for d in ['tiles_opt', 'tiles_dem', 'tiles_civ', 'tiles_s2', 'audits', 'zooms']:
    os.makedirs(f"{BASE}/{d}", exist_ok=True)

SECTORS = [
    # Andean Altiplano (Southern Bolivia / Northern Chile margins: lat -21.50 to -15.50, lng -70.00 to -66.50)
    {"id": "AL-01", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Salar de Uyuni NW Basalt Rim", "lat": -20.125, "lng": -67.385},
    {"id": "AL-02", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Ollague-Cebollar Ignimbrite Margin", "lat": -21.225, "lng": -68.325},
    {"id": "AL-03", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Poopo-Pampa Aullagas Ridge", "lat": -19.145, "lng": -67.225},
    {"id": "AL-04", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Curahuara de Carangas East Steppe", "lat": -17.885, "lng": -68.245},
    {"id": "AL-05", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Salar de Coipasa North Escarpment", "lat": -19.245, "lng": -68.185},
    {"id": "AL-06", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Colchane-Isluga High Terrace", "lat": -19.325, "lng": -68.685},
    {"id": "AL-07", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Uyuni-Pulacayo Volcanic Apron", "lat": -20.485, "lng": -66.785},
    {"id": "AL-08", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Lipez Norte Basalt Spur", "lat": -21.345, "lng": -67.425},
    {"id": "AL-09", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Pucarani-Tiahuanaco Southern Meseta", "lat": -16.645, "lng": -68.585},
    {"id": "AL-10", "region": "Andean Altiplano (Bolivia/Chile)", "name": "Mazo Cruz-Pisacoma Altiplano Rim", "lat": -16.725, "lng": -69.725},
    # Patagonian Basalt Mesetas (Somuncura / Meseta Central rims: lat -46.50 to -41.00, lng -70.50 to -66.50)
    {"id": "PB-01", "region": "Patagonian Basalt Mesetas", "name": "Meseta de Somuncura North Rim", "lat": -41.285, "lng": -67.425},
    {"id": "PB-02", "region": "Patagonian Basalt Mesetas", "name": "Somuncura Central Basalt Plateau", "lat": -41.645, "lng": -67.185},
    {"id": "PB-03", "region": "Patagonian Basalt Mesetas", "name": "Somuncura South Escarpment", "lat": -42.085, "lng": -66.945},
    {"id": "PB-04", "region": "Patagonian Basalt Mesetas", "name": "Meseta de Coli Toro Basalt Margin", "lat": -41.485, "lng": -68.845},
    {"id": "PB-05", "region": "Patagonian Basalt Mesetas", "name": "Gastre-Sacanana Volcanic Steppe", "lat": -42.345, "lng": -68.625},
    {"id": "PB-06", "region": "Patagonian Basalt Mesetas", "name": "Meseta Central Chubut North Rim", "lat": -43.285, "lng": -68.425},
    {"id": "PB-07", "region": "Patagonian Basalt Mesetas", "name": "Paso de Indios Basalt Terrace", "lat": -43.845, "lng": -69.125},
    {"id": "PB-08", "region": "Patagonian Basalt Mesetas", "name": "Meseta Canquel Basalt Escarpment", "lat": -44.325, "lng": -68.545},
    {"id": "PB-09", "region": "Patagonian Basalt Mesetas", "name": "Sarmiento-Colhue Huapi South Rim", "lat": -45.785, "lng": -68.845},
    {"id": "PB-10", "region": "Patagonian Basalt Mesetas", "name": "Meseta del Lago Buenos Aires East Margin", "lat": -46.245, "lng": -69.925},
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

def px2latlng(xtile, ytile, zoom, px, py):
    return num2deg(xtile + px / 256.0, ytile + py / 256.0, zoom)

def fetch_tile(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 100:
        return True
    for _ in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=12)
            if r.status_code == 200 and len(r.content) > 100:
                with open(path, 'wb') as f:
                    f.write(r.content)
                return True
        except Exception:
            time.sleep(0.3)
    return False

def is_cloud_or_blank(img_arr):
    if img_arr.std() < 4.5:
        return True
    hsv = cv2.cvtColor(img_arr, cv2.COLOR_RGB2HSV)
    cloud_mask = (hsv[:, :, 2] > 225) & (hsv[:, :, 1] < 35)
    if cloud_mask.mean() > 0.45:
        return True
    return False

def main():
    opt_tasks = []
    dem_coords = set()
    civ_coords = set()
    s2_coords = set()

    for sec in SECTORS:
        cx, cy = deg2num(sec['lat'], sec['lng'], 17)
        sec['cx'], sec['cy'] = cx, cy
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                x, y = cx + dx, cy + dy
                opt_tasks.append((sec, x, y))
                x14, y14 = x >> 3, y >> 3
                dem_coords.add((x14, y14))
                for ddx in range(-1, 2):
                    for ddy in range(-1, 2):
                        civ_coords.add((x14 + ddx, y14 + ddy))
                x13, y13 = x >> 4, y >> 4
                s2_coords.add((x13, y13))

    print(f"Planned: {len(opt_tasks)} optical, {len(dem_coords)} DEM, {len(civ_coords)} CivMask, {len(s2_coords)} S2")

    opt_results = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = {}
        for sec, x, y in opt_tasks:
            p = f"{BASE}/tiles_opt/17_{x}_{y}.jpg"
            u = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/17/{y}/{x}"
            futs[ex.submit(fetch_tile, u, p)] = (sec, x, y, p)
        for f in as_completed(futs):
            ok = f.result()
            sec, x, y, p = futs[f]
            if ok:
                opt_results.append((sec, x, y, p))

    dem_ok = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = []
        for x14, y14 in dem_coords:
            p = f"{BASE}/tiles_dem/14_{x14}_{y14}.png"
            u = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/14/{x14}/{y14}.png"
            futs.append(ex.submit(fetch_tile, u, p))
        for f in as_completed(futs):
            if f.result(): dem_ok += 1

    civ_ok = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = []
        for x14, y14 in civ_coords:
            p = f"{BASE}/tiles_civ/14_{x14}_{y14}.png"
            u = f"https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/14/{y14}/{x14}"
            futs.append(ex.submit(fetch_tile, u, p))
        for f in as_completed(futs):
            if f.result(): civ_ok += 1

    s2_ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = []
        for x13, y13 in s2_coords:
            p = f"{BASE}/tiles_s2/13_{x13}_{y13}.jpg"
            u = f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/g/13/{y13}/{x13}.jpg"
            futs.append(ex.submit(fetch_tile, u, p))
        for f in as_completed(futs):
            if f.result(): s2_ok += 1

    print(f"Downloaded: opt={len(opt_results)}, dem={dem_ok}, civ={civ_ok}, s2={s2_ok}")

    dem_cache = {}
    for x14, y14 in dem_coords:
        p = f"{BASE}/tiles_dem/14_{x14}_{y14}.png"
        if os.path.exists(p):
            arr = np.array(Image.open(p).convert('RGB'), dtype=np.float32)
            elev = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
            dem_cache[(x14, y14)] = elev

    civ_cache = {}
    for x14, y14 in civ_coords:
        p = f"{BASE}/tiles_civ/14_{x14}_{y14}.png"
        if os.path.exists(p):
            arr = np.array(Image.open(p).convert('RGBA'))
            civ_cache[(x14, y14)] = (arr[:, :, 3] > 15)

    cloud_count = 0
    clean_count = 0
    raw_features = []

    for sec, x, y, p in opt_results:
        try:
            img = np.array(Image.open(p).convert('RGB'))
        except Exception:
            cloud_count += 1
            continue
        if is_cloud_or_blank(img):
            cloud_count += 1
            continue
        clean_count += 1

        x14, y14 = x >> 3, y >> 3
        sub_x, sub_y = (x & 7) * 32, (y & 7) * 32
        civ_tile = civ_cache.get((x14, y14))
        if civ_tile is not None:
            civ_patch = civ_tile[sub_y:sub_y+32, sub_x:sub_x+32]
            if civ_patch.sum() > 2:
                continue

        lat_c, lng_c = px2latlng(x, y, 17, 128, 128)
        m_per_px_14 = 156543.03392 * math.cos(math.radians(lat_c)) / (2 ** 14)
        min_dist_m = 5000.0
        cx_14_global = sub_x + 16
        cy_14_global = sub_y + 16
        for ddx in range(-1, 2):
            for ddy in range(-1, 2):
                ct = civ_cache.get((x14 + ddx, y14 + ddy))
                if ct is not None and ct.any():
                    ys, xs = np.where(ct)
                    xs_g = xs + ddx * 256
                    ys_g = ys + ddy * 256
                    dists = np.hypot(xs_g - cx_14_global, ys_g - cy_14_global) * m_per_px_14
                    md = float(dists.min())
                    if md < min_dist_m:
                        min_dist_m = md
        wild_km = round(min_dist_m / 1000.0, 2)
        if wild_km < 0.8:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(blur)

        edges = cv2.Canny(clahe, 50, 150)
        edge_density = float(edges.mean() / 255.0)

        circles = cv2.HoughCircles(
            clahe, cv2.HOUGH_GRADIENT, dp=1.2, minDist=24,
            param1=100, param2=28, minRadius=8, maxRadius=75
        )
        circle_score = 0.0
        best_cx, best_cy, best_r = 128, 128, 25
        if circles is not None:
            c_arr = circles[0]
            circle_score = min(len(c_arr), 6) * 22.0
            best_c = min(c_arr, key=lambda c: math.hypot(c[0]-128, c[1]-128))
            best_cx, best_cy, best_r = int(best_c[0]), int(best_c[1]), int(best_c[2])

        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=32, minLineLength=22, maxLineGap=6)
        line_score = 0.0
        if lines is not None:
            angles = []
            for l in lines[:40]:
                x1, y1, x2, y2 = l[0]
                ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 90
                angles.append(ang)
            grid_frac = sum(1 for a in angles if a < 4 or a > 86) / max(len(angles), 1)
            if grid_frac < 0.65:
                line_score = min(len(lines), 30) * 3.5

        lap_var = float(cv2.Laplacian(clahe, cv2.CV_64F).var())
        if lap_var > 2200 or lap_var < 60:
            continue

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        green_frac = ((hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 85) & (hsv[:, :, 1] > 65)).mean()
        if green_frac > 0.25:
            continue

        elev_tile = dem_cache.get((x14, y14))
        elev_m, slope_deg, tpi_m = 0.0, 0.0, 0.0
        if elev_tile is not None:
            py14 = min(max(sub_y + 16, 2), 253)
            px14 = min(max(sub_x + 16, 2), 253)
            elev_m = float(elev_tile[py14, px14])
            patch5 = elev_tile[py14-2:py14+3, px14-2:px14+3]
            tpi_m = float(elev_m - patch5.mean())
            dz_dx = (elev_tile[py14, px14+1] - elev_tile[py14, px14-1]) / (2.0 * m_per_px_14)
            dz_dy = (elev_tile[py14+1, px14] - elev_tile[py14-1, px14]) / (2.0 * m_per_px_14)
            slope_deg = float(math.degrees(math.atan(math.hypot(dz_dx, dz_dy))))

        if circle_score == 0 and line_score < 15:
            continue

        feat_lat, feat_lng = px2latlng(x, y, 17, best_cx, best_cy)
        raw_features.append({
            "sector_id": sec["id"],
            "region": sec["region"],
            "sector_name": sec["name"],
            "z17_x": x,
            "z17_y": y,
            "px": best_cx,
            "py": best_cy,
            "radius_px": best_r,
            "lat": round(feat_lat, 6),
            "lng": round(feat_lng, 6),
            "circle_score": round(circle_score, 1),
            "line_score": round(line_score, 1),
            "lap_var": round(lap_var, 1),
            "edge_density": round(edge_density, 4),
            "elev_m": round(elev_m, 1),
            "slope_deg": round(slope_deg, 1),
            "tpi_m": round(tpi_m, 2),
            "wild_km": wild_km,
            "opt_path": p,
        })

    # Compute OOD-Rarity per sector across multi-channel CV features
    by_sec = {}
    for f in raw_features:
        by_sec.setdefault(f["sector_id"], []).append(f)

    candidates = []
    for sec_id, feats in by_sec.items():
        vecs = np.array([[f["circle_score"], f["line_score"], f["lap_var"], f["edge_density"] * 1000.0] for f in feats])
        mu = vecs.mean(axis=0)
        sd = vecs.std(axis=0) + 1e-5
        for f, v in zip(feats, vecs):
            z = np.maximum(0.0, (v - mu) / sd)
            ood_rarity = float(np.linalg.norm(z))
            cv_base = f["circle_score"] * 1.4 + f["line_score"] * 1.1 + min(f["lap_var"] / 12.0, 80.0) + (f["wild_km"] * 8.0)
            f["ood_rarity"] = round(ood_rarity, 2)
            f["cv_score"] = round(cv_base + ood_rarity * 15.0, 2)
            candidates.append(f)

    # Select top 12 distinct-sector candidates (at most 1 per sector)
    candidates.sort(key=lambda c: c["cv_score"], reverse=True)
    selected = []
    seen_sectors = set()
    for c in candidates:
        if c["sector_id"] in seen_sectors:
            continue
        selected.append(c)
        seen_sectors.add(c["sector_id"])
        if len(selected) == 12:
            break

    print(f"Cloud/blank filtered: {cloud_count}, Clean optical: {clean_count}, Total candidates: {len(candidates)}, Selected distinct-sector: {len(selected)}")

    zoom_count = 0
    for idx, c in enumerate(selected, 1):
        cid = f"cand_{idx:02d}"
        c["cand_idx"] = idx
        c["id"] = f"TI-B21F-{idx:03d}"

        for z in [17, 18]:
            n = 2.0 ** z
            xf = (c["lng"] + 180.0) / 360.0 * n
            lat_rad = math.radians(c["lat"])
            yf = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
            tx, ty = int(xf), int(yf)
            px_in = int((xf - tx) * 256)
            py_in = int((yf - ty) * 256)

            canvas = Image.new('RGB', (768, 768))
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    tp = f"{BASE}/tiles_opt/{z}_{tx+dx}_{ty+dy}.jpg"
                    if not os.path.exists(tp):
                        u = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{ty+dy}/{tx+dx}"
                        fetch_tile(u, tp)
                    if os.path.exists(tp):
                        try:
                            im = Image.open(tp).convert('RGB')
                            canvas.paste(im, ((dx+1)*256, (dy+1)*256))
                        except Exception:
                            pass
            cx_c = 256 + px_in
            cy_c = 256 + py_in
            crop = canvas.crop((cx_c - 200, cy_c - 200, cx_c + 200, cy_c + 200))
            draw = ImageDraw.Draw(crop)
            draw.line([(200, 10), (200, 35)], fill=(255, 220, 0), width=2)
            draw.line([(200, 365), (200, 390)], fill=(255, 220, 0), width=2)
            draw.line([(10, 200), (35, 200)], fill=(255, 220, 0), width=2)
            draw.line([(365, 200), (390, 200)], fill=(255, 220, 0), width=2)
            zp = f"{BASE}/zooms/{cid}_z{z}.png"
            crop.save(zp)
            zoom_count += 1

        opt_img = np.array(Image.open(c["opt_path"]).convert('RGB'))
        gray = cv2.cvtColor(opt_img, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        edges = cv2.Canny(clahe, 50, 150)

        x14, y14 = c["z17_x"] >> 3, c["z17_y"] >> 3
        elev_tile = dem_cache.get((x14, y14), np.zeros((256, 256)))

        x13, y13 = c["z17_x"] >> 4, c["z17_y"] >> 4
        s2_path = f"{BASE}/tiles_s2/13_{x13}_{y13}.jpg"
        s2_img = np.array(Image.open(s2_path).convert('RGB')) if os.path.exists(s2_path) else np.zeros((256, 256, 3), dtype=np.uint8)

        fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=120)
        fig.suptitle(f"{c['id']} | {c['sector_id']} {c['sector_name']}\n({c['lat']:.6f}, {c['lng']:.6f}) | Elev {c['elev_m']}m | Slope {c['slope_deg']}° | TPI {c['tpi_m']}m | Wild {c['wild_km']}km | CV {c['cv_score']} (OOD {c['ood_rarity']})", fontsize=9.5, fontweight='bold')

        axes[0, 0].imshow(opt_img)
        axes[0, 0].plot(c['px'], c['py'], 'y+', markersize=14, markeredgewidth=2)
        axes[0, 0].set_title("1. ArcGIS Optical z=17")
        axes[0, 0].axis('off')

        axes[0, 1].imshow(clahe, cmap='gray')
        axes[0, 1].imshow(np.ma.masked_where(edges == 0, edges), cmap='autumn', alpha=0.7)
        axes[0, 1].set_title(f"2. CLAHE + Canny (Circ={c['circle_score']}, Line={c['line_score']})")
        axes[0, 1].axis('off')

        im_dem = axes[1, 0].imshow(elev_tile, cmap='terrain')
        sub_x, sub_y = (c['z17_x'] & 7) * 32 + 16, (c['z17_y'] & 7) * 32 + 16
        axes[1, 0].plot(sub_x, sub_y, 'r+', markersize=14, markeredgewidth=2)
        axes[1, 0].set_title("3. AWS Terrarium DEM z=14")
        plt.colorbar(im_dem, ax=axes[1, 0], fraction=0.046, pad=0.04)
        axes[1, 0].axis('off')

        axes[1, 1].imshow(s2_img)
        s2_x, s2_y = (c['z17_x'] & 15) * 16 + 8, (c['z17_y'] & 15) * 16 + 8
        axes[1, 1].plot(s2_x, s2_y, 'c+', markersize=14, markeredgewidth=2)
        axes[1, 1].set_title("4. ESA Sentinel-2 Cloudless z=13")
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.savefig(f"{BASE}/audits/{cid}.png")
        plt.close(fig)

    summary = {
        "sectors": len(SECTORS),
        "optical_downloaded": len(opt_results),
        "cloud_filtered": cloud_count,
        "optical_clean": clean_count,
        "dem_tiles": dem_ok,
        "civmask_tiles": civ_ok,
        "s2_tiles": s2_ok,
        "total_fused": clean_count + dem_ok + civ_ok + s2_ok,
        "audited_count": len(selected),
        "zoom_count": zoom_count,
        "candidates": selected
    }
    with open(f"{BASE}/candidates_raw.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved candidates_raw.json successfully.")

if __name__ == "__main__":
    main()
