import os
import math
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image
import cv2
import requests

BASE_DIR = "/tmp/terra_v7/b22e"
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
HEADERS = {"User-Agent": UA}

SECTORS = [
    # Mauritania Adrar / Tagant (5)
    {"id": "S01", "name": "Mauritania_Adrar_Ouadane_E_MR", "lat": 20.85, "lon": -11.35},
    {"id": "S02", "name": "Mauritania_Adrar_Chinguetti_S_MR", "lat": 20.22, "lon": -12.38},
    {"id": "S03", "name": "Mauritania_Adrar_Aouelloul_W_MR", "lat": 20.28, "lon": -12.88},
    {"id": "S04", "name": "Mauritania_Tagant_Tidjikja_NE_MR", "lat": 18.75, "lon": -11.05},
    {"id": "S05", "name": "Mauritania_Tagant_Tichit_W_MR", "lat": 18.42, "lon": -10.45},
    # Niger Air / Termit (5)
    {"id": "S06", "name": "Niger_Air_Iferouane_NW_NE", "lat": 19.22, "lon": 8.15},
    {"id": "S07", "name": "Niger_Air_Agalak_Central_NE", "lat": 18.48, "lon": 8.38},
    {"id": "S08", "name": "Niger_Air_Baguezane_E_NE", "lat": 17.75, "lon": 9.18},
    {"id": "S09", "name": "Niger_Termit_Massif_North_NE", "lat": 16.18, "lon": 11.32},
    {"id": "S10", "name": "Niger_Termit_Massif_South_NE", "lat": 15.72, "lon": 11.18},
    # Chad Tibesti / Ennedi (5)
    {"id": "S11", "name": "Chad_Ennedi_Fada_W_TD", "lat": 17.18, "lon": 21.12},
    {"id": "S12", "name": "Chad_Ennedi_Archei_S_TD", "lat": 16.62, "lon": 21.78},
    {"id": "S13", "name": "Chad_Ennedi_Mourdi_N_TD", "lat": 17.88, "lon": 21.65},
    {"id": "S14", "name": "Chad_Tibesti_Bardai_NE_TD", "lat": 21.48, "lon": 17.25},
    {"id": "S15", "name": "Chad_Tibesti_Zouar_SE_TD", "lat": 20.32, "lon": 16.75},
    # Libya Messak / Fezzan (5)
    {"id": "S16", "name": "Libya_Messak_Tilizaghen_LY", "lat": 25.88, "lon": 12.18},
    {"id": "S17", "name": "Libya_Messak_Matkhandoush_LY", "lat": 25.42, "lon": 11.98},
    {"id": "S18", "name": "Libya_Messak_InHagalas_S_LY", "lat": 24.88, "lon": 11.22},
    {"id": "S19", "name": "Libya_Fezzan_Murzuq_Rim_N_LY", "lat": 26.22, "lon": 13.45},
    {"id": "S20", "name": "Libya_Fezzan_Tadrart_E_LY", "lat": 25.18, "lon": 10.68},
]

AVOID_18E_20E = [
    # 18E sectors
    ("18E-MR-ADR-01", 20.92, -12.68), ("18E-MR-ADR-02", 20.58, -11.95),
    ("18E-MR-ADR-03", 21.08, -11.55), ("18E-MR-TAG-04", 18.65, -11.42),
    ("18E-MR-TAG-05", 18.18, -11.88),
    ("18E-NE-AIR-01", 19.45, 8.75), ("18E-NE-AIR-02", 18.92, 9.15),
    ("18E-NE-AIR-03", 18.45, 8.95), ("18E-NE-AIR-04", 17.95, 8.65),
    ("18E-NE-AIR-05", 17.55, 8.35),
    ("18E-TD-ENN-01", 17.25, 21.65), ("18E-TD-ENN-02", 16.85, 22.15),
    ("18E-TD-ENN-03", 17.55, 21.15), ("18E-TD-TIB-04", 20.85, 17.45),
    ("18E-TD-TIB-05", 21.25, 16.55),
    ("18E-LY-MES-01", 26.15, 12.15), ("18E-LY-MES-02", 25.65, 11.75),
    ("18E-LY-MES-03", 25.15, 11.45), ("18E-LY-FEZ-04", 26.48, 13.05),
    ("18E-LY-FEZ-05", 24.85, 10.35),
    # 20E sectors
    ("20E-S11", 26.15, 8.65), ("20E-S12", 25.65, 7.95), ("20E-S13", 24.75, 9.75),
    ("20E-S14", 25.35, 4.45), ("20E-S15", 23.45, 6.15), ("20E-S16", 22.65, 4.35),
    ("20E-S17", 21.75, 5.85), ("20E-S18", 32.65, 10.22), ("20E-S19", 32.15, 10.55),
    ("20E-S20", 33.38, 9.85),
]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def verify_clearance():
    min_d = 9999.0
    for s in SECTORS:
        for name, alat, alon in AVOID_18E_20E:
            d = haversine_km(s["lat"], s["lon"], alat, alon)
            if d < min_d:
                min_d = d
            assert d >= 25.0, f"Sector {s['id']} too close ({d:.2f} km) to {name}"
    print(f"Clearance verified: min distance to 18E/20E sectors = {min_d:.2f} km")

def deg2num(lat_deg, lon_deg, zoom):
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile

def num2deg(xtile, ytile, zoom):
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg

def download_tile(url, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
        return True, out_path
    for _ in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
            if r.status_code == 200 and len(r.content) > 100:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return True, out_path
        except Exception:
            time.sleep(0.3)
    return False, out_path

def is_cloud_tile(img_path):
    try:
        arr = np.array(Image.open(img_path).convert("RGB"))
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        v = hsv[:, :, 2].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)
        white_frac = np.mean((v > 235) & (s < 25))
        if white_frac > 0.55:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            grad_mean = float(np.mean(np.sqrt(gx**2 + gy**2)))
            if grad_mean < 12.0:
                return True
        return False
    except Exception:
        return True

def main():
    verify_clearance()
    for d in ["tiles_opt", "tiles_dem", "tiles_civ", "tiles_s2", "audits", "zooms"]:
        os.makedirs(f"{BASE_DIR}/{d}", exist_ok=True)

    opt_tasks = []
    dem_coords = set()
    civ_coords = set()
    s2_coords = set()

    for sec in SECTORS:
        cx, cy = deg2num(sec["lat"], sec["lon"], 17)
        sec["cx"], sec["cy"] = cx, cy
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                x17, y17 = cx + dx, cy + dy
                url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/17/{y17}/{x17}"
                out = f"{BASE_DIR}/tiles_opt/17_{x17}_{y17}.jpg"
                opt_tasks.append((sec["id"], x17, y17, url, out))
                x14, y14 = x17 // 8, y17 // 8
                dem_coords.add((x14, y14))
                civ_coords.add((x14, y14))
                x13, y13 = x17 // 16, y17 // 16
                s2_coords.add((x13, y13))
        cx14, cy14 = cx // 8, cy // 8
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                civ_coords.add((cx14 + dx, cy14 + dy))

    print(f"Queued: opt={len(opt_tasks)}, dem={len(dem_coords)}, civ={len(civ_coords)}, s2={len(s2_coords)}")

    opt_ok = 0
    cloud_tiles = 0
    cloud_paths = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(download_tile, url, out) for (_, _, _, url, out) in opt_tasks]
        for fut in as_completed(futs):
            ok, path = fut.result()
            if ok:
                opt_ok += 1
                if is_cloud_tile(path):
                    cloud_tiles += 1
                    cloud_paths.append(os.path.basename(path))

    dem_ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [
            ex.submit(
                download_tile,
                f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/14/{x}/{y}.png",
                f"{BASE_DIR}/tiles_dem/14_{x}_{y}.png",
            )
            for (x, y) in dem_coords
        ]
        for fut in as_completed(futs):
            if fut.result()[0]:
                dem_ok += 1

    civ_ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [
            ex.submit(
                download_tile,
                f"https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/14/{y}/{x}",
                f"{BASE_DIR}/tiles_civ/14_{x}_{y}.png",
            )
            for (x, y) in civ_coords
        ]
        for fut in as_completed(futs):
            if fut.result()[0]:
                civ_ok += 1

    s2_ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [
            ex.submit(
                download_tile,
                f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/GoogleMapsCompatible/13/{y}/{x}.jpg",
                f"{BASE_DIR}/tiles_s2/13_{x}_{y}.jpg",
            )
            for (x, y) in s2_coords
        ]
        for fut in as_completed(futs):
            if fut.result()[0]:
                s2_ok += 1

    stats = {
        "sectors": len(SECTORS),
        "optical_downloaded": opt_ok,
        "cloud_tiles": cloud_tiles,
        "optical_clear": opt_ok - cloud_tiles,
        "dem_tiles": dem_ok,
        "civ_tiles": civ_ok,
        "s2_tiles": s2_ok,
        "total_fused": opt_ok + dem_ok + civ_ok + s2_ok,
        "cloud_paths": cloud_paths,
    }
    with open(f"{BASE_DIR}/download_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("DOWNLOAD STATS:", json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
