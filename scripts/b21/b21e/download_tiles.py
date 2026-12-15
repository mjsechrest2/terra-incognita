import os
import math
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image
import cv2
import requests

BASE_DIR = "/tmp/terra_v7/b21e"
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
HEADERS = {"User-Agent": UA}

SECTORS = [
    # Djibouti Asal-Ghoubbet / Afar Rift (avoiding TI-B18F-001 at 11.0180, 42.1461 and 19E sectors)
    {"id": "S01", "name": "Djibouti_Ghoubbet_South_DJ", "lat": 11.42, "lon": 42.55},
    {"id": "S02", "name": "Djibouti_Hanle_Rift_DJ", "lat": 11.22, "lon": 42.02},
    {"id": "S03", "name": "Djibouti_LakeAbbe_East_DJ", "lat": 11.18, "lon": 41.82},
    {"id": "S04", "name": "Djibouti_Dikhil_Basalt_DJ", "lat": 10.95, "lon": 42.42},
    {"id": "S05", "name": "Djibouti_AliSabieh_West_DJ", "lat": 11.12, "lon": 42.58},
    {"id": "S06", "name": "Djibouti_Mabla_North_DJ", "lat": 12.18, "lon": 42.95},
    {"id": "S07", "name": "Djibouti_Obock_Plateau_DJ", "lat": 12.12, "lon": 43.18},
    # Eritrea Dankalia
    {"id": "S08", "name": "Eritrea_Dankalia_Assab_W_ER", "lat": 12.75, "lon": 42.48},
    {"id": "S09", "name": "Eritrea_Dankalia_Beilul_ER", "lat": 12.72, "lon": 42.15},
    {"id": "S10", "name": "Eritrea_Dankalia_Rahayta_ER", "lat": 12.52, "lon": 42.88},
    {"id": "S11", "name": "Eritrea_Dankalia_MoussaAli_N_ER", "lat": 12.55, "lon": 42.32},
    {"id": "S12", "name": "Eritrea_Dankalia_AfarRim_ER", "lat": 12.68, "lon": 41.78},
    {"id": "S13", "name": "Eritrea_Dankalia_South_ER", "lat": 12.42, "lon": 42.62},
    # Somaliland Haud / Golis Foothills
    {"id": "S14", "name": "Somaliland_Golis_Borama_W_SO", "lat": 10.12, "lon": 43.05},
    {"id": "S15", "name": "Somaliland_Golis_Zeila_S_SO", "lat": 10.65, "lon": 43.35},
    {"id": "S16", "name": "Somaliland_Golis_Lughaya_SO", "lat": 10.48, "lon": 43.82},
    {"id": "S17", "name": "Somaliland_Golis_Hargeisa_N_SO", "lat": 9.95, "lon": 44.15},
    {"id": "S18", "name": "Somaliland_Golis_Berbera_W_SO", "lat": 10.22, "lon": 44.62},
    {"id": "S19", "name": "Somaliland_Haud_Oodweyne_SO", "lat": 9.85, "lon": 44.95},
    {"id": "S20", "name": "Somaliland_Golis_Sheikh_E_SO", "lat": 9.98, "lon": 45.32},
]

AVOID_POINTS = [
    ("TI-B18F-001", 11.0180, 42.1461),
    ("DJ-ASL-01", 11.7600, 42.3500),
    ("DJ-ASL-02", 11.6900, 42.2100),
    ("DJ-TDJ-03", 11.8800, 42.6800),
    ("DJ-TDJ-04", 11.9600, 42.9800),
    ("DJ-TDJ-05", 11.8200, 42.4900),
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
        assert 9.80 <= s["lat"] <= 12.80, f"Lat out of bounds: {s}"
        assert 41.50 <= s["lon"] <= 45.50, f"Lon out of bounds: {s}"
        for name, alat, alon in AVOID_POINTS:
            d = haversine_km(s["lat"], s["lon"], alat, alon)
            if d < min_d:
                min_d = d
            assert d >= 20.0, f"Sector {s['id']} too close ({d:.2f} km) to {name}"
    print(f"Clearance verified: min distance to avoided targets = {min_d:.2f} km")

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
