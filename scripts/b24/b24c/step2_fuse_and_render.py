import os, math, json, time
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = "/tmp/terra_v7/b24c"
OPT_DIR = os.path.join(BASE_DIR, "tiles_optical")
DEM_DIR = os.path.join(BASE_DIR, "tiles_dem")
CIV_DIR = os.path.join(BASE_DIR, "tiles_civmask")
S2_DIR  = os.path.join(BASE_DIR, "tiles_s2")
Z18_DIR = os.path.join(BASE_DIR, "tiles_z18")
AUDIT_DIR = os.path.join(BASE_DIR, "audits")
ZOOM_DIR = os.path.join(BASE_DIR, "zooms")
for d in [DEM_DIR, CIV_DIR, S2_DIR, Z18_DIR, AUDIT_DIR, ZOOM_DIR]:
    os.makedirs(d, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"}

with open(os.path.join(BASE_DIR, "step1_summary.json")) as f:
    s1 = json.load(f)

top12 = s1["top12"]
sector_lookup = {s["sector_id"]: s for s in s1["sector_scores"]}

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

def fetch_file(url, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
        return True
    for _ in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=15)
            if r.status_code == 200 and len(r.content) > 100:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return True
        except Exception:
            time.sleep(0.4)
    return False

dem_tasks, civ_tasks, s2_tasks = {}, {}, {}
for c in top12:
    cx14, cy14 = deg2num(c["lat"], c["lng"], 14)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = cx14 + dx, cy14 + dy
            dem_tasks[(x, y)] = (
                f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/14/{x}/{y}.png",
                os.path.join(DEM_DIR, f"dem_14_{x}_{y}.png")
            )
            civ_tasks[(x, y)] = (
                f"https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/14/{y}/{x}",
                os.path.join(CIV_DIR, f"civ_14_{x}_{y}.png")
            )
    cx13, cy13 = deg2num(c["lat"], c["lng"], 13)
    s2_tasks[(cx13, cy13)] = (
        f"https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/g/13/{cy13}/{cx13}.jpg",
        os.path.join(S2_DIR, f"s2_13_{cx13}_{cy13}.jpg")
    )

print(f"Downloading {len(dem_tasks)} DEM, {len(civ_tasks)} CivMask, {len(s2_tasks)} S2 tiles...")
with ThreadPoolExecutor(max_workers=16) as ex:
    dem_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), dem_tasks.items()) if ok)
    civ_ok = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), civ_tasks.items()) if ok)
    s2_ok  = sum(1 for ok in ex.map(lambda kv: fetch_file(kv[1][0], kv[1][1]), s2_tasks.items()) if ok)

print(f"Downloaded: DEM={dem_ok}, CivMask={civ_ok}, S2={s2_ok}")

def get_dem_patch(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    fx, fy = deg2num_float(lat, lng, 14)
    arr = np.zeros((3 * 256, 3 * 256), dtype=np.float32)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            p = os.path.join(DEM_DIR, f"dem_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
                elev = (im[:, :, 0] * 256.0 + im[:, :, 1] + im[:, :, 2] / 256.0) - 32768.0
                arr[(dy+1)*256:(dy+2)*256, (dx+1)*256:(dx+2)*256] = elev
    px = int((fx - (cx14 - 1)) * 256)
    py = int((fy - (cy14 - 1)) * 256)
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    elev_c = float(arr[py, px])
    gy, gx = np.gradient(arr, mpp, mpp)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_c = float(np.mean(slope_deg[max(0,py-1):py+2, max(0,px-1):px+2]))
    r_px = max(5, int(300.0 / mpp))
    y0, y1 = max(0, py - r_px), min(arr.shape[0], py + r_px + 1)
    x0, x1 = max(0, px - r_px), min(arr.shape[1], px + r_px + 1)
    tpi_c = elev_c - float(np.mean(arr[y0:y1, x0:x1]))
    crop = arr[max(0,py-48):py+48, max(0,px-48):px+48]
    return elev_c, slope_c, tpi_c, crop

def get_civ_patch(lat, lng):
    cx14, cy14 = deg2num(lat, lng, 14)
    fx, fy = deg2num_float(lat, lng, 14)
    arr = np.zeros((5 * 256, 5 * 256, 4), dtype=np.uint8)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            p = os.path.join(CIV_DIR, f"civ_14_{cx14+dx}_{cy14+dy}.png")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGBA"))
                arr[(dy+2)*256:(dy+3)*256, (dx+2)*256:(dx+3)*256] = im
    px = int((fx - (cx14 - 2)) * 256)
    py = int((fy - (cy14 - 2)) * 256)
    mpp = 156543.03 * math.cos(math.radians(lat)) / (2 ** 14)
    alpha = arr[:, :, 3] > 20
    ys, xs = np.where(alpha)
    if len(ys) == 0:
        wild_km = 5.5
    else:
        dists = np.hypot(xs - px, ys - py) * mpp / 1000.0
        wild_km = float(np.min(dists))
    crop = arr[max(0,py-64):py+64, max(0,px-64):px+64]
    return wild_km, crop

def get_optical_crop(c):
    sid = c["sector_id"]
    s = sector_lookup[sid]
    cx, cy = deg2num(s["lat"], s["lng"], 17)
    mosaic = np.zeros((7 * 256, 7 * 256, 3), dtype=np.uint8)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            p = os.path.join(OPT_DIR, f"{sid}_17_{cx+dx}_{cy+dy}.jpg")
            if os.path.exists(p):
                im = np.array(Image.open(p).convert("RGB"))
                mosaic[(dy+3)*256:(dy+4)*256, (dx+3)*256:(dx+4)*256] = im
    px, py = c["px_x"], c["px_y"]
    x0, x1 = max(0, px - 192), min(mosaic.shape[1], px + 192)
    y0, y1 = max(0, py - 192), min(mosaic.shape[0], py + 192)
    return mosaic[y0:y1, x0:x1]

z18_ok_total = 0
def build_z18_zoom(cid, lat, lng):
    global z18_ok_total
    cx18, cy18 = deg2num(lat, lng, 18)
    fx, fy = deg2num_float(lat, lng, 18)
    mosaic = np.zeros((3 * 256, 3 * 256, 3), dtype=np.uint8)
    z18_here = 0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            x, y = cx18 + dx, cy18 + dy
            p = os.path.join(Z18_DIR, f"{cid}_18_{x}_{y}.jpg")
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/{y}/{x}"
            if fetch_file(url, p):
                z18_ok_total += 1
                z18_here += 1
                im = np.array(Image.open(p).convert("RGB"))
                mosaic[(dy+1)*256:(dy+2)*256, (dx+1)*256:(dx+2)*256] = im
    px = int((fx - (cx18 - 1)) * 256)
    py = int((fy - (cy18 - 1)) * 256)
    crop = mosaic[max(0,py-250):min(768,py+250), max(0,px-250):min(768,px+250)]
    out_p = os.path.join(ZOOM_DIR, f"z18_{cid}.png")
    fig, ax = plt.subplots(figsize=(6, 6), dpi=130)
    ax.imshow(crop)
    h, w = crop.shape[:2]
    ax.axhline(h//2, color="cyan", lw=0.6, alpha=0.6)
    ax.axvline(w//2, color="cyan", lw=0.6, alpha=0.6)
    mpp18 = 156543.03 * math.cos(math.radians(lat)) / (2 ** 18)
    bar_px = 50.0 / mpp18
    ax.plot([20, 20 + bar_px], [h - 25, h - 25], color="yellow", lw=3)
    ax.text(20, h - 32, f"50 m ({mpp18:.2f} m/px)", color="yellow", fontsize=8, fontweight="bold")
    ax.set_title(f"{cid} z=18 ({z18_here}/9) | {lat:.6f}, {lng:.6f}", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.tight_layout(pad=0.3)
    plt.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p, z18_here

audited_candidates = []
for idx, c in enumerate(top12, 1):
    cid = f"C{idx:02d}"
    lat, lng = c["lat"], c["lng"]
    elev, slope, tpi, dem_crop = get_dem_patch(lat, lng)
    wild_km, civ_crop = get_civ_patch(lat, lng)
    opt_crop = get_optical_crop(c)
    cx13, cy13 = deg2num(lat, lng, 13)
    s2_path = os.path.join(S2_DIR, f"s2_13_{cx13}_{cy13}.jpg")
    s2_img = np.array(Image.open(s2_path).convert("RGB")) if os.path.exists(s2_path) else np.zeros((256,256,3), dtype=np.uint8)
    s2_mean = float(np.mean(s2_img))
    z18_path, z18_here = build_z18_zoom(cid, lat, lng)

    audit_path = os.path.join(AUDIT_DIR, f"audit_{cid}.png")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5), dpi=120)
    axes[0, 0].imshow(opt_crop)
    axes[0, 0].axhline(opt_crop.shape[0]//2, color="lime", lw=0.7, alpha=0.7)
    axes[0, 0].axvline(opt_crop.shape[1]//2, color="lime", lw=0.7, alpha=0.7)
    axes[0, 0].set_title(f"Optical z=17 ({c['sector_id']}) | score={c['score']}", fontsize=9)
    axes[0, 0].axis("off")

    im_dem = axes[0, 1].imshow(dem_crop, cmap="terrain")
    axes[0, 1].set_title(f"DEM z=14 | {elev:.1f}m ASL, {slope:.1f} deg, TPI {tpi:+.2f}m", fontsize=9)
    axes[0, 1].axis("off")
    plt.colorbar(im_dem, ax=axes[0, 1], fraction=0.046, pad=0.04)

    axes[1, 0].imshow(civ_crop)
    wild_str = ">5.0 km" if wild_km > 5.0 else f"{wild_km:.2f} km"
    axes[1, 0].set_title(f"CivMask z=14 | Wild dist: {wild_str}", fontsize=9)
    axes[1, 0].set_facecolor("#1e1e1e")

    axes[1, 1].imshow(s2_img)
    axes[1, 1].set_title(f"ESA S2 Cloudless z=13 | mean={s2_mean:.1f}", fontsize=9)
    axes[1, 1].axis("off")

    fig.suptitle(f"{cid} | {c['region']} | {lat:.6f}, {lng:.6f}", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(audit_path, dpi=120)
    plt.close(fig)

    rec = {
        **c,
        "cid": cid,
        "elev_m": round(elev, 1),
        "slope_deg": round(slope, 1),
        "tpi_m": round(tpi, 2),
        "wild_km": round(wild_km, 2),
        "wild_str": wild_str,
        "s2_mean": round(s2_mean, 1),
        "z18_tiles": z18_here,
        "audit_png": audit_path,
        "z18_png": z18_path,
    }
    audited_candidates.append(rec)
    print(f"{cid}: {lat:.6f}, {lng:.6f} | elev={elev:.1f}m slope={slope:.1f}d tpi={tpi:+.2f}m wild={wild_str} s2={s2_mean:.1f} z18={z18_here}/9")

fusion_counts = {
    "optical_z17_clean": s1["optical_clean"],
    "optical_z17_clouds": s1["optical_clouds"],
    "optical_z18_tiles": z18_ok_total,
    "dem_tiles": dem_ok,
    "civmask_tiles": civ_ok,
    "s2_tiles": s2_ok,
    "total_fused": s1["optical_clean"] + z18_ok_total + dem_ok + civ_ok + s2_ok,
    "audited_count": len(audited_candidates),
    "z18_zoom_count": len(audited_candidates),
}
with open(os.path.join(BASE_DIR, "step2_candidates.json"), "w") as f:
    json.dump({"counts": fusion_counts, "candidates": audited_candidates}, f, indent=2)
print("Counts:", fusion_counts)
