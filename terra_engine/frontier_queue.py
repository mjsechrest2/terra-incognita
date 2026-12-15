"""Adaptive 'Follow-the-Signal' Frontier Queue for Terra Incognita v4.0."""
import json
import math
import os


# High-yield A+/A/A- seed anchors for adaptive spatial expansion
HOTSPOT_ANCHORS = [
    {"id": "TI-B2-001", "name": "Jordan_BlackDesert_Wisad", "lat": 31.9496, "lng": 37.4523, "z": 17, "mode": "arch", "yield": 1.0},
    {"id": "TI-B4-001", "name": "Jordan_Burqu_Badia", "lat": 32.6178, "lng": 37.9448, "z": 17, "mode": "arch", "yield": 0.95},
    {"id": "TI-B6-001", "name": "Australia_Nullarbor_South", "lat": -31.5325, "lng": 128.8680, "z": 16, "mode": "cave", "yield": 0.92},
    {"id": "TI-B2-002", "name": "Oman_Dhofar_Karst", "lat": 17.2846, "lng": 54.6779, "z": 16, "mode": "cave", "yield": 0.88},
    {"id": "TI-B4-002", "name": "Iceland_Odadahraun_Lava", "lat": 65.0786, "lng": -16.8150, "z": 16, "mode": "cave", "yield": 0.85},
    {"id": "TI-B3-002", "name": "Chile_Tarapaca_Desert", "lat": -19.6228, "lng": -69.9185, "z": 17, "mode": "arch", "yield": 0.85},
]

# Virgin frontier sectors across high-probability global archaeological & karst belts
VIRGIN_FRONTIERS = [
    # Adaptive Follow-the-Signal Rings (offset ~4-8 km from confirmed A+/A/A- finds)
    {"name": "B7_Jordan_Wisad_NE_Ring", "lat": 31.985, "lng": 37.505, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B7_Jordan_Burqu_SE_Ring", "lat": 32.575, "lng": 38.010, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B7_Jordan_Harrat_Sham_N", "lat": 32.220, "lng": 37.680, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B7_Nullarbor_West_Karst", "lat": -31.495, "lng": 128.780, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B7_Nullarbor_East_Doline", "lat": -31.565, "lng": 128.960, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B7_Nullarbor_Mundrabilla", "lat": -31.680, "lng": 127.850, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B7_Oman_Dhofar_Plateau_E", "lat": 17.310, "lng": 54.725, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B7_Iceland_Askja_North", "lat": 65.130, "lng": -16.740, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B7_Chile_Tarapaca_South", "lat": -19.690, "lng": -69.880, "z": 17, "mode": "arch", "radius": 3},
    # Brand-New Unexplored Global Frontiers
    {"name": "B7_Saudi_Khaybar_Gates_E", "lat": 25.735, "lng": 39.885, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B7_Saudi_Harrat_Rahat_N", "lat": 24.185, "lng": 39.820, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B7_Saudi_Harrat_Ithnayn", "lat": 26.520, "lng": 40.180, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B7_Mauritania_Adrar_N", "lat": 20.920, "lng": -11.480, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B7_Mauritania_Richat_Rim", "lat": 21.180, "lng": -11.340, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B7_Chad_Ennedi_Plateau", "lat": 17.145, "lng": 21.820, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B7_Algeria_Tassili_N", "lat": 25.420, "lng": 9.150, "z": 16, "mode": "arch", "radius": 3},
    {"name": "B7_Peru_Palpa_HighDesert", "lat": -14.585, "lng": -75.235, "z": 17, "mode": "arch", "radius": 3},
    {"name": "B7_Oman_Selma_Karst", "lat": 22.845, "lng": 59.115, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B7_Mexico_Yucatan_Interior", "lat": 20.635, "lng": -89.240, "z": 16, "mode": "cave", "radius": 3},
    {"name": "B7_Somalia_Nugaal_Karst", "lat": 8.420, "lng": 48.610, "z": 16, "mode": "cave", "radius": 3},
]


def expand_hotspot_ring(anchor, ring_index=1, num_points=6, step_km=6.0):
    """Generates unexplored ring sectors around an A+/A/A- discovery."""
    sectors = []
    dist_km = step_km * ring_index
    dlat_deg = dist_km / 111.32
    dlng_deg = dist_km / (111.32 * max(0.2, math.cos(math.radians(anchor["lat"]))))
    for k in range(num_points):
        angle = (2.0 * math.pi * k) / num_points + (ring_index * 0.35)
        lat = round(anchor["lat"] + dlat_deg * math.sin(angle), 5)
        lng = round(anchor["lng"] + dlng_deg * math.cos(angle), 5)
        sectors.append({
            "name": f"AUTO_{anchor['name']}_R{ring_index}_P{k}",
            "lat": lat,
            "lng": lng,
            "z": anchor["z"],
            "mode": anchor["mode"],
            "radius": 3,
            "parent_anchor": anchor["id"],
        })
    return sectors


def get_sectors_for_shard(shard_id=0, total_shards=1, state_path=None):
    """Assigns sectors to a GitHub Actions matrix shard, prioritizing adaptive rings + virgin frontiers."""
    scanned = set()
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path, "r") as f:
                scanned = set(json.load(f).get("scanned_sectors", []))
        except Exception:
            pass

    pool = [s for s in VIRGIN_FRONTIERS if s["name"] not in scanned]
    if len(pool) < total_shards:
        # Dynamically expand rings around A+/A/A- anchors
        for ring in range(1, 5):
            for anchor in HOTSPOT_ANCHORS:
                for sec in expand_hotspot_ring(anchor, ring_index=ring):
                    if sec["name"] not in scanned:
                        pool.append(sec)
            if len(pool) >= total_shards * 2:
                break

    if total_shards <= 1:
        return pool
    return [s for i, s in enumerate(pool) if i % total_shards == shard_id]
