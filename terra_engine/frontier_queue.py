"""Balanced Frontier Queue mixing adaptive, independent stratified, and randomized control sectors."""
import json
import math
import os
import random

# Seed anchors for adaptive expansion (tagged explicitly as ADAPTIVE to track discovery bias)
HOTSPOT_ANCHORS = [
    {"id": "TI-B2-001", "name": "Jordan_BlackDesert_Wisad", "lat": 31.9496, "lng": 37.4523, "z": 17, "mode": "arch", "yield": 1.0},
    {"id": "TI-B4-001", "name": "Jordan_Burqu_Badia", "lat": 32.6178, "lng": 37.9448, "z": 17, "mode": "arch", "yield": 0.95},
    {"id": "TI-B6-001", "name": "Australia_Nullarbor_South", "lat": -31.5325, "lng": 128.8680, "z": 16, "mode": "cave", "yield": 0.92},
    {"id": "TI-B2-002", "name": "Oman_Dhofar_Karst", "lat": 17.2846, "lng": 54.6779, "z": 16, "mode": "cave", "yield": 0.88},
    {"id": "TI-B4-002", "name": "Iceland_Odadahraun_Lava", "lat": 65.0786, "lng": -16.8150, "z": 16, "mode": "cave", "yield": 0.85},
    {"id": "TI-B3-002", "name": "Chile_Tarapaca_Desert", "lat": -19.6228, "lng": -69.9185, "z": 17, "mode": "arch", "yield": 0.85},
]

# Geological strata for independent stratified sampling (reduces confirmation bias)
GEOLOGICAL_STRATA = [
    {"stratum": "basalt_harrat", "lat_range": (21.5, 27.5), "lon_range": (37.0, 42.5), "z": 17, "mode": "arch"},
    {"stratum": "karst_carbonate", "lat_range": (-32.5, -30.5), "lon_range": (125.0, 130.0), "z": 16, "mode": "cave"},
    {"stratum": "arid_alluvial", "lat_range": (18.0, 23.0), "lon_range": (-12.5, -8.0), "z": 16, "mode": "arch"},
    {"stratum": "low_yield_control", "lat_range": (28.0, 31.0), "lon_range": (43.0, 46.0), "z": 16, "mode": "arch"},
]

VIRGIN_FRONTIERS = [
    {"name": "B7_Jordan_Wisad_NE_Ring", "lat": 31.985, "lng": 37.505, "z": 17, "mode": "arch", "radius": 3, "sampling_strategy": "ADAPTIVE"},
    {"name": "B7_Jordan_Burqu_SE_Ring", "lat": 32.575, "lng": 38.010, "z": 17, "mode": "arch", "radius": 3, "sampling_strategy": "ADAPTIVE"},
    {"name": "B7_Nullarbor_West_Karst", "lat": -31.495, "lng": 128.780, "z": 16, "mode": "cave", "radius": 3, "sampling_strategy": "ADAPTIVE"},
    {"name": "B7_Oman_Dhofar_Plateau_E", "lat": 17.310, "lng": 54.725, "z": 16, "mode": "cave", "radius": 3, "sampling_strategy": "ADAPTIVE"},
    {"name": "B7_Iceland_Askja_North", "lat": 65.130, "lng": -16.740, "z": 16, "mode": "cave", "radius": 3, "sampling_strategy": "ADAPTIVE"},
    {"name": "B7_Chile_Tarapaca_South", "lat": -19.690, "lng": -69.880, "z": 17, "mode": "arch", "radius": 3, "sampling_strategy": "ADAPTIVE"},
    {"name": "B7_Mauritania_Adrar_N", "lat": 20.920, "lng": -11.480, "z": 16, "mode": "arch", "radius": 3, "sampling_strategy": "INDEPENDENT_STRATIFIED"},
    {"name": "B7_Chad_Ennedi_Plateau", "lat": 17.145, "lng": 21.820, "z": 16, "mode": "arch", "radius": 3, "sampling_strategy": "INDEPENDENT_STRATIFIED"},
    {"name": "B7_Algeria_Tassili_N", "lat": 25.420, "lng": 9.150, "z": 16, "mode": "arch", "radius": 3, "sampling_strategy": "INDEPENDENT_STRATIFIED"},
    {"name": "B7_Peru_Palpa_HighDesert", "lat": -14.585, "lng": -75.235, "z": 17, "mode": "arch", "radius": 3, "sampling_strategy": "INDEPENDENT_STRATIFIED"},
    {"name": "B7_Oman_Selma_Karst", "lat": 22.845, "lng": 59.115, "z": 16, "mode": "cave", "radius": 3, "sampling_strategy": "INDEPENDENT_STRATIFIED"},
    {"name": "B7_Mexico_Yucatan_Interior", "lat": 20.635, "lng": -89.240, "z": 16, "mode": "cave", "radius": 3, "sampling_strategy": "INDEPENDENT_STRATIFIED"},
    {"name": "B7_Somalia_Nugaal_Karst", "lat": 8.420, "lng": 48.610, "z": 16, "mode": "cave", "radius": 3, "sampling_strategy": "INDEPENDENT_STRATIFIED"},
]


def load_scan_state(state_path):
    """Load persisted frontier scan state. Raises ValueError on malformed JSON (never silent)."""
    if not state_path or not os.path.exists(state_path):
        return set()
    with open(state_path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed frontier state file {state_path}: {e}") from e
    if not isinstance(data, dict) or not isinstance(data.get("scanned_sectors", []), list):
        raise ValueError(f"Invalid frontier state schema in {state_path}")
    return set(data.get("scanned_sectors", []))


def generate_stratified_sectors(seed=42, per_stratum=2):
    rng = random.Random(seed)
    out = []
    for st in GEOLOGICAL_STRATA:
        for i in range(per_stratum):
            lat = round(rng.uniform(*st["lat_range"]), 5)
            lng = round(rng.uniform(*st["lon_range"]), 5)
            strategy = "RANDOM_CONTROL" if st["stratum"] == "low_yield_control" else "INDEPENDENT_STRATIFIED"
            out.append({
                "name": f"STRAT_{st['stratum']}_S{seed}_{i}",
                "lat": lat,
                "lng": lng,
                "z": st["z"],
                "mode": st["mode"],
                "radius": 2,
                "stratum": st["stratum"],
                "sampling_strategy": strategy,
                "sampling_seed": seed,
            })
    return out


def expand_hotspot_ring(anchor, ring_index=1, num_points=6, step_km=6.0):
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
            "sampling_strategy": "ADAPTIVE",
        })
    return sectors


def summarize_sampling_balance(sectors):
    counts = {}
    for s in sectors:
        key = s.get("sampling_strategy", "UNKNOWN")
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    return {
        "total_sectors": total,
        "by_strategy": counts,
        "independent_or_control_pct": round(
            100.0 * (counts.get("INDEPENDENT_STRATIFIED", 0) + counts.get("RANDOM_CONTROL", 0)) / max(1, total), 1
        ),
    }


def get_sectors_for_shard(shard_id=0, total_shards=1, state_path=None, seed=42):
    """Assigns sectors balancing adaptive, independent stratified, and randomized control strata."""
    scanned = load_scan_state(state_path)
    pool = [s for s in VIRGIN_FRONTIERS if s["name"] not in scanned]
    pool.extend([s for s in generate_stratified_sectors(seed=seed, per_stratum=2) if s["name"] not in scanned])

    if len(pool) < total_shards:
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
