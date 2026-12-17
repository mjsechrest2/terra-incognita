# Terra Incognita — Methodology & Scientific Limitations

## 1. Sensor Sources & Attribution
| Channel | Provider / Product | Typical Zoom | Licensing / Attribution Note |
| --- | --- | --- | --- |
| Optical RGB | Esri ArcGIS World Imagery | `z=16–17` | Subject to Esri Terms of Use; tiles are referenced/thumbnail-audited, not redistributed as bulk rasters. |
| Elevation (DEM) | AWS Open Data Terrain Tiles (Terrarium PNG) | `z=14` | Attribution required per upstream DEM sources (SRTM, GMTED, regional datasets). |
| Transportation Mask | Esri ArcGIS World Transportation | `z=14` | Reference layer only; absence of alpha pixels means **no mapped features detected**, not proof of pristine wilderness. |
| Cross-Source Composite | EOX Sentinel-2 Cloudless 2021 (`s2cloudless-2021_3857`) | `z=13` | Composite product (not multi-date temporal proof). Contains modified Copernicus Sentinel data. |

## 2. Missing-Sensor Semantics
- Missing DEM never defaults to `0 m` elevation or `0°` slope. Missing terrain fields are recorded as `null` (`status: "UNAVAILABLE"`).
- The cave/karst detector requires valid DEM data for terrain confirmation.
- Missing transportation tiles produce `status: "TILE_UNAVAILABLE"` (never a sentinel `9999 m` wilderness distance).
- Missing Sentinel-2 tiles produce `"S2-2021: UNAVAILABLE"` on forensic sheets (never `"S2-Verified"`).

## 3. Scoring & Grading Policy
- `sector_anomaly_score` (renamed from legacy `rarity_z`) is a weighted sector-relative MAD deviation score across 18 visual/spectral/frequency/DEM features. It is **not** a standard-normal z-score, **not** calibrated to archaeological probability, and subject to multiple-comparison effects when taking per-sector maxima.
- Legacy CV scores exceeding `100` are preserved in the canonical registry and explicitly flagged `LEGACY_UNBOUNDED_SCORE_GT_100`.
- Priority grades (`A+` through `D`) indicate **human investigation priority only**, never certainty of archaeological or geological authenticity.

## 4. Human Verification Hierarchy
Supported `verification_status` values:
1. `MACHINE_DETECTED`
2. `AUTOMATED_REVIEWED`
3. `HUMAN_REVIEW_PENDING`
4. `HUMAN_REVIEWED`
5. `INDEPENDENTLY_REVIEWED`
6. `FIELD_VERIFIED`
7. `DATED_OR_CHARACTERIZED`
8. `REJECTED`
9. `INCONCLUSIVE`
10. `NEGATIVE_CONTROL`

No automated detector or VLM triage step may assign archaeological age, cultural identity, historical function, or `FIELD_VERIFIED` status.

## 5. Known Limitations
- Historical B1–B82 cumulative scan counts are reported as `HISTORICAL_UNVERIFIED_PENDING_FULL_LEDGER` until reconstructed from a single raw tile ledger.
- Rejection rate (`rejected_candidates / audited_candidates * 100`) measures screening selectivity, **not** detection accuracy, precision, or recall.
- Adaptive hotspot expansion introduces geographic discovery bias; `frontier_queue.py` now mixes `ADAPTIVE`, `INDEPENDENT_STRATIFIED`, and `RANDOM_CONTROL` sampling with deterministic seeds.
