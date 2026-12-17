# Terra Incognita — Full Technical, Scientific & Research Readiness Audit Report

**Branch:** `feat/research-readiness-audit`  
**Base Commit:** `a1d9bf2` (`SWARM v12.21`, 198 historical archive entries)  
**Canonical Registry Version:** `v12.21-canonical-1`

## 1. Critical Defects Corrected
1. **Single Authoritative Registry (`data/registry/registry.json`)**: Reconciled legacy GeoJSON (`198` features), KML (`198` placemarks), and stale embedded `docs/index.html` `AI_DETECTIONS` (`97` records — **`101` records were missing from the live website!**). All public formats (`geojson`, `kml`, `csv`, `json`, `stats.json`, `manifest.json`) are now generated from one canonical source.
2. **Hardcoded / Impossible Statistics Eliminated**: Removed hardcoded UI labels (`All Registry Entries (96)`, `Top Showcase A+ to A- (83)`, `Grade A- Only (36)`, `All Graded (69)`) and replaced with runtime-computed counts from `data/stats.json`. Historical B1–B82 scan totals are explicitly labeled `HISTORICAL_UNVERIFIED_PENDING_FULL_LEDGER` rather than presented as raw-ledger measurements.
3. **Website Architecture Overhaul (`docs/index.html`)**: Removed the duplicated 97-record hardcoded JS array (~407 KB removed) and switched to runtime fetching of `data/registry.json` and `data/stats.json`. Fixed clipboard copy to report honest failures.
4. **Deployment Consolidation**: Removed the broken competing GitHub Pages deploy from `orbital_fusion_sweep.yml` (which attempted `cp index.html _site/index.html` from a non-existent root file) and gated `pages.yml` behind registry validation + `pytest`.
5. **VLM Fail-Safe (`terra_engine/vlm_triage.py`)**: Missing `GEMINI_API_KEY`, missing image, timeout, HTTP error, or invalid JSON now strictly returns `verdict: "REVIEW_REQUIRED"` (never `ACCEPT`). Heuristic scores are separated under `heuristic_assessment`. Prompt restricts assessment to visible morphology.
6. **Candidate-Specific Image Binding**: Removed `imgs[0]` montage reuse in `orbital_fusion_sweep.yml` and added `render_candidate_sheet()` in `fusion_engine_v5.py`.
7. **Missing-Sensor Honesty (`terra_engine/fusion_engine_v5.py`)**: Missing DEM returns `None` (no silent `0 m`/`0°` slope/TPI); cave detector requires valid DEM. Missing road mask returns `TILE_UNAVAILABLE` / `NO_MAPPED_FEATURES` (no `9999 m` wilderness sentinel). Sentinel-2 caption displays `S2-2021: UNAVAILABLE` when blank (never `S2-Verified`).
8. **Score Naming & Imports**: Renamed `rarity_z` → `sector_anomaly_score`. Replaced hardcoded `/tmp/terra_v5/engine` import in `fusion_engine_v6.py` with package-relative import. Replaced `Google-Agent` User-Agent with honest `TerraIncognitaResearchPipeline/2.0`.
9. **Database & Exporter Repairs**: Updated `terra_engine/db.py` with thread lock, migrations, `(source, z, x, y, dataset_version)` key, retryable `FAILED`/`INCOMPLETE` statuses, and `review_history`. Upgraded `terra_engine/export_gis.py` to canonical schema with safe CDATA terminator escaping (`]]>`) and unified CSV export.
10. **Balanced Sampling (`terra_engine/frontier_queue.py`)**: Added `INDEPENDENT_STRATIFIED` and `RANDOM_CONTROL` sampling strata with deterministic seeds and strict error raising on malformed state files.

## 2. Before-and-After Registry Statistics
| Metric | Pre-Audit State | Canonical Post-Audit (`v12.21-canonical-1`) |
| --- | --- | --- |
| GeoJSON features | `198` (header wrongly said `134`) | `198` (generated from canonical registry) |
| KML placemarks | `198` | `198` (safe XML/CDATA escaping) |
| Website `AI_DETECTIONS` | `97` (`101` missing!) | `198` (loaded dynamically from `data/registry.json`) |
| Active candidates / Negative controls | Conflicting (`96` / `103` / `134` / `135`) | `197` active / `1` negative control (`TI-B1-CTRL`) |
| Human-reviewed / Field-verified | Implied as "verified" | `0` human-reviewed / `0` field-verified (honest baseline) |
| Legacy records flagged `EMPTY_NOTES` | `13` silent | `13` preserved & flagged |
| Legacy records flagged `LEGACY_UNBOUNDED_SCORE_GT_100` | Unflagged | `82` preserved & flagged |
| Duplicate snapshot archives (`v100`–`v108`) | Identical SHA-256 `407692a25db9` | Preserved untouched & documented in `history/historical_snapshot_audit.json` |

## 3. Unresolved Issues & Expert Decisions Needed
- **Local thumbnail backfill**: `135` legacy pre-B75 entries carry `MISSING_LOCAL_THUMBNAIL` (remote ArcGIS fallback exists, but provider licensing prohibits bulk redistribution without review).
- **Historical tile ledger reconstruction**: Cumulative B1–B82 scan totals cannot be independently audited from raw tile logs until future sweeps populate `terra_engine/ledger.py` and `terra_engine/db.py`.
- **Heritage authority consultation**: Sensitive site coordinates should be reviewed by regional archaeologists before transitioning from `STANDARD_PUBLIC` to `PUBLIC_GENERALIZED` or `RESTRICTED_PRECISE`.
- **Labeled benchmark corpus**: Populate independent positive/negative control ground-truth datasets to publish calibrated precision/recall/F1 curves via `terra_engine/validation.py`.
