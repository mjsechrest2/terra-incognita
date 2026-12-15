# Terra Incognita (v7.9) — Multi-Sensor Global Anomaly & Archaeological Discovery Portal

**Live Portal:** https://mjsechrest2.github.io/terra-incognita/

Terra Incognita is an autonomous 6-channel orbital forensic discovery engine and interactive WebGIS/3D terrain portal scanning uncharted arid, volcanic, karst, and high-altitude frontier sectors worldwide.

## Cumulative Audit Totals (v7.9 — Batches 1–21)
- **Global Coverage:** **1,040** frontier sectors | **63,214** fused multi-sensor tiles (`50,302` ArcGIS World_Imagery optical `z=16–17` + `5,301` AWS Terrarium DEM `z=14` + `6,570` ArcGIS World_Transportation CivMask `z=14` + `1,041` ESA Sentinel-2 Cloudless `z=13`)
- **Graded Registry:** **615** visually audited candidates → **51 active graded finds** (`35` Top Showcase `A+`–`A-`: `11` A+, `9` A, `15` A-; `16` secondary `B+`–`B-`: `10` B+, `4` B, `2` B-) + **1 Calibration Control (`D`)** + **563 documented rejections** (**91.5% cumulative rigor**)

## 6-Channel Fusion & Verification Architecture
1. **High-Res Optical (`z=16–18`):** ArcGIS World_Imagery with HSV White-Cloud Rejection Gate
2. **3D Elevation & TPI (`z=14`):** AWS Terrarium DEM (`slope`, `TPI`, elevation ASL)
3. **Civilization Auto-Exclusion (`z=14`):** ArcGIS World_Transportation distance transform (`wild_km`)
4. **Multi-Detector CV:** Pit/Skylight BlackHat + Hough Wall/Kite Anisotropy + Radial Stone-Ring
5. **OOD Statistical Rarity:** 18-D sector-relative MAD z-score ranker
6. **Cross-Sensor Persistence (`z=13`):** ESA Copernicus Sentinel-2 Cloudless verification
