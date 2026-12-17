# Terra Incognita

Research-oriented multi-sensor satellite anomaly discovery and verification platform.

> **Scientific Integrity Notice**: Terra Incognita surfaces *unverified orbital anomalies* for human investigation. Automated scores, VLM triage, and satellite composites do **not** constitute archaeological confirmation, dating, cultural attribution, or field verification.

## Authoritative Registry Snapshot (`v12.21-canonical-1`)
All registry counts below are generated deterministically from [`data/registry/registry.json`](data/registry/registry.json) via [`scripts/registry_pipeline.py`](scripts/registry_pipeline.py) (see [`docs/data/stats.json`](docs/data/stats.json)):

- **Total registered entries:** `198` (`197` active candidates pending human review + `1` negative control `TI-B1-CTRL`)
- **Priority grades:** `17 A+`, `32 A`, `64 A-` (`113` top priority) · `55 B+`, `21 B`, `8 B-` (`84` secondary) · `1 D` (control)
- **Human-reviewed / Field-verified:** `0` human-reviewed · `0` field-verified
- **Macro domains:** `168` archaeological-tagged · `28` cave/karst-tagged · `2` geological/control
- **Data quality flags:** `13` `EMPTY_NOTES` · `82` `LEGACY_UNBOUNDED_SCORE_GT_100` (preserved & flagged; never silently dropped)

### Historical Manually Reported Scan Totals (Unverified Pending Full Ledger)
Prior batch logs (`B1–B82`) reported `9,120` sectors, `494,360` core fused tiles (`332,393` optical), `3,540` audited candidates, and `3,342` rejections (`94.4%` rejection rate). These cumulative totals are flagged `HISTORICAL_UNVERIFIED_PENDING_FULL_LEDGER` in `docs/data/stats.json`. Rejection rate measures screening selectivity, **not** detection accuracy.

## Repository Structure
- `data/registry/` — Authoritative `registry.json`, JSON `schema.json`, SHA-256 `manifest.json`, and immutable `history/` snapshots.
- `docs/` — GitHub Pages portal loading `docs/data/registry.json` and `docs/data/stats.json` dynamically.
- `terra_engine/` — Multi-sensor engine (`fusion_engine_v5.py`, `fusion_engine_v6.py`), fail-safe `vlm_triage.py`, canonical `export_gis.py`, thread-safe `db.py`, balanced `frontier_queue.py`, persistent `ledger.py`, and `validation.py`.
- `scripts/registry_pipeline.py` — Single validator, statistics generator, and multi-format exporter (`geojson`, `kml`, `csv`, `json`).
- `tests/` — Automated `pytest` regression suite (mocked HTTP/API, no paid keys required).

## Quickstart
```bash
pip install -r requirements.txt
python3 scripts/registry_pipeline.py --validate-only
python3 scripts/registry_pipeline.py --build
pytest -v tests/
```

## Documentation
- [Methodology & Scientific Limitations](docs/METHODOLOGY.md)
- [Data Governance & Location Sensitivity](docs/DATA_GOVERNANCE.md)
- [Full Technical & Scientific Audit Report](docs/AUDIT_REPORT.md)
- [Citation Metadata (`CITATION.cff`)](CITATION.cff)
