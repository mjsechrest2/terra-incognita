# Data Governance, Provenance & Location Sensitivity

## Single Source of Truth
`data/registry/registry.json` is the **sole authoritative dataset**. All public outputs (`terra_incognita_finds.geojson`, `terra_incognita_finds.kml`, `docs/data/registry.{json,geojson,kml,csv}`, `docs/data/stats.json`, and `data/registry/manifest.json`) are generated deterministically by `scripts/registry_pipeline.py`.

## Immutable Historical Preservation
Pre-audit snapshots are preserved unchanged in `data/registry/history/`:
- `pre_audit_terra_incognita_finds.geojson`
- `pre_audit_terra_incognita_finds.kml`
- `historical_snapshot_audit.json` (documents identical SHA-256 blobs in legacy `v100`–`v108` archives)

## Location Sensitivity Policy
Every record carries a `location_sensitivity` field:
- `STANDARD_PUBLIC`: Low-risk coordinates suitable for public display.
- `PUBLIC_GENERALIZED`: Rounded/buffered coordinates published externally while precise coordinates are restricted.
- `RESTRICTED_PRECISE`: Precise coordinates withheld pending heritage-authority review.
- `EMBARGOED`: Site withheld from public publication.

## Prior-Art Review Protocol
Claims that a candidate is unrecorded require a documented `prior_art_review` record listing databases consulted (e.g., EAMENA, APAAME, ADS, Open Context, national heritage inventories), search date, search radius, and conclusion using the phrasing *"no matching record found in sources searched"* rather than *"undocumented."*
