"""Canonical RFC 7946 GeoJSON, safe OGC KML 2.2, and CSV exporter for Terra Incognita."""
import csv
import json
import xml.sax.saxutils as sax

GRADE_KML_COLORS = {
    "A+": "ff00d7ff",
    "A":  "ff34d399",
    "A-": "ff38bdf8",
    "B+": "fffb923c",
    "B":  "ffc084fc",
    "B-": "ff94a3b8",
    "C":  "ff64748b",
    "D":  "ffef4444",
}


def _extract_coords(record):
    if "coordinates" in record and isinstance(record["coordinates"], dict):
        return float(record["coordinates"]["lon"]), float(record["coordinates"]["lat"])
    lon = record.get("lon", record.get("lng"))
    lat = record.get("lat")
    if lon is None or lat is None:
        raise ValueError(f"Record {record.get('id')} missing valid lon/lat coordinates")
    return float(lon), float(lat)


def _safe_cdata(text):
    """Escape XML CDATA terminators safely so untrusted text cannot break KML."""
    return str(text).replace("]]>", "]]]]><![CDATA[>")


def normalize_for_export(record):
    """Support both canonical registry records and legacy flat dictionaries."""
    lon, lat = _extract_coords(record)
    grade = record.get("priority_grade") or record.get("grade") or "B"
    name = record.get("name") or record.get("title") or record["id"]
    notes = record.get("notes") if record.get("notes") is not None else record.get("summary", "")
    scale = record.get("score_scale") or record.get("scale") or record.get("telemetry", "")
    ver_status = record.get("verification_status") or record.get("status") or "HUMAN_REVIEW_PENDING"
    batch_id = record.get("batch_id") or record.get("batch") or "UNKNOWN"
    raw_score = record.get("raw_detector_score") if "raw_detector_score" in record else record.get("cvScore")
    return {
        "id": record["id"],
        "batch_id": batch_id,
        "name": name,
        "priority_grade": grade,
        "grade_rank": record.get("grade_rank", record.get("gradeRank")),
        "category": record.get("category", "Unclassified"),
        "region": record.get("region", "Unknown"),
        "country": record.get("country"),
        "lon": round(lon, 6),
        "lat": round(lat, 6),
        "verification_status": ver_status,
        "detection_algorithm": record.get("detection_algorithm", "unspecified"),
        "algorithm_version": record.get("algorithm_version", "unspecified"),
        "raw_detector_score": raw_score,
        "score_scale": scale,
        "observed_morphology": record.get("observed_morphology", ""),
        "interpretation_hypothesis": record.get("interpretation_hypothesis", ""),
        "alternative_explanations": record.get("alternative_explanations", []),
        "notes": str(notes),
        "image_refs": record.get("image_refs", ([record["img"]] if record.get("img") else [])),
        "source_imagery": record.get("source_imagery", record.get("source", "Unknown")),
        "location_sensitivity": record.get("location_sensitivity", "STANDARD_PUBLIC"),
        "data_quality_flags": record.get("data_quality_flags", []),
        "last_modified": record.get("last_modified", ""),
    }


def export_geojson(records, out_path, collection_name="Terra Incognita Canonical Registry", metadata=None):
    features = []
    for rec in records:
        item = normalize_for_export(rec)
        props = {k: v for k, v in item.items() if k not in ("lat", "lon")}
        props["lat"] = item["lat"]
        props["lon"] = item["lon"]
        props["google_earth_url"] = (
            f"https://earth.google.com/web/@{item['lat']},{item['lon']},120a,450d,35y,0h,0t,0r"
        )
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [item["lon"], item["lat"]],  # RFC 7946 WGS84 [lon, lat]
            },
            "properties": props,
        })
    fc = {
        "type": "FeatureCollection",
        "name": collection_name,
        "metadata": metadata or {},
        "features": features,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(fc, fh, indent=2, ensure_ascii=False)
    return out_path


def export_kml(records, out_path, document_name="Terra Incognita Canonical Registry"):
    by_grade = {}
    for rec in records:
        item = normalize_for_export(rec)
        by_grade.setdefault(item["priority_grade"], []).append(item)

    styles = []
    for grade, abgr in GRADE_KML_COLORS.items():
        sid = f"grade_{grade.replace('+', 'plus').replace('-', 'minus')}"
        styles.append(
            f'  <Style id="{sid}"><IconStyle><color>{abgr}</color><scale>1.1</scale>'
            f'<Icon><href>https://maps.google.com/mapfiles/kml/paddle/wht-stars.png</href></Icon>'
            f'</IconStyle></Style>'
        )

    folders = []
    for g in ["A+", "A", "A-", "B+", "B", "B-", "C", "D"]:
        items = by_grade.get(g, [])
        if not items:
            continue
        sid = f"grade_{g.replace('+', 'plus').replace('-', 'minus')}"
        placemarks = []
        for item in items:
            title = sax.escape(f"[{item['priority_grade']}] {item['id']} — {item['name']}")
            desc_html = (
                f"<b>Status:</b> {sax.escape(item['verification_status'])}<br/>"
                f"<b>Category:</b> {sax.escape(item['category'])}<br/>"
                f"<b>Region:</b> {sax.escape(item['region'])}<br/>"
                f"<b>Coordinates (WGS84):</b> {item['lat']:.6f}, {item['lon']:.6f}<br/>"
                f"<b>Score Scale:</b> {sax.escape(str(item['score_scale']))}<br/>"
                f"<b>Notes:</b> {sax.escape(item['notes'])}"
            )
            placemarks.append(
                f"    <Placemark id=\"{sax.escape(item['id'])}\">\n"
                f"      <name>{title}</name>\n"
                f"      <styleUrl>#{sid}</styleUrl>\n"
                f"      <LookAt>\n"
                f"        <longitude>{item['lon']:.6f}</longitude>\n"
                f"        <latitude>{item['lat']:.6f}</latitude>\n"
                f"        <altitude>0</altitude>\n"
                f"        <range>420</range>\n"
                f"        <tilt>32</tilt>\n"
                f"        <heading>0</heading>\n"
                f"      </LookAt>\n"
                f"      <description><![CDATA[{_safe_cdata(desc_html)}]]></description>\n"
                f"      <Point><coordinates>{item['lon']:.6f},{item['lat']:.6f},0</coordinates></Point>\n"
                f"    </Placemark>"
            )
        folders.append(
            f"  <Folder>\n    <name>Priority {sax.escape(g)} ({len(items)})</name>\n"
            + "\n".join(placemarks)
            + "\n  </Folder>"
        )

    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        '<Document>\n'
        f'  <name>{sax.escape(document_name)}</name>\n'
        + "\n".join(styles)
        + "\n"
        + "\n".join(folders)
        + "\n</Document>\n</kml>\n"
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(kml)
    return out_path


def export_csv(records, out_path):
    fieldnames = [
        "id", "batch_id", "name", "priority_grade", "category", "region", "country",
        "lat", "lon", "verification_status", "detection_algorithm", "algorithm_version",
        "raw_detector_score", "score_scale", "source_imagery", "location_sensitivity",
        "data_quality_flags", "notes", "last_modified",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            item = normalize_for_export(rec)
            row = {k: item.get(k, "") for k in fieldnames}
            row["data_quality_flags"] = ";".join(item.get("data_quality_flags", []))
            writer.writerow(row)
    return out_path
