"""RFC 7946 GeoJSON and Google Earth Pro 3D KML exporter for Terra Incognita v4.0."""
import json
import xml.sax.saxutils as sax


GRADE_KML_COLORS = {
    "A+": "ff00d7ff",  # Gold (AABBGGRR)
    "A":  "ff34d399",  # Emerald
    "A-": "ff38bdf8",  # Sky blue
    "B+": "fffb923c",  # Amber
    "B":  "ffc084fc",  # Purple
    "B-": "ff94a3b8",  # Slate
    "C":  "ff64748b",
    "D":  "ffef4444",  # Red control
}


def export_geojson(finds, out_path):
    features = []
    for f in finds:
        props = {k: v for k, v in f.items() if k not in ("lat", "lng")}
        props["google_earth_url"] = (
            f"https://earth.google.com/web/@{f['lat']},{f['lng']},120a,450d,35y,0h,0t,0r"
        )
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(float(f["lng"]), 6), round(float(f["lat"]), 6)],
            },
            "properties": props,
        })
    fc = {
        "type": "FeatureCollection",
        "name": "Terra Incognita Verified Orbital Anomalies (v4.0)",
        "features": features,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(fc, fh, indent=2)
    return out_path


def export_kml(finds, out_path):
    by_grade = {}
    for f in finds:
        by_grade.setdefault(f.get("grade", "B"), []).append(f)

    styles = []
    for grade, abgr in GRADE_KML_COLORS.items():
        sid = f"grade_{grade.replace('+', 'plus').replace('-', 'minus')}"
        styles.append(
            f'  <Style id="{sid}"><IconStyle><color>{abgr}</color><scale>1.2</scale>'
            f'<Icon><href>http://maps.google.com/mapfiles/kml/paddle/wht-stars.png</href></Icon>'
            f'</IconStyle></Style>'
        )

    folders = []
    grade_order = ["A+", "A", "A-", "B+", "B", "B-", "C", "D"]
    for g in grade_order:
        items = by_grade.get(g, [])
        if not items:
            continue
        sid = f"grade_{g.replace('+', 'plus').replace('-', 'minus')}"
        placemarks = []
        for item in items:
            name = sax.escape(f"[{item['grade']}] {item['id']} — {item['title']}")
            desc_html = (
                f"<b>Category:</b> {sax.escape(str(item.get('category', '')))}<br/>"
                f"<b>Region:</b> {sax.escape(str(item.get('region', '')))}<br/>"
                f"<b>Coordinates:</b> {item['lat']:.6f}, {item['lng']:.6f}<br/>"
                f"<b>Telemetry:</b> {sax.escape(str(item.get('telemetry', '')))}<br/>"
                f"<b>Notes:</b> {sax.escape(str(item.get('summary', '')))}"
            )
            placemarks.append(
                f"    <Placemark>\n"
                f"      <name>{name}</name>\n"
                f"      <styleUrl>#{sid}</styleUrl>\n"
                f"      <LookAt>\n"
                f"        <longitude>{item['lng']:.6f}</longitude>\n"
                f"        <latitude>{item['lat']:.6f}</latitude>\n"
                f"        <altitude>0</altitude>\n"
                f"        <range>420</range>\n"
                f"        <tilt>32</tilt>\n"
                f"        <heading>0</heading>\n"
                f"      </LookAt>\n"
                f"      <description><![CDATA[{desc_html}]]></description>\n"
                f"      <Point><coordinates>{item['lng']:.6f},{item['lat']:.6f},0</coordinates></Point>\n"
                f"    </Placemark>"
            )
        folders.append(
            f"  <Folder>\n    <name>Grade {sax.escape(g)} ({len(items)})</name>\n"
            + "\n".join(placemarks)
            + "\n  </Folder>"
        )

    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        '<Document>\n'
        '  <name>Terra Incognita — Orbital Anomaly Registry (v4.0)</name>\n'
        + "\n".join(styles)
        + "\n"
        + "\n".join(folders)
        + "\n</Document>\n</kml>\n"
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(kml)
    return out_path
