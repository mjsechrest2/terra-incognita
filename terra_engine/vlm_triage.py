"""
Terra Incognita v6.0 — Autonomous VLM Zero-Shot Visual Triage Agent (Gemini Vision).
Runs inside GitHub Actions after the 20-shard orbital sweep to auto-grade 5-panel forensic sheets
(A+ to D or REJECT) using structured archaeological & speleological criteria before opening alerts.
"""
import base64
import json
import os
import urllib.request

GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent?key={api_key}"
)

TRIAGE_PROMPT = """You are a senior orbital archaeology and speleology remote-sensing analyst.
You are inspecting a 5-panel satellite forensic sheet for a candidate anomaly:
  Panel 1: Sub-meter Optical RGB (ArcGIS World Imagery)
  Panel 2: CLAHE Contrast + Detected Geometry Overlay
  Panel 3: AWS Terrarium 3D DEM Elevation Relief
  Panel 4: Spectral Stress + Road Exclusion Mask (cyan = mapped road)
  Panel 5: Independent ESA Sentinel-2 Cloudless Cross-Sensor Verification

Metadata: {meta}

Evaluate strictly:
- REJECT natural terrain (cliff/ridge shadows, trees/shrubs, sand dunes, alluvial ripples, braided wadis, modern roads/farms/cisterns).
- GRADE A+ (extraordinary multi-cell prehistoric monument/complex), A (high-confidence stone ring/kite/ruin), A- (priority karst sinkhole/lava-tube skylight/ruin), B+/B/B- (strong to exploratory candidate), or REJECT.

Return ONLY valid JSON:
{{"verdict": "ACCEPT" or "REJECT", "grade": "A+"|"A"|"A-"|"B+"|"B"|"B-"|"REJECT", "category": "Prehistoric Archaeology"|"Uncharted Caves & Karst"|"Historic Ruins"|"Geological / Structural", "confidence": 0.0-1.0, "rationale": "concise 1-2 sentence forensic justification"}}"""


def triage_candidate(image_path, meta_dict, api_key=None):
    key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key or not os.path.exists(image_path):
        # Graceful deterministic heuristic fallback when no API key is configured
        score = float(meta_dict.get("score", 0))
        civ = float(meta_dict.get("civ_dist_m", 9999))
        slope = float(meta_dict.get("slope_deg", 0))
        if civ < 140 or slope > 20:
            return {"verdict": "REJECT", "grade": "REJECT", "confidence": 0.9, "rationale": "Failed wilderness/slope gate (heuristic fallback)."}
        grade = "A-" if score >= 82 else ("B+" if score >= 74 else "B")
        return {"verdict": "ACCEPT", "grade": grade, "confidence": round(min(0.85, score / 100.0), 2), "rationale": "Passed 6-channel multi-sensor thresholds (awaiting VLM key for visual triage)."}

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")

    payload = {
        "contents": [{
            "parts": [
                {"text": TRIAGE_PROMPT.format(meta=json.dumps(meta_dict))},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]
        }],
        "generationConfig": {"response_mime_type": "application/json", "temperature": 0.1},
    }
    req = urllib.request.Request(
        GEMINI_ENDPOINT.format(api_key=key),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    except Exception as e:
        return {"verdict": "REVIEW", "grade": "B", "confidence": 0.5, "rationale": f"VLM triage skipped ({e}); queued for human audit."}
