"""
Terra Incognita — Strict VLM Visual Triage Agent.

Key scientific safeguards:
- Missing GEMINI_API_KEY, missing image, timeout, HTTP error, or invalid JSON
  ALWAYS produces verdict="REVIEW_REQUIRED" (never "ACCEPT").
- Heuristic screening scores are kept strictly separate under
  `heuristic_assessment` and are NEVER reported as VLM-verified.
- Strict schema validation rejects malformed or incomplete model responses.
- The VLM prompt restricts assessment to visible morphology and explicitly
  forbids attributing archaeological age, cultural identity, or function.
"""
import base64
import datetime as dt
import hashlib
import json
import os
import urllib.request

PROMPT_VERSION = "v2.0-morphology-only"
DEFAULT_MODEL = "gemini-2.5-flash"

GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent?key={api_key}"
)

VALID_VERDICTS = {"ACCEPT", "REJECT", "REVIEW_REQUIRED"}
VALID_GRADES = {"A+", "A", "A-", "B+", "B", "B-", "C", "D", "REJECT", "UNKNOWN"}
VALID_CATEGORIES = {
    "Prehistoric Archaeology",
    "Uncharted Caves & Karst",
    "Historic Ruins",
    "Geological / Structural",
    "Modern / Non-Target",
    "Unclassified",
}

TRIAGE_PROMPT = """You are a remote-sensing morphology analyst reviewing a single candidate-specific 5-panel satellite forensic sheet:
  Panel 1: Optical RGB (ArcGIS World Imagery)
  Panel 2: CLAHE Contrast + Detector Geometry Overlay
  Panel 3: AWS Terrarium DEM Elevation Relief (or UNAVAILABLE)
  Panel 4: Spectral Contrast + Transportation Mask (cyan = mapped feature; may be unavailable)
  Panel 5: EOX Sentinel-2 Cloudless 2021 Composite Crop (or UNAVAILABLE)

Candidate ID: {candidate_id}
Image ID: {image_id}
Metadata: {meta}

Scientific rules:
- Describe ONLY visually observable morphology (shape, perimeter, contrast, adjacency).
- Do NOT establish archaeological age, cultural identity, or historical function.
- Recommend REJECT for clearly natural terrain (ridges, shadows, shrubs, dunes, wadis) or modern features (roads, powerlines, farms, camps, fences).
- Recommend REVIEW_REQUIRED when imagery is ambiguous, occluded, or sensor panels are unavailable.
- Grades indicate investigation priority only, NOT certainty of discovery.

Return ONLY valid JSON with these exact keys:
{{
  "candidate_id": "{candidate_id}",
  "image_id": "{image_id}",
  "verdict": "ACCEPT" | "REJECT" | "REVIEW_REQUIRED",
  "grade": "A+" | "A" | "A-" | "B+" | "B" | "B-" | "REJECT" | "UNKNOWN",
  "category": "Prehistoric Archaeology" | "Uncharted Caves & Karst" | "Historic Ruins" | "Geological / Structural" | "Modern / Non-Target" | "Unclassified",
  "confidence": 0.0,
  "rationale": "concise 1-2 sentence visual morphology justification"
}}"""


def _now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _image_id(image_path):
    if not image_path or not os.path.exists(image_path):
        return None
    h = hashlib.sha256()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return f"{os.path.basename(image_path)}:{h.hexdigest()[:12]}"


def compute_heuristic_assessment(meta_dict):
    """Separate deterministic heuristic screen — NEVER treated as VLM acceptance."""
    score = meta_dict.get("score")
    civ_status = meta_dict.get("civ_status", "UNKNOWN")
    civ_dist = meta_dict.get("civ_dist_m")
    slope = meta_dict.get("slope_deg")
    flags = []

    if civ_status == "MEASURED_DISTANCE" and civ_dist is not None and float(civ_dist) < 140.0:
        flags.append("NEAR_MAPPED_TRANSPORTATION")
    if slope is not None and float(slope) > 20.0:
        flags.append("STEEP_SLOPE")
    if slope is None:
        flags.append("DEM_UNAVAILABLE")
    if civ_status in ("TILE_UNAVAILABLE", "TILE_INVALID", "UNKNOWN"):
        flags.append("CIV_MASK_UNAVAILABLE")

    if "NEAR_MAPPED_TRANSPORTATION" in flags or "STEEP_SLOPE" in flags:
        rec = "EXCLUDE_HEURISTIC"
    elif flags:
        rec = "INCOMPLETE_DATA_HEURISTIC"
    elif score is not None and float(score) >= 74.0:
        rec = "PRIORITIZE_FOR_HUMAN_REVIEW"
    else:
        rec = "LOW_PRIORITY_HEURISTIC"

    return {
        "source": "deterministic_heuristic_only",
        "recommendation": rec,
        "flags": flags,
        "score_used": score,
    }


def validate_vlm_response(payload, expected_candidate_id=None, expected_image_id=None):
    """Validate structured VLM JSON output. Raises ValueError if invalid."""
    if not isinstance(payload, dict):
        raise ValueError("VLM response must be a JSON object")

    required = ["verdict", "grade", "category", "confidence", "rationale", "candidate_id", "image_id"]
    for k in required:
        if k not in payload:
            raise ValueError(f"Missing required VLM field: {k}")

    if payload["verdict"] not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict: {payload['verdict']!r}")
    if payload["grade"] not in VALID_GRADES:
        raise ValueError(f"Invalid grade: {payload['grade']!r}")
    if payload["category"] not in VALID_CATEGORIES:
        raise ValueError(f"Invalid category: {payload['category']!r}")

    conf = payload["confidence"]
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.0 <= float(conf) <= 1.0):
        raise ValueError(f"Invalid confidence (must be 0.0..1.0): {conf!r}")

    if not isinstance(payload["rationale"], str) or not payload["rationale"].strip():
        raise ValueError("rationale must be a non-empty string")

    if expected_candidate_id is not None and payload["candidate_id"] != expected_candidate_id:
        raise ValueError(
            f"candidate_id mismatch: got {payload['candidate_id']!r}, expected {expected_candidate_id!r}"
        )
    if expected_image_id is not None and payload["image_id"] != expected_image_id:
        raise ValueError(
            f"image_id mismatch: got {payload['image_id']!r}, expected {expected_image_id!r}"
        )
    return True


def _review_required_record(candidate_id, img_id, reason, api_outcome, meta_dict, model=DEFAULT_MODEL):
    return {
        "verdict": "REVIEW_REQUIRED",
        "grade": "UNKNOWN",
        "category": "Unclassified",
        "confidence": None,
        "rationale": reason,
        "candidate_id": candidate_id,
        "image_id": img_id,
        "model_version": None,
        "requested_model": model,
        "prompt_version": PROMPT_VERSION,
        "timestamp": _now_iso(),
        "api_outcome": api_outcome,
        "vlm_reviewed": False,
        "heuristic_assessment": compute_heuristic_assessment(meta_dict),
    }


def triage_candidate(image_path, meta_dict, api_key=None, model=DEFAULT_MODEL, timeout=25):
    """Run candidate-specific VLM triage with strict fail-safe REVIEW_REQUIRED semantics."""
    candidate_id = str(meta_dict.get("candidate_id") or meta_dict.get("id") or "UNKNOWN")
    key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
    img_id = _image_id(image_path)

    # Check sensor completeness before accepting any automated assessment
    if meta_dict.get("sensor_incomplete") or meta_dict.get("elev_m") is None and meta_dict.get("mode") == "cave":
        return _review_required_record(
            candidate_id, img_id,
            "Required sensor evidence unavailable; queued for human review.",
            "SENSOR_INCOMPLETE", meta_dict, model=model,
        )

    if not img_id:
        return _review_required_record(
            candidate_id, None,
            "Candidate-specific forensic image missing or unreadable; queued for human review.",
            "MISSING_IMAGE", meta_dict, model=model,
        )

    if not key:
        return _review_required_record(
            candidate_id, img_id,
            "GEMINI_API_KEY not configured; VLM review did not execute (queued for human review).",
            "MISSING_API_KEY", meta_dict, model=model,
        )

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")

    prompt = TRIAGE_PROMPT.format(
        candidate_id=candidate_id,
        image_id=img_id,
        meta=json.dumps(meta_dict, sort_keys=True),
    )
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]
        }],
        "generationConfig": {"response_mime_type": "application/json", "temperature": 0.1},
    }
    req = urllib.request.Request(
        GEMINI_ENDPOINT.format(model=model, api_key=key),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        validate_vlm_response(parsed, expected_candidate_id=candidate_id, expected_image_id=img_id)
    except TimeoutError as e:
        return _review_required_record(
            candidate_id, img_id,
            f"VLM request timed out ({e}); queued for human review.",
            "TIMEOUT", meta_dict, model=model,
        )
    except (ValueError, KeyError, IndexError, json.JSONDecodeError) as e:
        return _review_required_record(
            candidate_id, img_id,
            f"Invalid VLM response schema or JSON ({e}); queued for human review.",
            "INVALID_RESPONSE", meta_dict, model=model,
        )
    except Exception as e:
        return _review_required_record(
            candidate_id, img_id,
            f"VLM API call failed ({e}); queued for human review.",
            "API_ERROR", meta_dict, model=model,
        )

    return {
        **parsed,
        "model_version": model,
        "prompt_version": PROMPT_VERSION,
        "timestamp": _now_iso(),
        "api_outcome": "OK",
        "vlm_reviewed": True,
        "heuristic_assessment": compute_heuristic_assessment(meta_dict),
    }
