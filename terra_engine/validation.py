"""Detector validation metrics (precision, recall, sensitivity, specificity, Wilson CIs, spatial leakage check)."""
import math


def wilson_ci(successes, total, z=1.96):
    if total <= 0:
        return [None, None]
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_binary_metrics(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if t and p:
            tp += 1
        elif (not t) and p:
            fp += 1
        elif (not t) and (not p):
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    specificity = tn / (tn + fp) if (tn + fp) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    fnr = fn / (fn + tp) if (fn + tp) else None
    f1 = (2 * precision * recall / (precision + recall)) if (precision and recall) else None

    return {
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": round(precision, 4) if precision is not None else None,
        "precision_ci95": wilson_ci(tp, tp + fp),
        "recall_sensitivity": round(recall, 4) if recall is not None else None,
        "recall_ci95": wilson_ci(tp, tp + fn),
        "specificity": round(specificity, 4) if specificity is not None else None,
        "specificity_ci95": wilson_ci(tn, tn + fp),
        "false_positive_rate": round(fpr, 4) if fpr is not None else None,
        "false_negative_rate": round(fnr, 4) if fnr is not None else None,
        "f1_score": round(f1, 4) if f1 is not None else None,
    }


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def check_spatial_leakage(train_points, test_points, min_separation_km=5.0):
    """Detect geographic leakage where train and test sites fall within min_separation_km."""
    leaks = []
    for tr in train_points:
        for te in test_points:
            d = _haversine_km(tr["lat"], tr["lon"], te["lat"], te["lon"])
            if d < min_separation_km:
                leaks.append({
                    "train_id": tr.get("id"),
                    "test_id": te.get("id"),
                    "distance_km": round(d, 3),
                })
    return leaks
