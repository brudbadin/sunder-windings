"""Choose an integer crossing count by agreement across independent sampling rules."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.ensemble import ExtraTreesClassifier


def signals(r):
    m = r[:5].mean(axis=0)
    a = gaussian_filter1d(r[6:].mean(axis=0), 1)
    return [r[0], m, m * 0.70 + a * 0.30, a, r[:5].max(axis=0), r[:5].min(axis=0)]


def dips(x):
    loc, meta = find_peaks(-np.r_[255.0, x, 255.0], distance=8, prominence=0)
    return loc - 1, meta["prominences"]


def features(r):
    # Each rule casts a vote on the number of periods along this ray.
    evidence = []
    counts = []
    for s in signals(r):
        _loc, prom = dips(s)
        peaks, info = find_peaks(s, distance=7, prominence=0)
        internal = (peaks >= 6) & (peaks < len(s) - 6)
        for strengths, initial in [(prom, 0), (info["prominences"][internal], 1)]:
            evidence.append(np.sort(strengths)[::-1])
            counts.append(
                initial
                + (strengths[:, None] >= np.array([40, 70, 100, 130, 160])).sum(0)
            )
    votes = np.array(counts)
    center = int(np.median(votes))
    candidates = np.arange(max(1, center - 3), center + 4)
    grad = r[5].mean() * (r.shape[1] - 1) / 1000
    rows = []
    for n in candidates:
        diff = votes - n
        row = [
            np.mean(diff),
            np.median(diff),
            np.std(diff),
            (diff == 0).mean(),
            n,
            r.shape[1] / n,
            grad / n,
            grad - n,
            r[5].std(),
            r[5].mean(),
            r[0].std(),
            r[:5].std(0).mean(),
            min(r[0, 0], r[0, -1]),
        ]
        for i, st in enumerate(evidence):
            keep = n - i % 2
            left = st[keep - 1] if 0 < keep <= len(st) else (255 if keep == 0 else 0)
            right = st[keep] if keep < len(st) else 0
            row.extend(
                [left, right, left - right, np.mean(diff[i]), np.mean(diff[i] == 0)]
            )
        rows.append(row)
    return candidates, np.array(rows)


def fit(items):
    X, y = [], []
    for key, p, r in items:
        ns, rows = features(r)
        X.extend(rows)
        y.extend(ns == len(p) - 1)
    return ExtraTreesClassifier(
        n_estimators=200, min_samples_leaf=3, random_state=79
    ).fit(X, y)


def predict(model, r):
    ns, rows = features(r)
    confidence = model.predict_proba(rows)[:, 1]
    i = confidence.argmax()
    return int(ns[i]), float(confidence[i])
