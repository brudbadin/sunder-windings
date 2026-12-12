"""Evaluate the unchanged released counter on two absolute-winding paths."""

import hashlib
import json

import numpy as np
from count import dips, fit, predict, signals
from profiles import data, profiles
from scan import CACHE, fetch

URL = "https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/abs_winding.json"
SHA256 = "4e566731f7cbaf8f5ec843de687b3f72f4a784c40b587ebbaf544550902172c1"


def spans():
    path = CACHE / "abs_winding.json"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        path.write_bytes(fetch(URL))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Absolute annotations have changed. Recheck the protocol.")
    for key, collection in json.loads(path.read_text())["collections"].items():
        pts = sorted(collection["points"].values(), key=lambda p: p["wind_a"])
        for i, a in enumerate(pts):
            for b in pts[i + 1 :]:
                distance = b["wind_a"] - a["wind_a"]
                if 2 <= distance <= 9:
                    yield key, np.array(a["p"]), np.array(b["p"]), int(distance)


def run():
    model = fit(list(data("dev")))
    rows = []
    for k, a, b, y in spans():
        ray = profiles(a, b)
        n, score = predict(model, ray)
        base = int((dips(signals(ray)[0])[1] >= 70).sum())
        rows.append((k, y, base, n, score))
    return rows


if __name__ == "__main__":
    rows = run()
    for key in [*sorted({r[0] for r in rows}), "all"]:
        for threshold in [0, 0.7]:
            subset = [
                r for r in rows if (key == "all" or key == r[0]) and r[-1] >= threshold
            ]
            print(
                key,
                threshold,
                "spans",
                len(subset),
                "simple",
                sum(y == b for _, y, b, n, s in subset),
                "sunder",
                sum(y == n for _, y, b, n, s in subset),
                "disagreements",
                sum(n != b for _, y, b, n, s in subset),
                "Sunder errors in disagreements",
                sum(n != y and n != b for _, y, b, n, s in subset),
                "simple abs error",
                sum(abs(y - b) for _, y, b, n, s in subset),
                "sunder abs error",
                sum(abs(y - n) for _, y, b, n, s in subset),
            )
