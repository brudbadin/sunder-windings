"""Build a local, offline review sheet on the exact ray used by the model."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from count import dips, fit, predict, signals
from PIL import Image
from profiles import data, profiles
from scan import annotations, line, sample


def section(ray, normal):
    # +/- 32 voxels of CT context on both sides. Positive x points from A to B.
    locations = ray[None, :, :] + np.arange(-32, 33)[:, None, None] * normal
    ct = sample("ct", locations)
    lo, hi = np.percentile(ct, [1, 99])
    if hi <= lo:
        raise ValueError("No contrast in this CT section; check coordinates")
    with io.BytesIO() as buf:
        Image.fromarray(
            np.clip((ct - lo) * 255 / (hi - lo), 0, 255).astype("uint8")
        ).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()


def sheet(model, a, b, ref=None, key=None):
    distance = np.linalg.norm(b - a)
    if not 6 <= distance <= 1500:
        raise ValueError("A and B should be 6 to 1500 voxels apart.")
    ray = line(a, b)
    u = (b - a) / distance
    v = np.cross(u, np.eye(3)[abs(u).argmin()])
    v /= np.linalg.norm(v)
    r = profiles(a, b)
    if not np.ptp(r[0]):
        raise ValueError("No phase variation on ray.")
    n, score = predict(model, r)
    s = signals(r)
    result = {
        "a": a.tolist(),
        "b": b.tolist(),
        "n": n,
        "score": score,
        "ref": ref,
        "key": key,
        "mm": distance * 0.0096,
        "phase": s[0].round().tolist(),
        "surface": s[3].round().tolist(),
        "baseline": int((dips(s[0])[1] >= 70).sum()),
        "images": [section(ray, v), section(ray, np.cross(u, v))],
    }
    template = Path(__file__).with_name("review.html").read_text()
    return template.replace("/*DATA*/", json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--example", type=int, help="nonempty PHercParis4 collection number"
    )
    group.add_argument(
        "--xyz",
        type=float,
        nargs=6,
        help="inner x y z then outer x y z in 9.6 um voxels",
    )
    cli.add_argument("--out", type=Path, default=Path("local-review.html"))
    args = cli.parse_args()
    ref = key = None
    if args.example is not None:
        key = str(args.example)
        p = dict(annotations()).get(key)
        if p is None:
            cli.error("No nonempty collection with that ID.")
        a, b = p[0], p[-1]
        ref = len(p) - 1
    else:
        a, b = np.array(args.xyz).reshape(2, 3)
    print(
        "Preparing 198 training rays. The first run downloads public prediction chunks.",
        flush=True,
    )
    model = fit(list(data("dev")))
    print("Reading local CT sections…", flush=True)
    html = sheet(model, a, b, ref, key)
    with args.out.open("x", encoding="utf8") as f:
        f.write(html)
    print(
        f"Open locally: {args.out.resolve().as_uri()} (contains scan data; do not redistribute)"
    )
