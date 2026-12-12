"""Read only the PHercParis4 Zarr chunks touched by a set of rays."""

import hashlib
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from numcodecs import blosc
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/"
ANNOTATIONS = (
    "https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/relative_windings.json"
)
DIGEST = "a3243511d4eb91387a9b32f4dbff11514b08c3ae36e9b2a2b8222607b4883ac1"
LAS = "representations/predictions/lasagna/20260411134726-lasagna-20260419180421-L2/PHercParis4-20260411134726-las-sd2-5b17ff6c"
# path, size of cubic chunks, spacing in annotation voxels
CHANNELS = {
    "cos": (LAS + "_cos.ome.zarr/3", 64, 2),
    "grad": (LAS + "_grad_mag.ome.zarr/4", 64, 4),
    "m7": (
        "representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0",
        192,
        1,
    ),
    "ct": ("volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2", 128, 1),
}
CACHE = Path(".data")
local = threading.local()


def fetch(url):
    if not hasattr(local, "session"):
        local.session = requests.Session()
        retry = Retry(
            total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
        )
        local.session.mount("https://", HTTPAdapter(max_retries=retry))
    r = local.session.get(url, timeout=35)
    r.raise_for_status()
    return r.content


def annotations():
    path = CACHE / "relative.json"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        path.write_bytes(fetch(ANNOTATIONS))
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Recheck annotation version before benchmarking.")
    for key, c in json.loads(path.read_text())["collections"].items():
        pts = sorted(c["points"].values(), key=lambda p: p["wind_a"])
        if pts:
            if [p["wind_a"] for p in pts] != list(range(1, len(pts) + 1)):
                raise ValueError(f"Nonconsecutive labels in {key}")
            yield key, np.array([p["p"] for p in pts])


@lru_cache(maxsize=30)
def chunk(channel, ijk):
    prefix, size, _spacing = CHANNELS[channel]
    key = "/".join(map(str, ijk[::-1]))
    path = CACHE / channel / key.replace("/", "_")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        data = fetch(f"{ROOT}{prefix}/{key}")
        temp = path.with_suffix(f".{threading.get_ident()}.part")
        temp.write_bytes(data)
        temp.replace(path)
    data = path.read_bytes()
    if channel != "ct":
        data = blosc.decompress(data)
    return np.frombuffer(data, np.uint8).reshape((size,) * 3)


def sample(channel, xyz):
    """Trilinear interpolation in xyz. Read exact corner chunks, even at seams."""
    _, size, spacing = CHANNELS[channel]
    shape = xyz.shape[:-1]
    physical = xyz.reshape(-1, 3)
    coords = physical / spacing
    if (
        not np.isfinite(coords).all()
        or (coords < 0).any()
        or (physical >= [8173, 8173, 18945]).any()
    ):
        raise ValueError("Expected in-bounds xyz in 9.6 um voxels")
    base = np.floor(coords).astype(int)
    frac = coords - base
    result = np.zeros(len(coords))
    for offset in np.ndindex(2, 2, 2):
        pos = base + offset
        weights = np.where(offset, frac, 1 - frac).prod(axis=1)
        blocks, idx = np.unique(pos // size, axis=0, return_inverse=True)
        for i, block in enumerate(blocks):
            mask = (idx == i) & (weights > 0)
            if mask.any():
                x, y, z = (pos[mask] % size).T
                result[mask] += weights[mask] * chunk(channel, tuple(block))[z, y, x]
    return result.reshape(shape)


def line(a, b):
    return np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a))) + 1)
