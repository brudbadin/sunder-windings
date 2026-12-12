"""Two input points, no intermediate coordinates or winding labels."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scan import CACHE, annotations, line, sample


def profiles(a, b):
    xyz = line(a, b)
    direction = (b - a) / np.linalg.norm(b - a)
    side = np.cross(direction, np.eye(3)[abs(direction).argmin()])
    side /= np.linalg.norm(side)
    up = np.cross(side, direction)
    offsets = np.array([np.zeros(3), side, -side, up, -up]) * 3
    bundle = xyz[None, :, :] + offsets[:, None, :]
    return np.vstack([sample("cos", bundle), sample("grad", xyz), sample("m7", bundle)])


def gather(item):
    k, p = item
    path = CACHE / "rays" / (k + ".npy")
    if not path.exists():
        np.save(path, profiles(p[0], p[-1]))
    return k, np.load(path)


def data(split):
    (CACHE / "rays").mkdir(exist_ok=True, parents=True)
    groups = [
        (k, p)
        for k, p in annotations()
        if (p[:, 2].min() >= 10100 if split == "dev" else p[:, 2].max() < 10000)
    ]
    with ThreadPoolExecutor(4) as pool:
        for (k, p), (_, r) in zip(groups, pool.map(gather, groups)):
            yield k, p, r


if __name__ == "__main__":
    for i, (k, p, r) in enumerate(data("dev")):
        if i % 20 == 0:
            print(i, flush=True)
