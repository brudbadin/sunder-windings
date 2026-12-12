"""CPU diagnostic on the held-out rays. Not a full scroll fit."""

import argparse
import json
from pathlib import Path

import numpy as np
from count import dips, fit, predict, signals
from profiles import data
from scipy.integrate import cumulative_trapezoid


def fractions(xyz, ray, start, end):
    """Project markers onto the chord and integrate predicted winding density."""
    axis = end - start
    t = ((xyz - start) @ axis) / (axis @ axis)
    g = cumulative_trapezoid(ray[5], initial=0)
    if not g[-1] > 0:
        raise ValueError("No gradient signal on this ray")
    return np.interp(t, np.linspace(0, 1, len(g)), g / g[-1])


def upstream_test(document, ray):
    """Feed the actual re-exported labels through Villa's strip and radius loss functions.

    We supply a small local polar transform restricted to a single chord. The
    official spatial optimizer, store selectors and full training loop aren't run.
    """
    import losses
    import pcl_views
    import torch
    from config import Config
    from theta_crossing_map import ThetaCrossingMap

    (doc,) = json.loads(document.read_text())["collections"].values()
    points = {
        i: {"zyx": np.asarray(v["p"][::-1]), "winding_annotation": v["wind_a"]}
        for i, v in doc["points"].items()
    }
    cfg = Config().as_dict()
    strip = pcl_views.regular_unattached_strip(0, {"points": points}, 0)
    flat = {
        "zyxs": torch.from_numpy(strip["zyxs"]),
        "windings": torch.from_numpy(strip["windings"]),
        "starts_cpu": torch.tensor([0, 2]),
        "total": 2,
    }
    a, b = flat["zyxs"].numpy()
    count = float(flat["windings"][1] - flat["windings"][0])
    strata = losses.build_pcl_sampling_strata(["relative_windings"], cfg)
    crossing = ThetaCrossingMap("cpu")
    start = crossing.register_nodes(2, lambda lo, hi: flat["zyxs"][lo:hi])
    strip["_theta_node_ids"] = start + np.arange(2)
    crossing.register_edges(strip["_theta_node_ids"][None, :])

    def loss(n):
        def local_polar(zyx):
            frac = fractions(zyx.numpy(), ray, a, b)
            # Fixed angle pi/2 and unit pitch. One extra radial unit = one extra turn.
            r = torch.as_tensor(1.25 + n * frac, dtype=zyx.dtype)
            return torch.stack((zyx[:, 0], r, torch.zeros_like(r)), dim=1)

        crossing.force_refresh(local_polar)
        radius, _ = losses.get_unattached_pcl_strip_losses(
            local_polar,
            torch.tensor(1.0),
            [strip],
            [[0]],
            [[]],
            strata,
            lambda *args: flat,
            1,
            2,
            compute_dt=False,
            crossing_map=crossing,
            cfg=cfg,
        )
        return float(radius)

    return count, loss(count), loss(count + 1)


def run(folder):
    model = fit(list(data("dev")))
    results = []
    losses = []
    for k, p, ray in data("test"):
        ref = len(p) - 1
        if folder is not None:
            count, correct, wrong = upstream_test(folder / f"{k}.returned.json", ray)
            assert count == ref and correct < 1e-5 and wrong > 0.4
            losses.append((correct, wrong))
        if ref == 1:
            continue
        n, _score = predict(model, ray)
        simple = int((dips(signals(ray)[0])[1] >= 70).sum())
        fraction = fractions(p[1:-1], ray, p[0], p[-1])
        truth = np.arange(1, ref)
        err = np.abs(np.outer([simple, n, ref], fraction) - truth)
        results.append(err)
    if losses:
        print(
            len(losses),
            "loss checks. Max agreed, min +1",
            np.max(losses, 0)[0],
            np.min(losses, 0)[1],
        )
    err = np.concatenate(results, axis=1)
    print(len(results), "lines and", err.shape[1], "interior observations")
    print("simple / Sunder / reference")
    print("within 0.5", (err < 0.5).sum(axis=1))
    print("mean absolute turns", err.mean(axis=1))
    means = np.stack([x.mean(axis=1) for x in results])
    print("line-weighted mean absolute turns", means.mean(axis=0))
    print(
        "lines improved / worse / same",
        np.sum(means[:, 1] < means[:, 0]),
        np.sum(means[:, 1] > means[:, 0]),
        np.sum(means[:, 1] == means[:, 0]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--returned", type=Path, help="directory of native round-trip outputs"
    )
    run(parser.parse_args().returned)
