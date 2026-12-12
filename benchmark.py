"""Reproduce the blocked benchmark and the development-only group check."""

import argparse

import numpy as np
from count import dips, fit, predict, signals
from profiles import data
from sklearn.model_selection import GroupKFold


def evaluate(train, test):
    model = fit(train)
    pitch = np.median(
        [np.linalg.norm(p[-1] - p[0]) / (len(p) - 1) for _, p, _ in train]
    )
    for k, p, r in test:
        n, score = predict(model, r)
        s = signals(r)
        yield (
            k,
            len(p) - 1,
            round(np.linalg.norm(p[-1] - p[0]) / pitch),
            int((dips(s[0])[1] >= 70).sum()),
            int((dips(s[2])[1] >= 110).sum()),
            n,
            score,
        )


def report(rows):
    for cut in [0, 0.70]:
        arr = np.array([x[1:] for x in rows if x[-1] >= cut])
        print(f"score >= {cut:.2f} | {len(arr)}/{len(rows)} lines")
        if not len(arr):
            continue
        for i, name in enumerate(["ruler", "cos", "blend", "sunder"], 1):
            e = arr[:, i] - arr[:, 0]
            print(
                f"{name:8s} exact {sum(e == 0):3d}   total absolute error {abs(e).sum():.0f}   worst {abs(e).max():.0f}"
            )
        disagree = arr[:, 2] != arr[:, 4]
        print(
            "cos vs Sunder disagreements",
            sum(disagree),
            "including",
            sum(disagree & (arr[:, 4] != arr[:, 0])),
            "Sunder errors",
        )
        base = arr[:, 3] == arr[:, 0]
        ours = arr[:, 4] == arr[:, 0]
        print(
            "vs blend | fixed",
            sum(ours & ~base),
            "broke",
            sum(base & ~ours),
            "both wrong",
            sum(~ours & ~base),
        )
        print(
            "exact cases with at least one interior point", sum(ours & (arr[:, 0] > 1))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--errors", action="store_true")
    args = parser.parse_args()
    dev = list(data("dev"))
    if args.dev:
        rows = []
        bands = [int(p[:, 2].mean() / 250) for k, p, r in dev]
        for train, test in GroupKFold(5).split(dev, groups=bands):
            rows.extend(evaluate([dev[j] for j in train], [dev[j] for j in test]))
    else:
        rows = list(evaluate(dev, data("test")))
    report(rows)
    if args.errors:
        for k, y, _, _, b, n, s in rows:
            if y != n or y != b:
                print(
                    f"collection {k}: reference={y} blend={b} sunder={n} score={s:.3f}"
                )
