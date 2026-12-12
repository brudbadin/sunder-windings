"""Offline round trip of released Sunder UI output through native Villa tools.

Use 'prepare', then export.mjs, then 'check'. Never point this at a real store.
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4, uuid5

import numpy as np
from count import fit
from profiles import data
from review import sheet


def prepare(work):
    # Exercise custom mode exactly as if the caller had supplied two xyz inputs.
    model = fit(list(data("dev")))
    work.mkdir(parents=True, exist_ok=False)

    def render(item):
        k, p, _ = item
        path = work / f"{k}.html"
        path.write_text(sheet(model, p[0], p[-1]))
        return {"key": k, "expected": len(p) - 1, "xyz": p[[0, -1]].tolist()}

    tests = list(data("test"))
    with ThreadPoolExecutor(3) as pool:
        cases = []
        for row in pool.map(render, tests):
            cases.append(row)
            if len(cases) % 10 == 0:
                print(len(cases), "review pages", flush=True)
    (work / "cases.json").write_text(json.dumps(cases))
    print("Ready to export", len(cases))


def check(work):
    cases = json.loads((work / "cases.json").read_text())
    assert len(cases) == 56 and len({c["key"] for c in cases}) == 56
    namespace = uuid4()
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "sunder.vcobj"
        cmd = [
            "vc_object_ingest",
            "--db",
            str(db),
            "--author",
            "sunder-test",
            "--no-progress",
            "--volume-uuid",
            str(uuid4()),
            "--scale-factor",
            "1",
            "--derive-uuids",
            str(namespace),
        ]
        for row in cases:
            cmd.extend(["--point-collections", str(work / (row["key"] + ".json"))])
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        errors = []
        for row in cases:
            k = row["key"]
            target = Path(tmp) / f"{k}.json"
            uid = uuid5(namespace, "point_collection:" + k + ":1")
            subprocess.run(
                [
                    "vc_object_export",
                    "--db",
                    str(db),
                    "--uuid",
                    str(uid),
                    "--output",
                    str(target),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            doc = json.loads(target.read_text())
            assert doc["vc_pointcollections_json_version"] == "1"
            (c,) = doc["collections"].values()
            assert not c.get("winding_is_absolute", False)
            assert not c.get("metadata", {}).get("winding_is_absolute", False)
            a, b = (c["points"][str(i)] for i in [1, 2])
            assert len(c["points"]) == 2
            assert a["wind_a"] == 1 and b["wind_a"] == 1 + row["expected"]
            errors.append(np.abs(np.array([a["p"], b["p"]]) - row["xyz"]).max())
            (work / f"{k}.returned.json").write_text(target.read_text())
        assert max(errors) < 0.001
        print(
            "Checked",
            len(cases),
            "round trips. Max coordinate drift in voxels:",
            max(errors),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["prepare", "check"])
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    try:
        (prepare if args.stage == "prepare" else check)(args.work)
    except subprocess.CalledProcessError as err:
        print(err.stderr)
        raise
