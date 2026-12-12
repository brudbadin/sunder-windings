# Which parts of a pair survive?

Checks on PHercParis4, 12 December 2026. Data from the [Vesuvius Challenge](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md), including [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084). See [data terms](https://dl.ash2txt.org/LICENSE.txt) before running. Keep downloaded and generated data private. All commands assume the repository root and the base environment in the [setup](../README.md). No annotations, images or weights are bundled.

## Independent file, same scroll

```sh
PYTHONPATH=. python validation/absolute.py
```

The model and dip counter were unchanged. We chose the 2–9 interval range after the original 56-line benchmark. We then checked every such subspan on the two multi-point paths in a separate [absolute-winding file](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/abs_winding.json). The target is the difference in endpoint labels. These overlapping spans share endpoints and scan evidence. **Only two paths contribute.**

| Absolute path | Spans | Exact dip count | Exact Sunder | Sum of absolute errors, dips → Sunder |
|---|---:|---:|---:|---:|
| 1 | 340 | 250 | 260 | 118 → 80 |
| 5 | 21 | 21 | 21 | 0 → 0 |
| Combined | 361 | 271 | 281 | 118 → 80 |

Disagreement flagged 7 of 9 Sunder errors on the original 56 lines (18 flags). Here it flagged just 39 of 80 errors (60 flags). A reviewer still needs to inspect pairs where both agree.

## A check on the interior

```sh
PYTHONPATH=. python validation/interior.py
```

A count constrains the ends of a line. Does it locate the turns between them? We tested a simple one-dimensional interpolation on the original 56 test lines. The 55 lines with interior marks contributed 550 observations. Project each interior mark onto the straight chord. Integrate Lasagna gradient magnitude to get the cumulative fraction of the chord's estimated turns. Multiply by the endpoint count, then compare with the interior annotation relative to the first point.

| Endpoint count supplied | Within <0.5 turns | Mean absolute error per mark | Mean of per-line errors |
|---|---:|---:|---:|
| Cosine dips | 358 / 550 | 0.506 | 0.393 |
| Sunder | 358 / 550 | 0.518 | 0.378 |
| Published count | 390 / 550 | 0.432 | 0.295 |

Sunder improved 11 lines, worsened 7 and left 37 unchanged. Longer lines can dominate the per-mark average. The tie and mixed error results do not support a claim of better reconstruction. This diagnostic ignores 3D deformation, uses a straight chord and reuses the earlier test region.

## Native import and loss checks

We built the official [Villa tools at f182f60](https://github.com/ScrollPrize/villa/tree/f182f60bde294c50583515b7a1e97e44386af848/vc_object_store) and exercised 56 custom review pages in Chromium. The harness entered the published count on each, including cases where Sunder disagreed. This was automated replay. No human trial or time saving is claimed.

All 56 files imported into a temporary store and were re-exported. The 112 endpoints retained their order and coordinates (maximum drift 0 voxels), with all 56 signed winding differences intact. A separate batch smoke test accepted two pairs, skipped one and imported exactly two collections.

The optional last command below checks the official [unattached-strip loss](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/spiral-fitting/losses.py) against each returned pair. We map exported JSON points to the fitter’s zyx and winding fields, call its regular strip constructor, and evaluate its radius loss under a local fixed-angle, unit-pitch transform with the endpoint count imposed. All 56 matching counts gave zero loss. Increasing the transform's span by one turn gave a minimum loss of 0.475, rounded. This positive control checks sign and sensitivity. It bypasses the fitter's store selectors and does not train or run the full spiral fit.

For reproduction, build Villa's `vc_object_ingest` and `vc_object_export` targets, place them on PATH and set VILLA to the checkout. Use Node with playwright-core and set CHROME to a local Chromium executable. The optional loss check additionally needs the upstream Python dependencies (tested with CPU PyTorch 2.12.1, einops, tqdm and the Sunder environment). Use a fresh working directory name under .data for each run. Additional CT chunks used about 840 MiB locally.

```sh
npm install --no-save playwright-core
PYTHONPATH=. python validation/roundtrip.py prepare .data/roundtrip
node validation/export.mjs .data/roundtrip
PYTHONPATH=. python validation/roundtrip.py check .data/roundtrip
PYTHONPATH=".:${VILLA}/spiral-fitting" python validation/interior.py --returned .data/roundtrip
```

Keep Python assertions enabled. The test creates a disposable store with a fresh volume UUID and namespace. Never import the replay files into a research store.
