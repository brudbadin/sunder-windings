# Sunder · count the wraps between two points

Pick two points on distinct sheets of **PHercParis4**, going outward across the roll. How many intervals separate them? Sunder gives a second count, two perpendicular CT sections through your line and a way to save the endpoint pair you verify. It runs on CPU. No server, account or model download is required beyond the public scan products.

This research prototype uses Vesuvius Challenge data, including EduceLab-Scrolls. **Use it for a second opinion.** It matched 47 of 56 held-out counts. The worst error was three wraps. One wrong answer scored 0.999.

## Try a blind count

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) and [data documentation](https://scrollprize.org/data) before downloading. Run from the repository root with Python 3.12. Tested on Linux. The first run fetches the annotations and several hundred MB of public prediction chunks into `.data`. Allow 1 GB for the cache and initial examples, plus the Python environment. Subsequent reviews reuse the cache.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python review.py --example 31
```

Open `local-review.html` in a local browser. Both dashed lines are the same transect. Mark each intervening sheet once, reveal the counters, then enter your final count before checking the published annotation. The two endpoints on adjacent sheets define one interval. The two panels use independent contrast stretching. The axes stretch to fit your window. The physical length is shown above the image.

For a useful correction, run `python review.py --example 158 --out correction.html`. For a confident failure, try `python review.py --example 181 --out failure.html`. These are examples selected after testing. See the full benchmark below. Outputs contain scan data. Keep them local.

## Review a batch

For blind practice, start with three published test lines. Practice uses a fixed shuffle (seed 79), never includes training lines and cannot export the example pairs as constraints.

```sh
python review.py --trial 3 --out practice.html
```

For your own data, prepare a plain CSV without a header. Supply one pair per row in the order `AX,AY,AZ,BX,BY,BZ` described below. The HTML contains the scan panels for all pairs. Additional lines can download more CT chunks.

```sh
python review.py --pairs pairs.csv --out batch.html
```

Mark your first count, reveal the model and check any disagreement in your volume. Skip uncertain pairs. Enter only verified counts. At the end, download the JSON to save the accepted pairs as separate collections with distinct point IDs. Nothing is saved automatically. Closing or reloading loses progress. You can also download a private CSV recording initial and final counts, skips, counter outputs and elapsed times in milliseconds. The timer starts when each pair loads, includes pauses and cannot establish time saved. The first tally defaults to one interval if no marks were made. A skipped row has no final count.

[Native object store checks, two more paths and a negative result](validation/README.md) · All 56 reviewed endpoint pairs passed a native import and export test. Real-use feedback and whole-fit comparisons are still needed.

## A field test that would help

Before revealing the suggestion, count a fresh short line in VC3D and record the number and time independently. Is a second count useful? Did it catch a mistake, introduce one, or save any checking time? An issue with counts, elapsed time and a description of the geometry is welcome. Please keep scans, labels, local HTML and any text discoveries out of public reports.

For your own pair, supply six numbers in this order. Replace the placeholders with actual coordinates.

```text
python review.py --xyz AX AY AZ BX BY BZ --out pair.html
```

- Use **xyz in 9.6 μm voxels** of PHercParis4, scan 20260411134726, level 2. Divide level-0 coordinates by four. A is inner, B outer. Both must be on the same type of surface on distinct turns. Choose a near-normal straight crossing. The program does not check direction or endpoint validity.
- Below 0.70, treat the result as an abstention. Always inspect the CT and verify in the full volume. Curved annotations, crushing and changes in direction can defeat straight-line counting. Scoring looks only within three of a median vote. It cannot rescue an arbitrarily bad consensus.
- In custom mode, enter your own verified number of intervals to download a version-1 point collection with two relative `wind_a` values, 1 and 1 + your count. No inferred intermediate points enter the fit. The example mode disables export. Do not concatenate JSON by hand or add duplicate observations.
- For [object-store ingestion](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting), use the downloaded file as a separate `--point-collections` input at scale factor 1 for a 9.6 μm setup, with the dataset's volume UUID and UUID derivation settings. Try a scratch store first. We tested the native importer, exporter and the fitter’s strip loss separately. The VC3D GUI and downstream fit quality remain untested.

## Results

```sh
python -m unittest -v
python benchmark.py --errors
python benchmark.py --dev
```

The 12 December 2026 run used the [published relative-winding collections](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/relative_windings.json). Of 300 collections, 46 were empty. All 254 others had consecutive labels starting at 1. One observation per whole collection. The reference is the difference between its last and first label. The model sees only the endpoint coordinates and sampled predictions along and near their chord.

| Method | Development exact / 198 | Test exact / 56 | Test sum of absolute errors | Worst test miss |
|---|---:|---:|---:|---:|
| Distance / median training pitch, rounded | 54 | 9 | 222 | 19 |
| Lasagna cosine dips | 131 | 40 | 18 | 2 |
| Lasagna + M7 blend dips | 143 | 37 | 31 | 4 |
| Sunder | 167 | 47 | 13 | 3 |

Sunder corrected 11 misses of the single-signal counter and introduced four. At score ≥ 0.70 it matched **39/42** retained lines, versus 36/42 for the single signal on those same lines. It deferred 14/56. The score is a tree vote estimate, uncalibrated. Never auto-accept it.

Development lines had all z ≥ 10,100. Development scores use five GroupKFold folds by mean z in 250-voxel bands. Development informed method and threshold choices. The single test block had all z < 10,000. The experiment tests spatial transfer of the new classifier on one scroll. Upstream prediction products are fixed inputs, with no guarantee of independent training regions. Nearby lines may be correlated. This small test measures agreement with annotations. It does not establish speed gains, whole-scroll performance, superiority to the team's winding models or any new reading.

## How it works

1. Sample the Lasagna cosine field and M7 recto prediction on the centerline and four parallel paths offset by three voxels. Sample Lasagna gradient magnitude on the centerline. The reader interpolates across Zarr chunk boundaries. It uses level-coordinate scaling without a half-voxel offset.
2. Build six profiles from the center, mean, extrema, smoothed M7 and a 70/30 blend. Count troughs and interior peaks at five prominence thresholds. The baselines count troughs with minimum distance 8, prominence 70 for cosine or 110 for the blend, with 255 padding on each side.
3. For each candidate number of intervals, measure vote disagreement, spacing, gradient statistics and prominence on either side of the proposed cutoff. Train 200 extremely randomized trees locally with seed 79. No serialized weights, text or images are shipped. The raw CT shown for inspection is separate from these prediction channels.

## Sources and license

Code under MIT. External data retain their own terms. The program downloads data directly from the project. The label hash is pinned in [scan.py](scan.py), along with the three prediction paths and raw CT path. Delete the local cache if changing products or sampling code. Missing chunks fail the run.

Data used here were obtained from the [Vesuvius Challenge](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md), including the EduceLab-Scrolls dataset. Credit to the annotation team and the creators of the Lasagna and M7 predictions. See [winding constraints](https://scrollprize.org/open_problems/winding_annotations). Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). Research and implementation used OpenAI Codex.
