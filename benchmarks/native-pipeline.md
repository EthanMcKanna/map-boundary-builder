# Native pipeline measurements

This report compares the rewrite with `04808e6`. The important outcomes are
how often an image can go straight to export, when the editor should ask
which region the user wants, and how far the resulting map is from known
positions. Returning a polygon is only one of these checks.

## Real screenshots

The table gives the median of three alternating runs per version on
the same Apple Silicon Mac with Python 3.12. Each process started with
an empty cache, OCR caching off, Tesseract off and network lookups off.
These are local pipeline times. They exclude uploads, browser rendering
and Cloudflare container startup.

| Metric | Previous | Rewrite |
| --- | ---: | ---: |
| Median processing time | 259 ms | 70 ms |
| 95th percentile processing time | 947 ms | 157 ms |
| Sum of 53 timed executions | 17.38 s | 3.89 s |
| All strict expectations met | 29 / 78 | 43 / 78 |
| Median maximum corner discrepancy on 64 paired bounds | 389 m | 575 m |
| 90th percentile maximum corner discrepancy | 4,987 m | 4,961 m |

Both versions completed 68 cases, rejected nine negatives and had one
missing image. Two Las Vegas cases expected rejection and produced an
export on both versions. Twenty cases newly met every strict expectation.
Six went in the other direction. Grand Rapids and Avride Dallas fell
below the point-count requirement. Robotaxi Austin and three Zoox San
Francisco variants fell below the confidence requirement. The eight
separate release checks all passed with their existing thresholds. They
allow failures on the stricter stress suite.

The median maximum corner discrepancy **increased**. Using a one-meter
dead band, it improved on 28 cases and got worse on 34. The largest
remaining difference exceeded 17 km. Check the placement and outline
against the source before relying on the result for precise coverage.

The [stress manifest](real-screenshot-stress.json) contains 78 cases,
including duplicate images with different options. The benchmark measures
53 distinct executions. The Houston PNG marked missing in the manifest
does not contribute a timing. The matching SVG and current catalog cases
remain separate tests.

The stored bounds do not locate the same features as the street checks
below. A change in the detected outline or in the rotation of a rectangular
extent can move a corner substantially. Keep both metrics. The old and new
pipelines can produce plausible placements with substantial differences
from the expected service areas.

### Check visible street junctions

The [marks](junctions.csv) are approximate pixel centers on the original
images. For each named pair of streets, the [evaluator](../tools/evaluate_junctions.py)
finds shared OpenStreetMap nodes, averages split carriageways and projects
the intersection back onto the image. The inference path has no access
to the marks. The underlying road data also supplies the street matcher,
so this tests alignment to that data. These are development examples,
selected for inspection after seeing discrepancies in the stress test.

| Original screenshot | Marks | Previous median / worst (px) | Rewrite median / worst (px) |
| --- | ---: | ---: | ---: |
| Grand Rapids, May Mobility, 1280 × 1012 | 9 | 124.70 / 169.84 | 5.54 / 11.00 |
| San Francisco, Zoox, 2880 × 1620 | 9 | 48.77 / 94.54 | 4.32 / 39.15 |

San Francisco illustrates why this matters. The new estimate includes
about 6.2 degrees of rotation. Its intersection errors fell while the
historical bounding-box discrepancy grew. The waterfront mark at
Embarcadero and Jefferson is especially approximate. Grand Rapids has
23 verified road tie points but zero independent point controls. A road
caption can lie anywhere along the road, so it cannot count as an exact
intersection.

### Printed transit maps

Each of 53 agency maps contributed four views. Repeated views of the same
map share many features and errors.

| Outcome | Previous | Rewrite |
| --- | ---: | ---: |
| Automatic export | 18 | 27 |
| Placement for review | 147 | 171 |
| Still needs a city | 47 | 14 |

The editor offered a starting location for all 14 unresolved views. The
coarse region check found no wrong region for those suggestions or for
the new placements. It says little about street-level accuracy. Sixty-nine
views had a scale warning.

On a selected subset of 15 maps we marked 139 junctions in the original
images and transformed the points along with each view. For the 51 of
60 views where both versions returned a placement, including suggestions
for review, the median of the per-view median errors decreased from
16.71 to 4.74 pixels. On the 14 automatic exports common to both versions
it decreased from 5.26 to 4.82 pixels. The 27 automatic exports from the
rewrite had a median of 3.68 pixels, a 90th percentile of 11.33 and a
maximum of 16.66. The largest per-view median among review placements
was 71.76 pixels. Review still matters.

During inspection we corrected three misplaced marks on the Austin
panel `aus08` and removed three intersections that could not be identified
on the scan. Both versions use the corrected file. The earlier matched
median was 18.92 versus 4.74 pixels.

The separate highway-shield check covers 16 views of ten images. Its
median of the view medians fell from 73.05 to 66.85 projected meters.
Some views got worse. These distances are in Web Mercator coordinates
and vary with latitude for a given ground distance.

## Object selection

The [shared boundary checks](neighbors.md) also test whether two exports
meet exactly, whether text changes the number of exclusions and whether a
phone frame changes the map extent.

Measure the number of proposals independently of registration. Count a
strict pass only when that number agrees and every reference mask has
at least 90% intersection over union (IoU) with its match. These generated
maps exercise the decision to show the picker. They do not measure user
preference or how often a map publisher uses a given design.

| Generated set | Maps | Correct number | Strict passes |
| --- | ---: | ---: | ---: |
| Separate areas, one to five objects | 1,050 | 1,050 | 1,050 |
| Adjacent, nested and partitioned areas | 2,852 | 2,852 | 2,846 |
| Straight road crossing vs. an internal divider | 1,640 | 1,640 | 1,640 |
| Winding crossing vs. a winding divider | 960 | 956 | 956 |
| Straight crossings with neighboring dead ends | 360 | 360 | 360 |
| Winding crossings with neighboring dead ends | 400 | 394 | 394 |

The ten errors in the crossing sets were extra choices on a single
region. The paired maps differ mainly in whether the dividing line
continues outside the paint. A real map may put an actual service-area
edge along a road, which makes this evidence ambiguous.

An additional 1,176 maps with a street grid got 1,175 counts right. For
1,158 maps the results also included the correct centers, had no spurious
holes and reached 90% IoU. A separate set of 540 partially occluded areas
produced one choice each, with mean IoU between 99.49% and 99.72% across
the four styles. The worst right edge was off by 36 pixels.

### Mask accuracy

| Generated set | Images | Mean IoU | 5th percentile IoU | Missing |
| --- | ---: | ---: | ---: | ---: |
| Release set, 960 × 640 | 48 | 96.43% | 88.45% | 0 |
| Additional set, 800 × 540 | 144 | 96.99% | 93.20% | 0 |

More difficult outlines remain a weak point. Two further runs on 264
and 320 images per kind scored 89.31% and 89.04% mean IoU on outlines,
compared with 95.18% and 95.35% on mixed styles. Missing masks count as
zero. Neither run extracted an area on the 584 combined negatives. These
results describe the generated distribution and cannot rule out false
detections in unfamiliar screenshots.

## Registration and recognition

<!-- REGISTER -->

### Finding places from labels

These offline tests put real names and coordinates on generated
backgrounds. The locator and renderer share reference data. A correct
export needs a worst corner within 5% of the image width. The mirrored
and permuted layouts retain readable text but should yield no export.

| Generated layout | Correct exports | Total |
| --- | ---: | ---: |
| Towns | 120 | 120 |
| Neighborhoods | 300 | 300 |
| Han labels | 75 | 75 |
| SVG text | 90 | 90 |
| Towns in six difficult styles | 450 | 450 |
| Public sites | 534 | 535 |

There were no negative-control exports in these runs. A Konak scene
in Türkiye was withheld even with nine exact labels. The harder test
combined sites and place names on 198 sparse layouts across 65 countries,
each rendered seven ways. It returned 1,165 accurate placements out of
1,386, withheld 221, and exported none of 2,772 altered layouts. Of the
198 ordinary versions 193 passed, compared with just 118 of the
washed-out versions. The other counts were 174 phone images, 173 with
tiny lettering, 178 with gaps, 165 with slanted labels and 164 tilted.

Two checks separate recognition errors from placement errors.

- With perfect labels and symbols on narrow layouts from the same
  gazetteer, the solver exported 17,142 of 18,000. It withheld almost
  every independently displaced layout and all 72,000 reflected,
  shuffled, scattered or collinear controls.
- The [public site evaluation](../tools/evaluate_public_sites.py) instead
  samples names and coordinates from OpenStreetMap, disables the regional
  matcher and gives the global matcher perfect text with noisy positions.
  Of 2,270 layouts, 466 qualified for automatic placement, 363 for review
  and 1,441 were withheld. No automatic placement exceeded the 48-pixel
  tolerance. There were no placements on the 4,540 negative controls.
  Coverage when the two sources disagree remains a limitation.

## Reproduction

Run from the repository root with the native package installed as described
in the [README](../README.md). The examples use a POSIX shell. For a
comparison, keep the evaluator and image files fixed and put the earlier
package on the import path. The optional legacy OCR dependencies must also
be installed to exercise the previous implementation. Git's archive below
contains only the earlier library.

```sh
export MAP_BOUNDARY_BLOCK_NETWORK=1
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p out/check/previous
git archive 04808e6 map_boundary_builder | tar -x -C out/check/previous
previous="$PWD/out/check/previous:$PWD"
current="$PWD"
PYTHONPATH="$previous" python -P -c 'import map_boundary_builder as m; print(m.__file__)'
```

Run the old and new real-image checks separately with empty caches. The
stress evaluator exits nonzero if any expectation fails. It still writes
the JSON report. The per-case `failures` list is more informative than
the process status.

```sh
real_images() {
  PYTHONPATH="$1" MAP_BOUNDARY_CACHE_DIR="$(mktemp -d)" \
    python -P -m map_boundary_builder.real_benchmark --no-ocr-cache --no-tesseract \
      --baseline benchmarks/baselines/real-hard-gate.json --out "out/check/$2.json"
}
real_images "$previous" previous
real_images "$current" current
```

For junctions use the matching extracts from the
[street sources](../tools/street_sources.json). The screenshots are local
fixtures. The checked files have SHA-256 digests
`fe15553f7a5cc018fd9e119abeb3078fec8cabcbdc5b9c0f4e25981bae2f90b1`
(Grand Rapids) and
`43334d7926fa2a48b5ea46ac4e34c77af71f00a9d6285bc6e9c0334c27bb15b8`
(San Francisco). Follow the [transit preparation steps](transit-geometry.md)
to include the agency maps. Omit both transit arguments to score just the
two screenshots. See also the [highway shield check](highway-shields.md).

```sh
placements() {
  PYTHONPATH="$1" python -P tools/evaluate_transit_placement.py \
    --pairs out/transit-pairs --out "out/check/placements-$2.jsonl"
  PYTHONPATH="$1" python -P tools/evaluate_junctions.py \
    --pairs out/transit-pairs --placements "out/check/placements-$2.jsonl" \
    --grand-rapids "benchmarks/real-screenshots/mm gr.jpg" \
    --san-francisco "benchmarks/real-screenshots/zoox-sf.webp" \
    --extracts out/points --out "out/check/junctions-$2.jsonl"
  PYTHONPATH="$1" python -P tools/evaluate_shields.py > "out/check/shields-$2.jsonl"
}
placements "$previous" previous
placements "$current" current
```

### Selection, boundaries and crossings

Rows below use the seed and rounds as the first two arguments. Reuse the
same seeds when comparing implementations and add fresh ones to probe
generalization. Each crossing round renders a through-road and a matching
divider. The last two switches exercise curvature and neighboring stubs.

```sh
selection() {
  seed=$1
  rounds=$2
  shift 2
  python -m tools.evaluate_selection --seed "$seed" --rounds "$rounds" \
    --out "out/check/selection-$seed-$rounds-${1:-basic}.jsonl" "$@"
}
selection 965173 10
selection 5454587 20
selection 4951086 20 --styles mixed same-mixed
selection 965173 10 --styles mixed same-mixed
partitions() {
  seed=$1
  rounds=$2
  shift 2
  python -m tools.evaluate_partitions --seed "$seed" --rounds "$rounds" \
    --out "out/check/partitions-$seed-$rounds-${1:-basic}.jsonl" "$@"
}
partitions 1312484 14
partitions 214736 18
partitions 18713493 32
partitions 88042172 28
partitions 571921 320 --crossings
partitions 17017941 500 --crossings
partitions 98443147 180 --crossings --curved
partitions 99381681 300 --crossings --curved
partitions 459128 180 --crossings --side-roads
partitions 5170789 200 --crossings --curved --side-roads
```

```sh
python -m tools.evaluate_block_maps --rounds 50 --seed 4974133 --out out/check/blocks1.jsonl
python -m tools.evaluate_block_maps --rounds 48 --seed 31849 --out out/check/blocks2.jsonl
python -m tools.evaluate_occlusion --out out/check/occlusion.jsonl
python -m map_boundary_builder.synthetic_benchmark --generate --count 48 --seed 78319 \
  --dataset-dir out/check/small --out out/check/small.json
python -m map_boundary_builder.synthetic_benchmark --generate --count 144 --seed 749838 \
  --width 800 --height 540 --dataset-dir out/check/extra --out out/check/extra.json
python -m tools.evaluate_reliability --per-city 0 --per-kind 264 --seed 209746184 --out out/check/outline1.json
python -m tools.evaluate_reliability --per-city 0 --per-kind 320 --seed 72659711 --out out/check/outline2.json
```
