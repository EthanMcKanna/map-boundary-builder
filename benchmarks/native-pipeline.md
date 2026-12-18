# Native pipeline measurements

This report compares the rewrite at `a2d95a1` with `04808e6`. The important outcomes are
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
| Median processing time | 323 ms | 72 ms |
| 95th percentile processing time | 1,170 ms | 237 ms |
| Sum of 53 timed executions | 21.69 s | 4.91 s |
| All strict expectations met | 29 / 78 | 42 / 78 |
| Median maximum corner discrepancy on 64 paired bounds | 389 m | 550 m |
| 90th percentile maximum corner discrepancy | 4,987 m | 4,978 m |

The table uses the default thread counts. In a second comparison with
one thread per stage, the median fell from 596 to 87 ms, the 95th
percentile from 1,216 to 230 ms and the total from 28.58 to 5.58 seconds.
The number of strict passes was the same in all three pairs of runs
under both configurations.

Both versions completed 68 cases, rejected nine negatives and had one
missing image. Two Las Vegas cases expected a sparse-label rejection
and produced an export on both versions. The rewrite found five and
four control points respectively. Twenty cases newly met every strict expectation.
Seven went in the other direction. Grand Rapids and Avride Dallas fell
below the point-count requirement. Robotaxi Austin and three Zoox San
Francisco variants fell below the confidence requirement. Two of the
four San Francisco variants exceeded the 1,000 m bound by 46 m. The eight
separate release checks all passed with their existing thresholds. They
allow failures on the stricter stress suite.

The median maximum corner discrepancy **increased**. Using a one-meter
dead band, it improved on 33 cases and got worse on 29. The largest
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

### Cloudflare release check

On December 18, 2026, both production domains reported
`pipeline-8ac5eaa0ab2235d8`. The served JavaScript and CSS matched the
release files. The live API returned one automatic export, offered two
and five alternatives on the corresponding maps, and returned the
chosen geometry when asked for the second region. The desktop and mobile
browser checks used the production API with the background map stubbed.

On a single generated Austin map, three warm uploads took 405, 318 and
320 ms from the client. Server processing took 123, 119 and 124 ms.
The first upload after the health check took 1,040 ms including 868 ms
on the server. These observations cover a single map on one network.
They do not estimate service-wide latency.

Four other live uploads used the same captions on light and dark maps,
with and without an opening beneath the central label. All four located
Austin and preserved the correct number of interior rings in GeoJSON.
Overlap with the original geometry ranged from 98.92% to 99.33%.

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

Three images with especially large historical bounds discrepancies have
additional street checks. For 17 marked junctions in Las Vegas the new
median error was 0.64 px and the worst was 2.76 px. For 17 in Tampa
these were 1.16 and 3.66 px. For 12 in Orlando they were 1.48 and 6.91 px.
The marks check the camera. They cannot establish that the extracted
area matches a particular published version of a service boundary.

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
was 70.45 pixels. Review still matters.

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
| Separate areas, one to five objects | 3,500 | 3,500 | 3,500 |
| Adjacent, nested and partitioned areas | 2,852 | 2,852 | 2,852 |
| Straight road crossing vs. an internal divider | 1,640 | 1,640 | 1,640 |
| Winding crossing vs. a winding divider | 1,960 | 1,960 | 1,959 |
| Straight crossings with neighboring dead ends | 360 | 360 | 360 |
| Winding crossings with neighboring dead ends | 1,400 | 1,400 | 1,399 |

Both misses in the crossing sets had the right number of choices.
The paired maps differ mainly in whether the dividing line
continues outside the paint. A real map may put an actual service-area
edge along a road, which makes this evidence ambiguous.

All 5,040 maps with a street grid had the right number of proposals,
the correct centers and the expected topology through export. Every
proposal reached 90% IoU. These include both shaded parcels and genuine
exclusions on light and dark backgrounds. A separate set of 540 partially
occluded areas produced one choice each, with mean IoU between 99.49% and 99.71% across
the four styles. The worst right edge was off by 36 pixels.

### Labels, roads and shields

On six individually traced screenshots, all 120 original and resampled
views passed. We also placed text inside the polygons, across the
edges and over the corners in 3,024 additional views. All produced one polygon with no holes, no
extra choices and unchanged topology through GeoJSON export. Of those,
2,869 also met the stricter shape test. This requires at least 98% IoU
and a maximum edge error of three pixels or 0.6% of the shorter image
dimension, whichever is larger.

All 20,695 generated street overlays produced one intact region with at
least 95% IoU. These development checks repeat some views with different
styles. They measure shape and selection independently of placement.
The [corner tests](corners.md) and [unfilled outlines](linework.md)
describe other cases where the boundary or an interior island can be lost.

### Mask accuracy

| Generated set | Images | Mean IoU | 5th percentile IoU | Missing |
| --- | ---: | ---: | ---: | ---: |
| Release set, 960 × 640 | 48 | 95.92% | 86.08% | 0 |
| Additional set, 800 × 540 | 144 | 96.85% | 92.04% | 0 |

Nine release masks and 17 additional masks had a different number of
parts or holes from the reference. The lowest IoUs were 61.79% and
28.45%. The generator sometimes draws only an outer stroke on a
transparent fill, leaving no visible indication of an internal hole.
It also includes visible exclusions without a stroke that the detector
can miss. All of these cases count in the scores above.

More difficult outlines remain a weak point. Three further runs of 264,
320 and 346 images per kind scored 91.66% mean IoU for outlines and
95.64% for mixed styles. Of 930 examples per kind, 805 outlines and 857
mixed styles reached 90% IoU. Missing masks count as zero, including
12 outlines and two mixed styles. The detector returned no area on
any of the 930 combined negatives. These
results describe the generated distribution and cannot rule out false
detections in unfamiliar screenshots.

## Registration and recognition

### Streets and traffic

The [map challenge](../tools/evaluate_map_challenge.py) measures the
final GeoJSON against a known polygon and checks the worst of the four
projected camera corners. A pass requires the right city, at least 95%
geographic IoU and a corner error under 150 projected meters. The
six rendering styles across 15 regions passed in 90 full views and
90 inset views. Another 66 inset views used separately rendered vector
roads across the 11 regions with available extracts. All 246 passed.
None of the 246 mirror controls produced exports.
The renderer and matcher share the geography.

The [traffic check](../tools/evaluate_traffic.py) isolates the colored
road matcher. Of 1,003 generated views it accepted 1,000 correctly and
withheld three. All 144 separately rendered vector views matched.
Neither mirrored scenes nor deliberately conflicting controls produced
a match in 2,294 trials. A 95th percentile worst-corner error of 11.41
projected meters on the vector views describes those synthetic cameras.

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
| Public sites | 535 | 535 |

There were no negative-control exports in these runs. The harder test
combined sites and place names on 198 sparse layouts across 65 countries,
each rendered seven ways. Accurate placements rose from 1,165 to 1,362
out of 1,386 over development. All 198 ordinary views and all 198 with
gaps passed, along with 192 phone images, 197 with tiny lettering, 196
with slanted labels, 197 tilted views and 184 washed-out views. On 240
additional layouts in the same seven styles, 1,651 of 1,680 passed.
Overall the pipeline withheld 53 of 3,066 views. It made no incorrect
exports or exports on the 6,132 altered controls.

The [place challenge](../tools/evaluate_place_challenge.py) also tested
sideways text and villages. All 432 original views passed, including
repeated views of the same 96 villages. None of 864 shuffled or mirrored
controls produced an export.

Two checks separate recognition errors from placement errors.

- With perfect labels and symbols on narrow layouts from the same
  gazetteer, the solver exported 17,621 of 18,000. It withheld all but
  two independently displaced layouts and all 72,000 reflected,
  shuffled, scattered or collinear controls.
- The [public site evaluation](../tools/evaluate_public_sites.py) instead
  samples names and coordinates from OpenStreetMap, disables the regional
  matcher and gives the global matcher perfect text with noisy positions.
  Of 2,270 layouts, 459 qualified for automatic placement, 363 for review
  and 1,448 were withheld. No automatic placement exceeded the 48-pixel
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

To reproduce the single-thread comparison, export these settings before
running the same commands with fresh cache directories.

```sh
export MAP_BOUNDARY_MODEL_THREADS=1 MAP_BOUNDARY_OCR_THREADS=1
export MAP_BOUNDARY_PROPOSAL_THREADS=1 MAP_BOUNDARY_REGISTRATION_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

For junctions use the matching extracts from the
[street sources](../tools/street_sources.json). The screenshots are local
fixtures. The checked files have SHA-256 digests
`fe15553f7a5cc018fd9e119abeb3078fec8cabcbdc5b9c0f4e25981bae2f90b1`
(Grand Rapids) and
`43334d7926fa2a48b5ea46ac4e34c77af71f00a9d6285bc6e9c0334c27bb15b8`
(San Francisco). Follow the [transit preparation steps](transit-geometry.md)
to include the agency maps. Omit both transit arguments to score just the
five screenshots. See also the [highway shield check](highway-shields.md).

```sh
placements() {
  PYTHONPATH="$1" python -P tools/evaluate_transit_placement.py \
    --pairs out/transit-pairs --out "out/check/placements-$2.jsonl"
  PYTHONPATH="$1" python -P tools/evaluate_junctions.py \
    --pairs out/transit-pairs --placements "out/check/placements-$2.jsonl" \
    --grand-rapids "benchmarks/real-screenshots/mm gr.jpg" \
    --san-francisco "benchmarks/real-screenshots/zoox-sf.webp" \
    --real-screenshots benchmarks/real-screenshots \
    --extracts out/core41 --out "out/check/junctions-$2.jsonl"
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
selection 24435692 48 --styles day night pastel same outline mixed same-mixed
selection 1198570002 52 --styles day night pastel same outline mixed same-mixed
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
partitions 146879521 500 --crossings --curved
partitions 459128 180 --crossings --side-roads
partitions 5170789 200 --crossings --curved --side-roads
partitions 809167337 500 --crossings --curved --side-roads
```

```sh
python -m tools.evaluate_block_maps --rounds 50 --seed 4974133 --out out/check/blocks1.jsonl
python -m tools.evaluate_block_maps --rounds 48 --seed 31849 --out out/check/blocks2.jsonl
python -m tools.evaluate_block_maps --rounds 90 --seed 184643045 --out out/check/blocks3.jsonl
python -m tools.evaluate_block_maps --rounds 120 --seed 504837623 --out out/check/blocks4.jsonl
python -m tools.evaluate_block_maps --rounds 112 --seed 918584187 --out out/check/blocks5.jsonl
python -m tools.evaluate_screenshot_outlines --stress --output out/check/scales.jsonl
python -m tools.evaluate_screenshot_outlines --overprints 168 --seed 68940520 --output out/check/labels.jsonl
python -m tools.evaluate_occlusion --out out/check/occlusion.jsonl
python -m map_boundary_builder.synthetic_benchmark --generate --count 48 --seed 78319 \
  --dataset-dir out/check/small --out out/check/small.json
python -m map_boundary_builder.synthetic_benchmark --generate --count 144 --seed 749838 \
  --width 800 --height 540 --dataset-dir out/check/extra --out out/check/extra.json
python -m tools.evaluate_reliability --per-city 0 --per-kind 264 --seed 209746184 --out out/check/outline1.json
python -m tools.evaluate_reliability --per-city 0 --per-kind 320 --seed 72659711 --out out/check/outline2.json
python -m tools.evaluate_reliability --per-city 0 --per-kind 346 --seed 3326953721 --out out/check/outline3.json
```

### Street overlays

```sh
streets() {
  seed=$1
  count=$2
  shift 2
  for style in "$@"; do
    python -m tools.evaluate_street_overlays --seed "$seed" --count "$count" \
      --style "$style" --out "out/check/streets-$seed-$style.jsonl"
  done
}
streets 297154827 760 muted
streets 330728531 1650 muted
streets 83533821 285 pale ink muted outline tint night
streets 29596714 1080 pale ink tint
streets 133492212 1365 pale ink tint
streets 553967821 600 tint ink pale muted night outline
streets 987634033 1400 night tint muted
streets 37110871 1440 pale
python -m tools.evaluate_map_challenge --level 3 --mirrors --seed 415763 --out out/check/full.jsonl
python -m tools.evaluate_map_challenge --level 3 --mirrors --seed 193741 --card --out out/check/phone.jsonl
python -m tools.evaluate_map_challenge --level 3 --mirrors --seed 71895316 --card \
  --vectors .cache/map-boundary-builder/overpass --out out/check/vectors.jsonl
```
