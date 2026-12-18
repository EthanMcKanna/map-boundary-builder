# Selecting adjacent shaded areas

A map can show one translucent region over several kinds of terrain,
or several regions in different inks. The distinction matters to both
the picker and the exported coordinates.

The native tracer collects the main colours during its first pass.
When there are competing fills, a small convolutional network estimates
the painted surface, likely internal edges and evidence for a subdivision.
The joint solver uses pixels inside the regions to estimate each ink. It
checks for the same colour shift on visible land outside the paint to
avoid splitting a region at a park. It assigns obscured pixels to nearby
interiors, checks connectivity, and keeps a common outline for every pair
of neighbours. On thumbnails, the distance to an interior includes the
cost of crossing a divider or exposed paper. If an enclosed spot has weak
evidence, the decoder checks it at additional scales and orientations.
It can give several districts part of the rim of a single opening. A user
tap can bypass the joint solver.

The vector tracer splits shared paths at junctions and simplifies the
same path identically in both directions. This matters even where one
region has a perfectly straight edge and another meets it halfway along.

## What counts as a pass

Each pair of maps has the same paper, lettering, parks and two to five
districts. One member also has a real exclusion under a label. Both must
have exactly one proposal per intended district. Every proposal must
overlap its independently drawn target by at least 0.90 IoU in a
one-to-one matching. The checks compare island and hole counts for each
district and for their union. They also reject overlapping raster masks,
and verify shared edges in pixel coordinates and after GeoJSON projection.
The fixed test camera isolates segmentation and export from city lookup.

Run in the installed project environment from the repository root.

```sh
python -m tools.evaluate_shared_edges --seed 589351934 --rounds 40 --out out/edges-a.jsonl
python -m tools.evaluate_shared_edges --seed 962761562 --rounds 160 --out out/edges-b.jsonl
python -m tools.evaluate_shared_edges --seed 534373517 --rounds 360 --out out/edges-c.jsonl
python -m tools.evaluate_shared_edges --seed 1069241587 --rounds 520 --out out/edges-d.jsonl
```

### Crowded labels and gaps on dividers

`--stacked` positions three rows of type over the same small region.
`--straddle` centres the target on a divider. Removing an opening in the
middle of one district should change its hole count. Removing an opening
across the divider should usually change the hole count of the union
alone. The test derives the expected counts directly from the masks before
any text, roads, downsampling artefacts or JPEG noise can obscure the edge.

The first set below includes both members of every pair. The next two
commands render both members as well. For comparison with earlier runs,
count only rows with `excluded` true in those two sets.

| Development set | Passed | Correct proposal count |
| --- | ---: | ---: |
| Stacked text | 1,756 / 1,760 | 1,760 |
| Opening across a divider, stacked text | 708 / 710 | 710 |
| Opening across a divider, single line | 750 / 750 | 750 |

One genuine opening hidden under three labels on a 185-pixel map was
filled in. Five other misses preserved topology but fell short of 90%
IoU for at least one district. The seeds were used during development.
These rates measure regression coverage on this renderer.

```sh
python -m tools.evaluate_shared_edges --stacked --seed 532776051 --rounds 176 --out out/stacked.jsonl
python -m tools.evaluate_shared_edges --stacked --straddle --seed 48892571 --rounds 142 --out out/stacked-crossing.jsonl
python -m tools.evaluate_shared_edges --straddle --seed 827349013 --rounds 150 --out out/crossing.jsonl
```

On a further 8,000 maps we found that recovering detail around a small
opening sometimes broke a divider. When a district has little support,
the solver now retries with the original and refined divider scores
averaged. It changes the number of districts only if every replacement
has sufficient support. These are development cases.

| Label and opening position | Passed | Correct proposal count |
| --- | ---: | ---: |
| Stacked, inside | 1,989 / 2,000 | 2,000 |
| Stacked, across a divider | 1,992 / 2,000 | 2,000 |
| Single line, across a divider | 1,997 / 2,000 | 2,000 |
| Single line, inside | 1,994 / 2,000 | 2,000 |

The joint test passed on 7,972 maps, up from 7,964. Fifteen misses
changed topology in the union, including eight that also changed
topology within individual districts. The remaining thirteen missed the
per-district overlap target.

```sh
python -m tools.evaluate_shared_edges --stacked --seed 2804479522 --rounds 200 --out out/more-stacked.jsonl
python -m tools.evaluate_shared_edges --stacked --straddle --seed 1736205834 --rounds 200 --out out/more-both.jsonl
python -m tools.evaluate_shared_edges --straddle --seed 304935755 --rounds 200 --out out/more-crossing.jsonl
python -m tools.evaluate_shared_edges --seed 2914613190 --rounds 200 --out out/more-inside.jsonl
```

## Whole maps and phone cards

The paired test renders each map alone and again in a phone layout.
Any cropping of the standalone map is a failure. On an embedded map the
allowed discrepancy on each edge is the larger of three pixels or one
percent of screen width, rounded to the nearest pixel for the paired
test. The street atlas test uses a separate renderer and the unrounded
limit. Expected rectangles come directly from the screen compositor.

| Images | Passed | Largest edge error |
| --- | ---: | ---: |
| Standalone maps | 5,200 / 5,200 | 0 px |
| The same maps in cards | 5,200 / 5,200 | 4 px |
| Street atlas cards | 1,890 / 1,890 | 3 px |

These are regression sets used during development. They cover narrow,
centred margins, light and dark themes, compression and multiple map
styles. Results on them cannot predict the frequency of errors on other
layouts, asymmetric margins or photographs of devices.

```sh
python -m tools.evaluate_windows --count 640 --seed 192563739 --out out/windows-a.jsonl
python -m tools.evaluate_windows --count 1920 --seed 3291928998 --out out/windows-b.jsonl
python -m tools.evaluate_windows --count 2640 --seed 188092435 --out out/windows-c.jsonl
python -m tools.evaluate_windows --out out/windows-roads.jsonl --roads \
  193741 381413672 27451064 18561172 336777719 932501729 1164419 516064509 \
  443421376 68214662 27485644 282846617 429111423 533719 14567963 72094263 \
  72324458 29857613 811569273 1596186423 273827589
```

## Controls

The control renderer produces route screens without service areas,
documents, charts and scenery. A single object or a picker counts as a
false positive. Positive checks include small circles, rectangles and
districts on real street networks, so rejecting every simple shape would
fail other tests.

```sh
python -m tools.evaluate_controls --count 4608 --seed 198737673 --out out/controls-a.jsonl
python -m tools.evaluate_controls --count 4096 --seed 38165761 --out out/controls-b.jsonl
python -m tools.evaluate_controls --count 4096 --seed 813658569 --out out/controls-c.jsonl
```

## Rebuilding the field model

Training uses procedural maps and labels. The training renderer is
separate from the evaluation renderers. It generates the clean ownership
map before adding annotations. The last two stages add small districts,
overlapping labels and openings at varying positions. The final stage
increases the weight of spatially concentrated errors. We selected its 16,000-step checkpoint
from a 22,000-step learning rate schedule. The distributed model metadata
records the package versions and SHA-256. Rebuilding on a different
device or with different fonts may change the weights.

```sh
python -m tools.train_neighbors --device mps --workers 3 --batch 10 \
  --seed 2842542503 --steps 32000 --output out/neighbors/base
python -m tools.train_neighbors --device mps --workers 3 --batch 10 \
  --seed 33576729 --steps 18000 --varied --rate .0014 \
  --tune out/neighbors/base/032000.pt --output out/neighbors/varied
python -m tools.train_neighbors --device mps --workers 3 --batch 10 \
  --seed 2753461665 --steps 22000 --varied --sheets --rate .0011 \
  --tune out/neighbors/varied/018000.pt --output out/neighbors/sheets
python -m tools.train_neighbors --device mps --workers 3 --batch 10 \
  --seed 3200693113 --steps 20000 --varied --sheets --crowded --rate .00092 \
  --tune out/neighbors/sheets/016000.pt --output out/neighbors/crowded
python -m tools.train_neighbors --device mps --workers 3 --batch 8 \
  --seed 369783641 --steps 22000 --varied --sheets --crowded --occluded \
  --scatter --side 192 --rate .00079 --tune out/neighbors/crowded/016000.pt \
  --output out/neighbors/occluded
python -m tools.export_refiner neighbors out/neighbors/occluded/016000.pt \
  out/neighbors/neighbors_v1.onnx
```

After replacing the model and metadata in `map_boundary_builder/models`,
run `python -m tools.index_fields`, rebuild the native extensions, and
run `python -m tools.check_fields` to check numerical agreement.
