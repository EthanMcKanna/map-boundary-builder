# Registration and latency evaluation

The reference release is `9ecb0d4`. Both builds processed the same 53
[public transit panels](transit-geometry.md) in four views each, in the
same order, locally with network access and OCR result caching disabled.
Measurements include the Python pipeline from opening the prepared image to
returning the result. They exclude browser, network and container startup.
The views are correlated. Eight additional views of two user-supplied
Leander images are excluded from this table.

| Measure | Previous | New |
|---|---:|---:|
| Median processing time | 328 ms | 145 ms |
| 95th percentile | 925 ms | 253 ms |
| Total processing time | 82.82 s | 31.90 s |
| Strict geometry passes | 143/212 | 163/212 |
| Mean pixel polygon IoU | 95.47% | 95.85% |
| Substantial holes matched / predicted | 12/13 | 12/12 |
| Automatic placements | 17 | 18 |
| Review drafts | 117 | 147 |
| No proposed placement | 78 | 47 |

On the 53 original panels, three completed automatically, 45 returned a
suggestion and five needed additional information. Across all public views,
one automatic placement moved to review, one draft was withheld and 32
previously unplaced views gained a draft. Two drafts became automatic.
No placement triggered the coarse wrong-region check. That check cannot
tell whether the streets line up. Every detected scale warning prevented
automatic export.

## Tracing and placement

The strict geometry test requires both overlap and ring correspondence.
CapMetro passed 47/48 views, DART 86/128, Pace 19/20 and VIA 11/16.
No previous strict pass was lost. In the separate synthetic stress run
with seed 849207, 480/480 passed at mean polygon IoU 99.16%.
A different stress seed (227979) had a miss. Road occlusion, disconnected
islands and schematic distortion remain difficult. See the
[landmark tests](landmarks.md) for isolated registration checks.

The historical hard gate fell from 32/78 to 29/78. Two rows use the same
Bay Area raster and penalize the updated extent. The other expects
“Inferred map area” where the current fit identifies the Bay Area.
The [highway shield check](highway-shields.md) measured a lower median
distance to the marked highways on both images, from 441 to 91 projected
meters on the raster and 226 to 98 on the SVG. Of 16 views across five
metros, six improved and ten were unchanged. The road reference and the
registration atlas share the same OpenStreetMap source. Neither test
establishes survey accuracy.

## Reproduction

Prepare the pinned artwork as described in the transit benchmark. Run each
build in a fresh process with the same machine, dependency versions and
atlas cache policy. The public benchmark directory should contain only the
53 public panels and truth masks.

```sh
export MAP_BOUNDARY_BLOCK_NETWORK=1
python -m tools.evaluate_transit_placement --pairs out/transit-pairs --out out/placement.jsonl
python -m tools.evaluate_zone_geometry --pairs out/transit-pairs --count 480 --seed 849207 --stress --out out/geometry.json
python -m tools.evaluate_shields
```

## Compressed street maps

The follow-up checks six rendering styles at difficulty 3. A pass requires
the correct city, at least 95% geographic polygon IoU and less than 150
projected meters of error at **every** viewport corner. The renderer and
matcher share a street atlas. These runs test robustness to distortion,
occlusion, scale and styling within covered cities. They cannot measure
coverage of new cities or performance on independent basemaps.

```sh
export MAP_BOUNDARY_BLOCK_NETWORK=1
python -m tools.evaluate_map_challenge --level 3 --seed 89662912 --rounds 6 --out out/road-1.jsonl
python -m tools.evaluate_map_challenge --level 3 --seed 195407217 --rounds 3 --out out/road-2.jsonl
python -m tools.evaluate_map_challenge --level 3 --seed 341898730 --rounds 3 --out out/road-3.jsonl
python -m tools.evaluate_map_challenge --level 3 --seed 773251932 --mirrors --out out/reflections.jsonl
python -m tools.evaluate_map_challenge --level 3 --seed 2089383633 --rounds 3 --out out/held.jsonl
```

The first four runs supplied development cases. All 1,170 original views
passed and all 90 mirrored controls were declined without export.
The final seed was run only after the changes were frozen. All 270
additional views passed. Rerunning this seed now constitutes regression
testing. Reserve a fresh seed to evaluate future changes.

## Follow-up on occlusion and scale

The run below adds 90 difficult originals and their mirror controls to
the compressed street-map suite. Including the previous runs, 1,530/1,530
originals met all three criteria and 180/180 mirrored controls declined.
The new upright check recovered a 218 by 317 Atlanta thumbnail with
97.7% geographic overlap and 13.4 projected meters of worst corner error.

```sh
python -m tools.evaluate_map_challenge --level 3 --seed 1770289545 --mirrors --out out/additional.jsonl
for seed in 310756252 212037935 849207 227979 871153 20607121 214946377 82719844; do
  python -m tools.evaluate_zone_geometry --count 480 --stress --seed "$seed" --out "out/zones-$seed.json"
done
```

Treat these seeds as regression data. The last geometry seed prompted
a fix for clipped roads that resembled a detached service area. In that
batch, cases 34 and 477 still missed the ring criteria despite high area
overlap. See [occluded islands](transit-geometry.md#occluded-islands) for
a separate test that deliberately hides much of the small island's tint.
