# Service zones and exclusions

The transit benchmark uses 53 public map panels from 19 pinned agency PDFs.
Run the preparation step in an evaluation environment with Poppler
(`pdftoppm` and `pdftocairo`) and PyMuPDF installed. Neither is needed in
the web service. Use the repository root as the working directory.

```sh
python -m tools.prepare_transit_eval --cache out/transit-pdfs --out out/transit-pairs
python -m tools.evaluate_zone_geometry --pairs out/transit-pairs --count 0 --out out/transit.json
python -m tools.evaluate_zone_geometry --seed 7891 --count 90 --out out/topology.json
python -m tools.evaluate_zone_geometry --seed 8143 --stress --count 144 --out out/stress.json
```

Use an empty output directory for the pairs. Each source in
[transit-sources.json](transit-sources.json) has a digest. A changed edition
needs a new review of its map panels, paths and legend location. The project
does not redistribute the source artwork.

## How to read the scores

Each panel contributes a full view, crop, recompressed smaller crop and
dark-framed screenshot. They are four views of the same map. The reference
comes from the PDF draw operations, before extraction. The CapMetro masks
use the Pickup fill paths with header and legend artwork removed. The
DART masks use the clipping paths around the shaded gradient tiles. Pace
and VIA use the vectors in each map panel. Overprinted stations, road
casings, inset maps and tiny seams between gradient tiles can make these
references ambiguous in the raster image.

Both the raw mask and the rasterized pixel polygon must overlap the
reference by at least 95% intersection over union. The strict score also
requires a one-to-one match for every substantial outer ring and exclusion,
including islands inside holes. Each matched pair must reach 60% overlap.
The minimum ring area is the larger of 120 pixels and 0.04% of the image.
Extra rings and failed extractions count as misses. These scores measure
tracing in image space. They cannot establish geographic placement on
a schematic transit map.

## Release comparison

| Source | Panels | Previous strict passes | New strict passes | New mean polygon IoU |
| --- | ---: | ---: | ---: | ---: |
| CapMetro Pickup | 12 | 17/48 | 45/48 | 97.8% |
| DART GoLink | 32 | 0/128 | 75/128 | 94.5% |
| Pace On Demand | 5 | 0/20 | 19/20 | 97.5% |
| VIA Link | 4 | 0/16 | 4/16 | 93.9% |
| All | 53 | 17/212 | 143/212 | 95.5% |

The comparison used commit `1e5f041` as the baseline. Mean polygon IoU
was 45.7% on that commit. The new extractor reached 90% overlap on 193
views. Remaining errors include thin or disconnected DART corridors
hidden by rail lines and station boxes, small inlets and VIA water features
that share the zone's ink. All 12 reference holes across the four views of
three GoLink maps were matched. There was one extra ring on a CapMetro map.

The generated benchmark independently draws a wavy zone with one to five
exclusions, optional detached areas and nested islands. The stress option
adds dark palettes, rotation, resampling and another JPEG encode.
Development runs used the two seeds above and stress seed 75396511
(300 maps). Stress seed 13517093 was set aside for 256 additional cases.
Use fresh seeds for future changes. The generated shapes are simpler than
real networks with overlapping routes.

## Occluded islands

This diagnostic isolates the enclosed-fill classifier on tiny, road-obscured
islands. Each scene includes one island inside a cutout and three distractors.
The separate symbol has the exact same ink and occlusion as the island.
We count hits at the four centers. An abstention misses the island. Use
the geometry suite separately to test polygon IoU and ring correspondence.

```sh
python -m tools.evaluate_island_visibility --seed 234658
python -m tools.evaluate_island_visibility --seed 185492772
```

| Test | Island hits | Outside symbol hits | Road hits | Letter hits |
|---|---:|---:|---:|---:|
| Development, previous build `478a243` | 48/400 | 42/400 | 0 | 0 |
| Development, updated | 288/400 | 42/400 | 0 | 0 |
| Additional seed, updated | 285/400 | 50/400 | 0 | 0 |

Only island hits are desirable. The comparison uses the same generated
images in both builds. The extra seed was evaluated after choosing the
color test. A detached marker can still resemble a genuine satellite,
and severe occlusion can hide the only usable ink on a small island.
