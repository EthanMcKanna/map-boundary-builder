# Map Boundary Builder

`map-boundary-builder` turns a service-map screenshot into a georeferenced
GeoJSON polygon. It ships as a CLI, a local browser workspace, and a hosted
Cloudflare app.

The CLI and both web servers share the same pipeline.

```
          ┌─ segment → polygonize ─┐
decode ───┤                        ├─ locate → georeference → export
          └─ read labels ──────────┘
```

1. **Segment.** The extractor traces distinct overlays at native resolution.
   It checks color consistency, coverage, stroke closure and perimeter support
   before accepting a region. A tap selects the connected patch of similar
   color around that point. Ambiguous images and explicit model settings use
   the packaged ONNX model (`boundary_v1`, ~24.6 MB). LAB clustering covers
   degenerate predictions.
2. **Locate.** OCR reads map labels (RapidOCR/ONNX, with local Tesseract as a
   CLI fallback). The first fit uses local OpenStreetMap data. When there
   is no city hint and the fit fails, an index of bundled place names
   looks for at least five distinct, geographically consistent labels.
   Ambiguous clusters are rejected. Printed maps can also use at least four
   [school and library markers](benchmarks/landmarks.md) in one town.
   A second offline index covers named landmarks in 35 regions. It pairs
   printed symbols with their captions, tests the fit on omitted sites
   and checks uncertain placements against independent street geometry.
   If those fits fail, a separate matcher
   checks the visible street network against a local road atlas. Tesseract
   and live lookups can fill remaining gaps.
3. **Georeference.** A rotation-aware Web Mercator transform is fitted from
   label control points with residual gates, optionally refined against OSM
   road geometry. The fitter scores batches of point pairs and uses
   triples for small sets of up to 32 controls. Rotations beyond 20°
   require at least five well-distributed inliers, support from two thirds
   of the controls and a 90th-percentile error of at most 20 pixels.

When the city cannot be inferred, the pipeline does not fail: it returns a
`needs_city` result carrying the extracted boundary and the labels it could
read, and the CLI/web UI ask you for the city and finish georeferencing
without re-extracting. If there is a `suggested_placement`, **Review placement**
opens an approximate starting view in the editor. Check landmarks, adjust
with pins and save a copy. Recognized “not to scale” diagrams require manual
review even when landmarks match. A single global transform cannot correct
local distortion on a schematic.

The browser requests `preview=vector` for supported raster uploads. It draws
the final pixel geometry over the original, preserving interior rings and
detached components. API clients that require a rendered overlay should
leave `preview` unset or request `compact`.

## Quick Start

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .

.venv/bin/map-boundary \
  --image /path/to/service-map.png \
  --output out/boundary.geojson \
  --debug-dir out/debug-boundary \
  --print-summary
```

The output is a GeoJSON `FeatureCollection` with the polygon in
longitude/latitude coordinates plus metadata describing extraction and
georeference confidence.

CLI exit codes: `0` success, `1` failure, `3` city needed (with `--no-input`;
on a terminal the CLI prompts for the city instead). `--city "Austin, TX"`
supplies it up front. `--seed-x/--seed-y` and `--target-color` optionally
steer which region is selected when a screenshot contains several candidates.

## Requirements

- Python 3.12
- Internet access for OpenStreetMap/Nominatim lookups during georeferencing
  (bundled read-only seed caches cover common lookups; `MAP_BOUNDARY_BLOCK_NETWORK=1`
  forces seed-only operation)
- Optional: local Tesseract (`brew install tesseract`) as a CLI OCR fallback

## Runtime settings

Segmentation and OCR run concurrently. The default thread counts share the
available CPUs, accounting for affinity and Linux cgroup v2 quotas. Set
`MAP_BOUNDARY_MODEL_THREADS` or `MAP_BOUNDARY_OCR_THREADS` to tune them for a
specific deployment. The summary reports `segment_s` and `ocr_s` separately.
They overlap, so use `extract_s` for elapsed extraction time. Deferred
Tesseract work is included in georeferencing time.

On Apple Silicon, the packaged model defaults to OpenCV DNN. The model
weights are unchanged. Its ONNX graph includes explicit convolution kernel
sizes so either runtime can read it. OpenCV uses a shared thread pool,
capped at the model thread count at import. Other platforms and custom
models default to ONNX Runtime. Set `MAP_BOUNDARY_MODEL_BACKEND=ort` to
force ONNX Runtime or `opencv` to try DNN for the packaged model. The
latter falls back to ONNX Runtime if the graph or a kernel is unsupported.

The longest side of a large SVG defaults to 1600 pixels. Set
`MAP_BOUNDARY_SVG_RASTER_MAX_DIMENSION=0` to retain native resolution.
Supplying a seed point also preserves native SVG coordinates. Raster inputs
keep their source dimensions. Low-support predictions on trip itineraries
and very small diffuse masks are rejected unless a seed or color is supplied.

`MAP_BOUNDARY_LOOKUP_SECONDS` defaults to 12. After local matching, the
pipeline waits up to that many seconds for the entire live fallback,
including geocoding, Overpass and any extra matching work. Local extraction
and fitting run outside this budget. On timeout the pipeline keeps the
pixel outline, sets `live_lookup_timeout` in the summary and skips result
caching. A blocked provider may finish in the background. Failed provider
queries can be retried on the next run. Setting the budget to zero or
setting `MAP_BOUNDARY_BLOCK_NETWORK=1` disables live lookups.
The packaged place data has limited geographic coverage and live geocoding
defaults to the US.

## Interactive Web Tool

```bash
.venv/bin/map-boundary-web
```

Open `http://127.0.0.1:8765`, drop in a screenshot, and run the builder. The
app streams each stage, previews the extracted mask, renders the boundary on
a map, and offers the GeoJSON for download. An optional **City** field
overrides auto-detection; when a run ends in *city needed*, the app shows
what it extracted and asks inline. The server can reuse the mask and labels
for two minutes when the image digest and settings still match. It holds at
most eight prompts with up to 32 MiB of masks in total. A changed upload,
expired prompt, or restarted container triggers a fresh run.

### Align, verify and compare

* Tap a colored zone in **Original** before running to guide selection.
  In streaming mode, **Draft** shows the preliminary trace during placement.
  A finished outline can differ from the draft. For maps explicitly marked
  as unscaled, use manual placement and treat distances as approximate.
* Choose **Align & edit** to inspect the screenshot over the basemap. Adjust
  opacity, move, scale or rotate the overlay, or use **Vertices** to drag a
  corner. **Brush** adds or erases areas, including islands and holes.
  Each stroke can be undone. **Save a copy** preserves the original.
  **Pins** lets you pair two well-separated screenshot landmarks with
  their basemap locations. Check a third landmark before saving. If the app
  needs a city, choose **Place manually**, pan or enter latitude and longitude,
  and choose **Place on this view** to start.
* **Check roads & shoreline** compares the current placement with visible map
  features in a browser worker. It needs loaded vector tiles and an approximate
  starting location. It cannot find an unknown location worldwide. The residual
  measures agreement among matches, not absolute positioning accuracy.
  Review any suggestion before applying it. **Save a copy** validates the
  outline and creates a separate result in local history.
* Choose **Compare maps** from the first result. Select a saved boundary or
  upload a second image. Check the before/after order and use **Swap maps**
  if necessary. Review added, removed and retained coverage in mi² or km².
  **Download changes** exports those regions as GeoJSON. Small changes may
  reflect differences in alignment. Check both placements before interpreting
  the comparison.

The editor and comparison tool send geometry to `POST /api/geometry` for
validation and spherical area estimates. Requests are limited to 1 MB and
6,000 coordinates per boundary. Highly interleaved boundaries, antimeridian
crossings and locations outside Web Mercator are unsupported. Run the worker
tests with `node --test tests/registration.test.cjs`.

### Hosting

The production app at [mapboundary.app](https://mapboundary.app) serves
static assets from a Cloudflare Worker. It forwards API requests to a
Cloudflare Container running the Python web server. The Worker configuration
in `wrangler.jsonc` covers both the apex and www domains. The container is
configured to sleep after two idle minutes and keeps generated artifacts on
ephemeral storage. Download the GeoJSON before leaving the session.

The repository also includes the Vercel serverless entry point in
`api/index.py`, which caches successful results by image content.

When a web generation fails or looks wrong, the UI can create a GitHub debug
report (`GITHUB_REPORT_TOKEN` in the deployment environment; the reported
screenshot is stored publicly and the user is warned first).

## The Model

`models/boundary_v1.onnx` is a ResUNet (3×416×416 RGB in,
mask logits out) trained by `tools/train_synthetic_model.py` on the
procedural generator in `map_boundary_builder/synthetic/`. The generator
domain-randomizes overlay hue, opacity, stroke style (solid/dashed,
outline-only), patterns, distractor overlays, UI chrome, JPEG artifacts, and
basemap style, so the model generalizes across providers instead of
memorizing palettes. The decision threshold is calibrated on a held-out
synthetic split and stored in the `.onnx.json` sidecar.

Retraining:

```bash
.venv/bin/python tools/train_synthetic_model.py \
  --dataset-dir out/train-boundary \
  --count 8192 --image-size 384 --base-channels 24 --arch resunet
```

## Benchmarks and the Promotion Gate

- `map-boundary-synthetic-benchmark` scores raw masks against exact synthetic
  truth (IoU, boundary F1, topology, latency). Generate-and-score:

  ```bash
  .venv/bin/map-boundary-synthetic-benchmark \
    --dataset-dir out/synthetic-eval --generate --count 256
  ```

- `map-boundary-real-benchmark` runs the full pipeline over the real
  screenshot manifest (`benchmarks/real-screenshot-stress.json`, images
  resolved from `benchmarks/real-screenshots/`) and scores durable
  expectations for status, inferred city, bounding-box error and control
  points. The latency summary excludes missing files and reused results.
  To compare runs using packaged map data and fresh OCR, use a separate
  empty cache directory per run.

  ```bash
  MAP_BOUNDARY_BLOCK_NETWORK=1 MAP_BOUNDARY_CACHE_DIR="$(mktemp -d)" \
    .venv/bin/map-boundary-real-benchmark --no-ocr-cache --no-tesseract \
    --baseline benchmarks/baselines/real-hard-gate.json --out out/real.json
  ```

- `tools.evaluate_reliability` generates a fresh, reproducible set of label-free
  crops, mirrored controls, stroke-only maps, varied fills and non-map scenes.
  Run both revisions with the same seed. Choose a new seed for a final check.

  ```bash
  .venv/bin/python -m tools.evaluate_reliability --seed 618743 \
    --per-city 10 --per-kind 80 --out out/reliability.json
  ```

  Positive mask scores count a missing prediction as zero IoU. On negative
  scenes a prediction means the extractor produced a mask, even if geocoding
  would later reject it. For road matches, compare the number accepted, wrong
  cities, and center and worst-corner errors in projected meters. Errors cover
  accepted placements only. Mirrored crops should have zero accepted matches.
  These crops reuse the atlas and measure registration under zoom, rotation,
  compression and partial obstruction. Add `--windowed` to exercise phone
  panels and page margins with contrast-changing streets. Errors in this
  mode are measured at the original visible map center and corners after
  mapping back through the full screenshot. Use real screenshots to evaluate
  provider differences and the full pipeline.

- `tools.evaluate_street_fit` checks close-ups and larger tinted maps with
  known translation, scale, angle and compression. It measures center and
  worst-corner error for returned matches, and reports abstentions and
  accepted mirrors separately. Add `--end-to-end` to measure the geographic
  overlap of the exported GeoJSON with the known polygon. These generated
  scenes share the matcher's street data, so they cannot establish accuracy
  on a new provider or city.

  ```bash
  MAP_BOUNDARY_BLOCK_NETWORK=1 .venv/bin/python -m tools.evaluate_street_fit \
    --seed 951307 --per-city 6 --end-to-end --out out/street-fit.json
  ```

- `tools.evaluate_map_challenge` scores the actual GeoJSON against an exact
  camera and irregular polygon. A pass needs the right city, at least 95%
  geographic intersection over union and less than 150 projected meters of
  error at every screenshot corner. Missing exports fail positive cases.
  Mirrored controls must be rejected for a recognized reason. Internal
  errors fail the control. The JSON Lines output includes every result.

  Levels 0–3 add rotation, labels, a legend, compression, blur, uneven
  lighting and a GPS marker over the boundary. Use `--card` to place the
  map off-center in a phone screen. Use a new seed for a fresh challenge.
  The same seed across levels reuses some parameters. Treat those as
  related tests. The default renderer uses the 15 standard city tiles.
  With `--vectors` the renderer draws raw Overpass curves at display
  resolution with changed line weights and missing roads. Cities without a
  cached source are listed and skipped. Both paths share OSM geography
  with the matcher and cannot establish coverage outside the atlas.

  ```bash
  .venv/bin/python -m tools.evaluate_map_challenge --level 3 --seed 370143 \
    --mirrors --out out/challenge.jsonl
  .venv/bin/python -m tools.evaluate_map_challenge --level 3 --seed 911357 \
    --vectors .cache/map-boundary-builder/overpass --card --out out/cards.jsonl
  ```

- `tools/check_promotion.py` is the single gate: a fresh synthetic report
  must meet the committed pre-revamp v12 baseline, and the real manifest may
  not regress any previously-complete case to failure. Baselines live in
  `benchmarks/baselines/`.

## Georeferencing Model

The label fitter uses OpenStreetMap place names and public geocoding
services. Road geometry can refine a label fit. The pipeline also supports
near-north-up maps with few or no readable labels. A supplied city restricts
the road search. Otherwise a visible city name narrows the candidates.
With at most eight labels and no matching name, the initial search uses
all standard city tiles. If a busy map has no usable placement, the final
recovery pass can also search these tiles. Requesting more than three
OCR controls disables this road-only recovery.

Large near-monochrome maps and colorful overviews on pale backgrounds
first use a smaller OCR preview. On wide maps the matcher can search the
center where streets remain visible at higher detail. For tall phone
screenshots it can exclude a dark bottom panel. Both paths preserve the
original image coordinates and require at least seven matching patches
when using a cropped window. A verified road fit can finish the run
directly. Otherwise OCR retries at normal resolution.

On filled maps, the matcher uses local brightness to detect a street even
when its contrast reverses at the boundary. It reduces broad changes in
brightness during the search, then checks the original streets. Dimmed
close-ups can search a city center at four times the usual resolution.
Wide maps can use regional highways or retry on a smaller field of view.
The matcher verifies each proposal against fine street detail in a 5 × 5
grid. At least nine distributed patches must agree, with stronger support
required for weak matches. Disagreement between verified placements or
insufficient evidence leaves the regular pipeline available.

For a thin outline on a muted map, the matcher checks streets inside
the outline. When light and dark details are both common, it first
looks for both street colors at a consistent resolution and suppresses
bold text. Otherwise, it first looks for a single street color. If the
first search lacks support, it tries the other. Both searches require
nine matching patches and map them back to the original screenshot.

For a regional map with a dark border around a tint, or a bright border
around a gray fill, the pipeline can trace the center of the border before
OCR. It checks freeways across the bounding rectangle, including roads
outside the polygon, and suppresses bold text. At least ten distributed
patches must agree. Otherwise the normal segmentation and OCR paths run.

For difficult or rotated views, `street_consensus.py` searches an index
of street patterns at multiple scales and orientations. It estimates
local translations, fits a common translation, rotation and scale, then
resamples the original atlas. The final 7 × 7 grid must supply at least
ten consistent patches. Weak matches need more support. The whole view
must also predict the same shift. A stronger reflected grid can veto a
candidate even if it matches a different city. For a phone card, both
the polygon and its geographic transform are moved back into the full
screenshot coordinates before export.

A label fit can also seed the street search near an indexed metro.
The pipeline preserves precise fits with many supporting places.
For less certain fits it measures label residuals again at the proposed
position. Displaced labels can be dropped when the roads have broad
support. In those cases the exported control count can decrease. A
road-only result reports zero OCR controls.

The road matcher compares thin bright or dark strokes at multiple zoom
levels. Adjacent zooms that refine to the same location count as one
solution. It rejects competing placements and verifies translation and scale
with at least five spatially distributed patches. It estimates subpixel
offsets around local correlation peaks. A small rotation requires at least
seven patches and a substantial reduction in residual error. A weak global
match also requires a second successful alignment after rotation. It reports
`osm-road-correlation`, `road_score`, and `road_tie_points` separately
from OCR controls. Residuals on these fits measure agreement between
patches in projected meters. They do not measure absolute geographic
accuracy. A weak match leaves the other fallbacks available.

### Offline road data

`map_boundary_builder/road_atlas.npz` contains 15 city tiles at 32 Web
Mercator meters per pixel and a Bay Area regional tile at 64 meters per
pixel. The regional layer emphasizes highways and bridges across the bay.
Tile centers, query bounds, regional resolution and accepted regional
aliases are listed in `tools/road_atlas_cities.json`.
Each tile records its Overpass cache key and OSM timestamp. The atlas
contains no service polygons, screenshot coordinates or provider rules.

To extend the atlas, add a city with longitude/latitude center and a
west/south/east/north bounding box. Populate the local Overpass cache
with the geometry query in `osm_roads.load_overpass_roads` for each
bounding box. Run `PYTHONPATH=. .venv/bin/python tools/build_road_atlas.py`
from the repository root. The builder reads the cache offline and fails
on missing inputs. Changing the atlas invalidates the pipeline cache.

Road data and city metadata © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
