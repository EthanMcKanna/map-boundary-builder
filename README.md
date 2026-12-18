# Map Boundary Builder

Turn a map screenshot or SVG into a GeoJSON service area. The CLI, browser
workspace and HTTP handlers use the same [pipeline](map_boundary_builder/pipeline.py).
One clear area goes straight to placement. When several areas look plausible,
select one on the original image. The solver can place a map without reading
the city name.

## Quick start

Use Python 3.12 and a C++20 compiler. On macOS install the Xcode command
line tools. On Linux install a recent g++ and Python development headers.
Install any optional [accelerators](#build-and-runtime-settings) **before**
building. An editable install compiles the native modules in the checkout.
Reinstall after changing C++ sources or switching Python environments.

```bash
python3.12 -m venv .venv
MAP_BOUNDARY_BUILD_JOBS=2 .venv/bin/python -m pip install -e .
.venv/bin/map-boundary-web
```

Open [the local editor](http://127.0.0.1:8765). Drop in a screenshot and run
the builder. The solver uses local data by default. The interactive basemap
still needs network access to display its tiles.

To run from a terminal, supply an input image and a destination.

```bash
.venv/bin/map-boundary \
  --image /path/to/service-map.png \
  --output out/boundary.geojson \
  --debug-dir out/debug-boundary \
  --print-summary
```

The CLI prompts when it needs a choice or a city. Use `--no-input` in a
script. Read the JSON summary before deciding how to proceed.

| Exit | Outcome | Next step |
| --- | --- | --- |
| 0 | `complete` | Use the exported GeoJSON FeatureCollection. |
| 1 | Failure | Check the reason, image or extraction settings. |
| 3 | `needs_city` | Try `--city "Austin, TX"` or verify the placement in the editor. |
| 4 | `needs_selection` | Select a one-based ID from `proposals` with e.g. `--proposal 2`. |

A city constrains the search. It cannot determine scale or rotation by
itself. To target an area directly, use `--seed-x` and `--seed-y` in image
pixels or `--target-color` with a hex color. Leave `--proposal` unset when
using those options. A failed or unresolved run never writes a new
geographic boundary. Check the exit code before consuming an existing file.

## How it works

1. **Decode once.** Normalize orientation and transparency. Identify a
   possible map window inside a screenshot. Keep the transform to the
   original pixel grid for every crop and scale. Large path-only SVGs can
   use the native renderer. Supported SVG text is measured where it
   actually renders so editable maps can skip recognition.
2. **Find objects.** [C++ image kernels](map_boundary_builder/native) search
   a working image up to 768 pixels on its longer side. They compare local
   color shifts, closed strokes and connected regions. The
   [proposal selector](map_boundary_builder/proposals.py) groups compatible
   fragments, tests shared edges between adjacent zones, rejects duplicates
   and uses the packaged mask model on uncertain evidence. It preserves
   holes and detached components. Confident inputs need no chooser.
3. **Read evidence.** In parallel where CPU capacity permits, the
   [reader](map_boundary_builder/reader.py) finds oriented lines and
   recognizes batches of crops. It can retry low-contrast captions, inspect
   text near symbols or read a more detailed crop. Weak labels alone do
   not authorize a placement.
4. **Find and verify a projection.** Search for one translation, rotation
   and scale consistent with distributed labels, markers, streets or
   combinations of those observations. Check competing candidates and
   errors on withheld points. See [Georeferencing](#georeferencing).
5. **Export.** Check that the chosen outline lies inside the region
   supported by the fit. Project all rings to longitude and latitude,
   validate the result and write the GeoJSON with source and confidence
   metadata. Multiple objects share the observations and projection but
   can have different export decisions.

See the [measurements and known limitations](benchmarks/native-pipeline.md)
and [offline data sources](map_boundary_builder/DATA.md).

## Build and runtime settings

The required `_boundary_native` extension handles image processing, place
indexes, fitting, street search, tracing and projection. Python coordinates
these stages, model fallbacks, file formats and the server. The same
installation works without the following optional extensions.

| Work | Accelerated build | Fallback |
| --- | --- | --- |
| PNG decode and inflation | pkg-config and libdeflate | Pillow and gzip |
| Supported SVG paths | pkg-config, Cairo and Expat | resvg, then CairoSVG where available |
| Text detector and boundary model | Accelerate on Apple Silicon, or OpenBLAS and OpenMP on arm64 and x86-64 Linux with SIMDe headers on x86-64 | ONNX Runtime or supported DNN backend |
| Tiny text recognizer | Accelerate on Apple Silicon | ONNX Runtime |

For a complete Linux build use the [Dockerfile](Dockerfile). It checks the
accelerators during the build and precomputes the name indexes. On macOS
with Homebrew, `brew install pkg-config cairo expat libdeflate` provides
the optional codec libraries. Point `PKG_CONFIG_PATH` at the Expat pkgconfig
directory if necessary. Tesseract is an optional last reading attempt for
the CLI. The old Python OCR wrapper is available via the `legacy-ocr` extra.

- `MAP_BOUNDARY_BUILD_JOBS` controls compiler parallelism (default 1, max 4).
  At runtime, CPU affinity and Linux cgroup v2 quotas inform the defaults.
  Use `MAP_BOUNDARY_MODEL_THREADS`, `MAP_BOUNDARY_OCR_THREADS`,
  `MAP_BOUNDARY_PROPOSAL_THREADS` and `MAP_BOUNDARY_REGISTRATION_THREADS`
  to tune the individual operations. Stage timings overlap. Use elapsed
  time to compare runs.
- `MAP_BOUNDARY_MODEL_BACKEND` accepts `auto`, `native`, `ort`, `opencv`
  or `coreml`. `MAP_BOUNDARY_READER_BACKEND=ort` disables both native OCR
  kernels. The accelerated inference paths check the model digest before
  reading any weights. Replacing a graph uses a general inference engine.
  See [model sources](map_boundary_builder/ocr_models/README.md).
- To reduce cold-start work, run
  `.venv/bin/python -m map_boundary_builder.place_index`. The optional
  binary copies live in `MAP_BOUNDARY_INDEX_DIR` or the `indexes` directory
  under `MAP_BOUNDARY_CACHE_DIR` (default `.cache/map-boundary-builder`).
  Missing, stale or corrupt indexes fall back to the bundled tables.
- Decoded images are limited to 64 megapixels. SVGs default to a maximum
  dimension of 1,600 pixels. A seed preserves native SVG coordinates.
  `MAP_BOUNDARY_SVG_RASTER_MAX_DIMENSION=0` disables downscaling.
- `MAP_BOUNDARY_LOOKUP_SECONDS` defaults to **0**. A positive budget
  enables a last-resort geocoder request for up to six high-confidence
  place labels with a single city context. This can send the names and
  city to a public service. `MAP_BOUNDARY_BLOCK_NETWORK=1` disables these
  lookups even with a positive budget. Timeouts preserve the pixel
  boundary and skip result caching.

## Interactive web tool

Select a numbered outline or its matching swatch if several areas are
shown. A single clear object continues automatically. You can choose
while the map is being located. Press **1** through **5** to choose
directly, or use the arrow keys and **Enter** on the swatches. After a
choice, use **Change area** or **Esc** to revisit the other outlines.
Switching objects uses the same placement without a new upload or
another OCR pass.

When placement is uncertain, review the pixel outline and try a city,
preferably with a state or country. A hint entered at this step applies
only to the current image. The local server can reuse the mask
and labels for two minutes when the digest and settings still match.
It holds up to eight prompts and 32 MiB of masks in total. Expired
prompts or changed images require a fresh run. **Review placement**
opens an approximate suggestion when one is available. Manual pins
remain available when the place is unknown or the map is schematic.

### Calling the pipeline

Python callers can use `run_pipeline`, then
`complete_with_proposal(result, 2)` for `needs_selection`, followed by
`complete_with_city(image_path, selected, "Austin, TX")` if the selected
outcome still needs a hint.
`PipelineOptions(proposal=2)` supplies a known ID up front.

Both HTTP handlers accept the form field `proposal`. The local server
can stream progress and the final result in one request. Send a multipart
`POST /api/runs` with `Accept: text/event-stream`. On creation it replies
with HTTP 201, `X-Run-Id` and a `Location` pointing to the run. If the
stream ends early, reconnect with `GET /api/runs/{id}/events` to replay
the run without another upload. Without the event-stream header, the local
server returns a JSON ID and status URL. The serverless handler returns
the result as JSON.

The stream can include `proposals` before placement finishes. A terminal
`needs_selection` summary contains up to five numbered entries with
pixel geometry, anchor, bounds and a separate `outcome` per entry.
For a completed choice the GeoJSON is in `outcome.artifacts.geojson_inline`.
Use the terminal outcome for export. The early event is a preview.
`preview=vector` draws the final geometry over the original in supported
browsers. Omit it or request `compact` for a rendered preview.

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

## Georeferencing

The image coordinate system has its origin at the top left. The solver
uses a similarity transform in Web Mercator. It can account for a rotated,
cropped or resized map. Local stretching, perspective and diagrams with
different scales in different neighborhoods violate that model.

### Where the evidence comes from

- [Places](map_boundary_builder/alignment.py). A label can mean several
  places. Generate candidate correspondences from normalized names and
  restricted spelling searches. Solve for consistent groups, allowing
  outliers and limiting each observation to one vote. Keep geographically
  plausible alternatives until the geometry distinguishes them. This also
  supports groups of towns or neighborhoods with no title or central city.
- [Markers](map_boundary_builder/sites.py). A caption is often offset
  from its map position. Match the symbol near it when possible. Towns,
  stations, parks and civic landmarks can support a single fit. Sparse
  groups need a distinctive arrangement. Collinear markers, a competing
  reflected fit or an unstable solution after removing one observation
  can block export.
- [Streets](map_boundary_builder/atlas.py). Compare local light and dark
  line patterns against multiple scales and orientations of the offline
  atlas. A title or a weak label fit can reduce the search area. A
  verified street match can place even a label-free screenshot. Check
  local displacements across the view, refine the transform and test for
  competing or mirrored placements. A street-only fit reports zero OCR
  controls. Raising `--min-control-points` above three requires label
  support.
- [Printed maps](map_boundary_builder/diagrams.py). Measure distance
  from captions to the corresponding road segments. A caption can lie
  anywhere along its road. Verify the proposed view against independent
  visible strokes. Maps explicitly marked as unscaled still need review.

### Reading the outcome

The estimated pixel uncertainty and road residuals measure agreement
between observations. They cannot certify absolute geographic accuracy.
Even a plausible placement can be wrong when text or roads are displaced
for legibility. A fit with limited spatial support may cover one candidate
and leave another for review. The solver checks every ring of the
selected shape. It will not silently clip a boundary to the supported area.

Use the editor to check the result against well-separated landmarks.
When the outcome is `needs_city`, inspect `suggested_placement` if present.
A city hint can help distinguish locations with similar names. Where the
reference data is missing or the map is distorted, match pins manually
and treat derived distances and areas with caution.

See [data and rebuild instructions](map_boundary_builder/DATA.md) to
extend the place tables or road atlas.
