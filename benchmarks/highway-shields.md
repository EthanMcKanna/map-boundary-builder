# Highway shield placement check

This diagnostic measures alignment to named roads on ten local screenshots in five metropolitan areas. Six more views resize, compress, rotate or pad the same Bay Area PNG. The 16 views are correlated. Reporting each view separately keeps the repeated image from dominating a pooled score.

## Run offline

Use the project Python environment from the repository root. The screenshot files are outside version control. The manifest in `benchmarks/highway-shields.json` lists each filename, SHA256 digest, rendering width and manual pixel-center marks. The default directory is `benchmarks/real-screenshots`. Use `--images DIR` to change it or `--city Miami` to check a subset.

```sh
MAP_BOUNDARY_BLOCK_NETWORK=1 python -m tools.evaluate_shields
```

For an actual before and after comparison, run **the same evaluator and data** against each package. From the candidate checkout, set `BASE` to the absolute path of the earlier checkout, for example revision `9ecb0d4`. Use the same Python dependencies and frozen geocoder cache in both runs. The pipeline's OCR cache and Tesseract fallback are disabled.

```sh
export MAP_BOUNDARY_BLOCK_NETWORK=1
export MAP_BOUNDARY_CACHE_DIR="$PWD/out/accuracy/test-cache"
PYTHONPATH="${BASE:?set BASE to the earlier checkout}" python tools/evaluate_shields.py > before.jsonl
PYTHONPATH="$PWD" python tools/evaluate_shields.py > after.jsonl
```

Pair rows by `view` and compare `status` and the `pipeline` object. The per-shield distances follow the order of routes and centers in the manifest. A missing measurement is a failure to export. Keep these rows in the report. Only an actual rerun with the previous code measures a change in performance.

## Historical bounds

The optional `--historical` flag adds `hypothetical_legacy_bbox` for original images with an archived bounding box. This diagnostic stretches the current extracted area independently along each projected axis to match the archived bounds. It uses `bbox_approx` from the matching slug in `real-screenshot-stress.json`. It does **not** execute earlier code or modify any existing score. Some earlier references represent different coverage, even for images of the same city. The Houston Waymo PNG covers a smaller area than the SVG, while the two catalog rows share the same box.

## Measurement and provenance

Each point is the center of a visible highway shield marked by hand. The evaluator transforms each point into Web Mercator and measures the shortest distance to a polyline bearing that route's reference. Lower values indicate closer alignment. Distances are projected meters, which differ from ground distances. The test cannot measure displacement along a road or judge the extracted shape. Labels may be offset for readability. Tampa has only one shield and Orlando has two, so inspect their individual maps before drawing conclusions.

`highway-shields.json.gz` contains road data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), distributed under ODbL 1.0. The registration atlas also uses OpenStreetMap, so this measures agreement with that road network. The marks are independent of the pipeline's chosen transform.

The archive records the original Overpass response SHA256 and OSM timestamp for each city. The extents are in `tools/road_atlas_cities.json`. The source queries covered motorway, trunk, primary, secondary and, except in the Bay Area, tertiary ways. Retain way geometries whose semicolon-separated `ref` values match a marked route after trimming whitespace and a trailing ` Toll`. Group by city and route. Each line stores integer longitude/latitude pairs in units of 1e-7 degrees. The first pair is absolute and the rest are successive differences. No measurements use simplified geometry.
