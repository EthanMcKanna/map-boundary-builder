# Printed map placement

The fallback pairs repeated colored symbols with nearby high-confidence OCR
labels. It fits a rotation, translation and uniform scale in Web Mercator.
It requires at least four distinct sites spread across two dimensions. Each
site must also be predictable from the remaining sites. Competing placements
with equal support and substantially different corners cause abstention.
The resulting GeoJSON identifies the source as `ocr-georeference:civic-markers`.

The marker center can differ from the entrance or address of a building.
Check independent landmarks before relying on the placement. A printed service
zone may be distorted even when the symbol positions agree. Manuals and
schematics with a recognized “not to scale” warning retain their pixel trace
for manual placement.

## Rebuild the local reference data

Download the [NCES EDGE public school locations for 2024–25](https://nces.ed.gov/programs/edge/data/EDGE_GEOCODE_PUBLICSCH_2425.zip)
and [IMLS FY2024 Public Libraries Survey CSV archive](https://www.imls.gov/sites/default/files/2026-06/pls_fy2024_csv.zip).
The builder verifies both archive hashes before reading them. The compressed
index stores postal city, state, facility type, institution name and coordinates.
It covers US schools and public library outlets within the builder's geographic
bounds. It does not cover every institution or every kind of landmark.

```sh
python -m tools.build_civic_index EDGE_GEOCODE_PUBLICSCH_2425.zip pls_fy2024_csv.zip map_boundary_builder/civic.tsv.gz
python -m tools.evaluate_landmarks --seed 781143 --count 2500
```

## What the test measures

The evaluator samples real town inventories without replacement, so a run
can exhaust the available towns before reaching the requested count. It
renders symbols at known positions with random scale, rotation, position noise
and a displaced marker. It supplies the text boxes directly. A pass requires
the right town and less than 24 pixels of error at **every** corner of the
920-pixel image. A separate reflected layout checks for false matches.

The example seed produced 2,218 layouts. Of these, 1,654 passed, 559 were
declined and 5 were accepted outside tolerance. No reflected layout was
accepted. These are simulated placements using the reference index itself.
They do not measure OCR quality, independent geographic accuracy or the rate
of automatic placement on real uploads. Measure the polygon separately using
the [transit and exclusion benchmark](transit-geometry.md).
