# Offline registration data

The application bundles geographic references so it can match map evidence
locally. The databases and models have their own licenses. A reference
coordinate may represent a neighborhood centroid, a station or the center
of a park. It can differ from the position chosen by a map publisher.

## Global places

[GeoNames](https://www.geonames.org/) data is available under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
We filtered the [download tables](https://download.geonames.org/export/dump/),
normalized names, made alternate lookup keys, rounded coordinates, removed
unused attributes and duplicates, and compressed the results. The tables
are separate from the OpenStreetMap extracts. Counts are rows, including
alternate spellings of the same feature.

| Table | Rows | Contents |
| --- | ---: | --- |
| places.tsv.gz | 243,356 | Populated places in cities500 and their ASCII spellings |
| aliases.tsv.gz | 160,265 | Additional spellings for larger cities and capitals |
| neighborhoods.tsv.gz | 174,847 | Populated-place sections (PPLX) |
| villages.tsv.gz | 287,312 | Inhabited places below 500 residents (PPL and PPLL) absent from cities500 |
| qualifiers.tsv.gz | 4,117 | Country and first-level administrative names and codes |
| public_sites.tsv.gz | 293,701 | Selected parks, stations, airports, universities and other landmarks |
| omissions.tsv.gz | 5,421 | Candidate readings of existing towns, districts and landmarks when the reader misses a glyph |

Fifteen landmark entries lack a country code. Their coordinates can still
corroborate a placement. They never supply a country hint.
The omissions table contains no new locations. Its readings require
independent map symbols and never count as exact matches.

These are the input SHA-256 digests for the snapshot downloaded on
December 16, 2026. GeoNames publishes changing files. Keep these source
archives to rebuild exactly or record new hashes when refreshing.

```text
6083a3621e21cfbfaddcae58afdbca580d363a2e87aee452c83438c815a988aa  cities500.zip
2e4867f5397acb056ea26377601b57af37cb4c81399770225018e9e439e91ad3  admin1CodesASCII.txt
79f8f59ea01cbb40438bf1856dd6c2ff201f03f8fc72d0530b2646aaf603ef04  countryInfo.txt
a8a4eec508ebb37449f989abceaa7a5214ec616f1419decc922d80f4968089ae  allCountries.zip
```

Place the four files together in a working directory (here `out/names`).
Run the following commands from an installed checkout. The final step
prepares optional local caches.

```sh
python -m tools.build_places out/names/cities500.zip --world out/names/allCountries.zip
python -m tools.build_site_index out/names/allCountries.zip
python -m tools.build_omissions
python -m map_boundary_builder.place_index
```

## OpenStreetMap

Road geometry, regional landmarks and local place data are
© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

- `local.tsv.gz` has 11,579 rows derived from the packaged OSM place
  and geocoder seeds. The place builder writes it separately.
- `road_atlas.npz` has 15 standard tiles at 32 projected meters per pixel,
  the Bay Area regional highway tile at 64 and a Grand Rapids detail tile
  at 8. Tile metadata includes the cache key and OSM timestamp. These are
  road images. They contain no service boundaries or target camera positions.
- `streets.npz` stores approximate name locations. `named_roads.npz` stores
  447,637 segments in 13 regions with name and region indexes.
  `landmarks.npz` contains regional point features.

Use the bounds in [road_atlas_cities.json](../tools/road_atlas_cities.json)
to populate the local Overpass cache with the geometry query used by
`osm_roads.load_overpass_roads`. For named segments, the
[street manifest](../tools/street_sources.json) identifies the expected
cache entries and extra gzipped extracts, with SHA-256 hashes. See the
[regional source instructions](../benchmarks/landmarks.md#rebuilding-the-data).
These offline builds require the matching inputs.

```sh
python -m tools.build_road_atlas
python -m tools.build_street_names --extracts out/points
python -m tools.build_named_roads --extracts out/points
```

Use `python -m tools.build_road_atlas --only "Grand Rapids"` to replace
one tile while preserving the other tiles from the packaged base. To add
an area, first add its center, bounding box and resolution to the manifest.

## Civic and model data

`civic.tsv.gz` uses NCES EDGE public schools 2024–25 and the IMLS Public
Libraries Survey FY2024. See [sources and rebuild commands](../benchmarks/landmarks.md#rebuild-the-local-reference-data).
The text reader uses [PP-OCR models and dictionaries](ocr_models/README.md).
The service boundary model is trained on procedurally generated maps.
