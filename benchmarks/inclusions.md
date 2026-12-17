# Verifying islands under labels

A map label can erase the tint inside a region. It can also cover a
genuine unpainted exclusion, or a smaller region inside that exclusion.
Filling every hole changes the meaning of the map.

On a single automatically selected footprint, the verifier compares the
exposed map with the tint in the rest of the footprint. It checks local
openings on a 96 × 96 grid. A learned mask estimates three quantities,
the opening, the island and evidence that an island exists. Paint and
edge measurements check those estimates in the original coordinate
system. A revision cannot change the exterior, invent an opening or
invalidate the polygon. The diagnostics count inferred islands and
the GeoJSON includes that count when present. An island completely
hidden by an opaque symbol may be impossible to distinguish from bare
map. Check inferred islands against the source before exporting.

## Training

The generator creates two versions of every scene with identical
lettering and streets. Only one has an island. The second training
stage adds occluding features over the openings. This procedure
uses generated material throughout. Checkpoints can vary with
hardware, library versions and installed fonts.

```sh
python -m tools.train_inclusions --device mps --steps 32000 --seed 2571837609 \
  --output out/inclusions/base
python -m tools.train_inclusions --device mps --steps 16000 --seed 299245922 \
  --tune out/inclusions/base/032000.pt --output out/inclusions/tuned
python -m tools.export_refiner inclusions out/inclusions/tuned/016000.pt \
  out/inclusions/inclusions_v1.onnx
```

## Checks

The [cutout benchmark](../tools/evaluate_cutouts.py) scores the
actual automatic segmentation and vectorization path with the packaged
model. It matches holes and islands one to one. It requires at least
0.95 overlap for the full mask, 0.66 for every opening and 0.50 for
every island. Spurious features, missing features, extra choices and
invalid polygons fail even on nearly perfect whole-map masks.

```sh
for set in "338265704 37 208" "1355811632 83 149" "3291842248 91 192"
do
  set -- $set
  python -m tools.evaluate_cutouts --seed "$1" --rounds "$2" \
    --out "out/check/cutouts-$1.jsonl"
  python -m tools.evaluate_cutouts --seed "$1" --rounds "$2" --short "$3" \
    --out "out/check/cutouts-$1-$3.jsonl"
done
```
