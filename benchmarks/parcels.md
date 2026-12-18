# Small maps with individually shaded lots

A gap between coloured blocks might be a street, a label or a real
exclusion. The reader first checks for repeated changes in brightness
across the sheet. A small convolutional network estimates coverage,
visible lot surfaces and whether the image is a parcel map. This lets
the reader compare the actual paint with exposed lots. It requests a
second scale only for uncertain small openings. Weak evidence or a
clipped edge sends the entire image back to the colour tracer.

Masks and the vector tracer both require a shared edge to connect two
pixels. The evaluator checks the number of selectable objects, minimum
IoU of 0.90 under one-to-one matching, coverage at each centre, and the
number of shells and holes in **each** mask's traced geometry and
projected GeoJSON. The test projection is fixed, so this check is
independent of city and street alignment.

## Evaluation

Each row uses three styles, single, same colour and different colours,
split across both light and dark maps, with and without exclusions.
The originals have variable street width, parcel spacing, orientation,
missing lots and text. Thumbnail heights are 160, 192, 240, 288 and
320 pixels. JPEG quality zero means the final encoding is skipped.
Some originals have already undergone JPEG compression.

| Seed | Rounds | JPEG quality | Passed / maps |
| ---: | ---: | ---: | ---: |
| 1428934 | 60 | 0 | 180 / 180 |
| 23537166 | 100 | 0 | 300 / 300 |
| 448872229 | 30 | 62 | 90 / 90 |
| 3079945236 | 222 | 48 | 666 / 666 |
| 3456484714 | 134 | 75 | 402 / 402 |
| 447235851 | 124 | 0 | 372 / 372 |
| 4175449694 | 273 | 40 | 819 / 819 |
| 2546272768 | 250 | 90 | 750 / 750 |
| 1437204626 | 250 | 0 | 750 / 750 |

These are development results. Failures informed the connectivity
rule, fallback checks and the second-scale check. No screenshot, place
data, test generator, or saved evaluation samples enter training.

```sh
python -m tools.evaluate_thumbnails --groups blocks --seed 4175449694 \
  --rounds 273 --quality 40 --out out/parcels.jsonl
```

## Training and export

The training generator varies the tint, unmarked material, layout,
occlusion, resolution and JPEG artefacts. The second stage adds finer
streets, small exclusions, irregularly placed openings and harder
negative maps. Training time depends on the accelerator. The artifact
manifest records package versions and the hash of the exported graph.

```sh
python -m tools.train_parcels --device mps --workers 3 --seed 241936185 \
  --output out/parcels/base
python -m tools.train_parcels --device mps --workers 3 --seed 2097674136 \
  --steps 10000 --rate .0016 --tune out/parcels/base/018000.pt \
  --output out/parcels/tuned
python -m tools.export_refiner parcels out/parcels/tuned/010000.pt \
  out/parcels/parcels_v1.onnx
```
