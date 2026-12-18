# Recovering a corner behind a map label

A line extrapolation can recover a pointed corner and invent a large
triangle on a map whose corner was actually clipped. The paired test in
[tools/evaluate_corners.py](../tools/evaluate_corners.py) draws both shapes
on the same base map. The caption follows the corner. The tilted cases also
vary the position of the caption and the angle of the short side.

Each case has two checks. The first requires a single automatic choice,
a single polygon without holes, and correct topology after projection
and GeoJSON serialization. The second also requires intersection over
union of at least 0.98 and a maximum boundary displacement no greater
than the larger of three pixels and 0.6% of the shorter image dimension.
Distances include points along edges at most two pixels apart.

## Measurements

These are development cases. We used failing examples to improve the
tracer and choose a checkpoint. The paired cases share backgrounds and
should not be counted as independent estimates of production accuracy.

| Seed | Rounds | Tilted | Automatic and intact | Within tolerance |
| --- | ---: | --- | ---: | ---: |
| 355721 | 64 | No | 640/640 | 586/640 |
| 4196162798 | 112 | No | 1120/1120 | 1000/1120 |
| 859482186 | 96 | No | 960/960 | 856/960 |
| 246538279 | 96 | Yes | 960/960 | 860/960 |
| 1176283109 | 128 | Yes | 1280/1280 | 1165/1280 |
| 2213378401 | 104 | Yes | 1040/1040 | 924/1040 |

In the 6,000 images above the median maximum displacement was 0.47 px.
At the 95th percentile it was 5.31 px. The largest miss, 56.44 px, was
a blue overlay interrupted by a label at a clipped corner. A complete
export can still require local correction. When comparing checkpoints,
check individual regressions and inspect the worst errors as well as
counting passes.

Use the corresponding row's seed and round count, adding `--tilted`
for the last three rows. A run exits with status 1 if any case fails
either check. The JSON Lines file includes all results.

```sh
python -m tools.evaluate_corners --seed 2213378401 --rounds 104 --tilted \
  --out out/corners.jsonl
```

## Reconstruction and model

The tracer estimates a cross section of the border from samples all
around the polygon. It compares paths between visible segments along
the interrupted section. Long sides also give two rays and a bisector.
A caption with reliable bounds and visible stroke ends can distinguish a
point from a short edge. For unresolved turns, the corner reader estimates
the two endpoints in the coordinate system of the rays. It can reject
the fit. Winding, intersection and support checks constrain changes.

The 25,166-parameter reader trained on 640,000 generated patches with
random angles, washes, streets, parks, text and compression. The training
script does not read screenshots or the paired evaluation images. Run
these commands on a Mac with PyTorch and MPS to repeat the recipe.
Device, fonts and library versions can affect the weights.

```sh
python -m tools.train_corners --device mps --workers 2 --steps 16000 \
  --batch 40 --seed 308526701 --output out/corners
python -m tools.export_refiner corners out/corners/016000.pt \
  out/corners/corners_v1.onnx
```

When replacing the model, copy it and its generated metadata into
`map_boundary_builder/models`. Run `python -m tools.index_fields`,
rebuild the native extensions and run `python -m tools.check_fields`
to compare the native output with ONNX Runtime.
