# Reading an unfilled outline

A line on a street map can be weaker than the street grid. One
segmentation pass estimates which pixels belong to the region. A
separate reader predicts the narrow ink along the line, the surface and
whether it sees an object at all. It sees luminance, colour differences
and local contrast at multiple scales.

An automatic result is eligible for revision only when the first mask is
uncertain, contains one polygon and offers no other choices. The candidate
must overlap that mask. The mean probability of seeing ink on the proposed
edge must exceed 0.78 and improve on the original edge by at least 0.17.
The reader declines a revision if it loses a ring through downsampling,
finds independent evidence for an existing exclusion, or sees a new
opening with a confident interior. It measures each opening separately.
A large area of missing tint under a caption could otherwise overwhelm a
smaller opening somewhere else.

## Training

The first stage draws irregular polygons, dashed paths, roads and
lettering. The second and third use a separate set of generated street
backgrounds, with the final stage concentrating on faint lines and
compression. None of the stages reads screenshots. To repeat the run
on Apple Silicon with PyTorch and MPS, build the native extensions first.

```sh
python -m tools.train_linework --stage art --device mps --output out/linework/art
python -m tools.train_linework --stage streets --device mps --steps 16000 \
  --batch 8 --workers 3 --rate .00125 --seed 9965431 \
  --tune out/linework/art/026000.pt --output out/linework/streets
python -m tools.train_linework --stage faint --device mps --steps 20000 \
  --batch 8 --workers 2 --rate .00094 --seed 152174404 \
  --tune out/linework/streets/016000.pt --output out/linework/faint
python -m tools.export_refiner linework out/linework/faint/008000.pt \
  out/linework/linework_v1.onnx
```

The 8,000-step checkpoint performed better on the development cases than
the end of the schedule. Library and hardware versions can affect the
weights. Copy the exported model and its JSON metadata into
`map_boundary_builder/models`, run `python -m tools.index_fields`, rebuild
the extensions and use `python -m tools.check_fields` to check agreement
with the portable graph.

## Distinguishing a printed word from an unfilled loop

On an outline map, paint inside a genuine cutout can be identical to
paint outside it. A second reader estimates three fields for the outer
face, exclusions and embedded islands. It checks for peaks across the
edge in the original ink direction. A change in brightness on just one
side of the path is insufficient. When a label interrupts an inner
stroke, a second observation on a rotated grid can supply evidence for
the missing part. An island must fit inside a verified opening.

[The cutout test](../tools/evaluate_cutouts.py) renders five versions of
the same background and lettering. The versions have zero, one or two
openings and zero, one or two islands. Each test checks the one-shot
decision, validity of the projected GeoJSON, counts of components and
rings, and intersection over union. The minimum overlaps are 95% for the
whole mask, 66% for **each** opening and 50% for **each** island.

| Seed | Rounds | Original size | Resized | Short side in pixels |
| --- | ---: | ---: | ---: | ---: |
| 13820429 | 20 | 300 / 300 | 286 / 300 | 238 |
| 1754685404 | 76 | 1,067 / 1,140 | 987 / 1,140 | 192 |
| 345607742 | 35 | 478 / 525 | 476 / 525 | 288 |

On these development sets the earlier line reader alone passed 1,290
of 3,930 cases. The combined readers passed 3,594. Of the 1,572 cases
with an embedded island, 1,394 passed. Every previously passing case
still passed. These are repeated renderings used for development.
Tiny loops partly obscured by type and broken strokes that look like
two separate objects remain difficult.

To repeat the evaluation, use the same seed and rounds for both sizes.
The command exits with a nonzero status if any case misses a threshold.

```sh
python -m tools.evaluate_cutouts --outline --seed 13820429 --rounds 20 --out out/loops-full.jsonl
python -m tools.evaluate_cutouts --outline --seed 13820429 --rounds 20 --short 238 --out out/loops-small.jsonl
```

The training generator draws its own outlines and letters. It uses the
faint line checkpoint above to initialize the network. We trained for
18,000 updates and selected the 14,000-step checkpoint. Export and index
the resulting model in the same way as the line reader.

```sh
python -m tools.train_rings --device mps --workers 3 --linework out/linework/faint/008000.pt --output out/linework/rings
python -m tools.export_refiner rings out/linework/rings/014000.pt out/linework/rings_v1.onnx
```
