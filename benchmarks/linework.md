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
