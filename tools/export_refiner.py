"""Export a trained small map model and its artifact manifest.

Run this from the checkout with the training dependencies installed. The
serving image only needs the exported ONNX graph and the manifest.
"""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch


def export(kind, checkpoint, path):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if kind == "districts":
        from tools.train_districts import Lines

        model = Lines()
        input_name, output_name = "rgb", "seams"
        inputs, padding = 3, 8
        outputs = ["divider"]
    elif kind in ("parcels", "neighbors"):
        from tools.train_detail import Detail

        model = Detail(3)
        input_name, output_name = "rgb", "terrain"
        inputs, padding = 3, 16
        outputs = (
            ["coverage", "plot", "grid"]
            if kind == "parcels"
            else ["coverage", "shared_edge", "multiple"]
        )
    elif kind == "lettering":
        from tools.train_lettering import Text

        model = Text()
        input_name, output_name = "rgb", "words"
        inputs, padding = 3, 8
        outputs = ["line", "ink"]
    elif kind in ("caption", "overprint"):
        from tools.train_caption import CHARS, Read

        model = Read()
        input_name, output_name = "text", "characters"
        inputs, padding = 1, 8
        outputs = ["blank", *CHARS[1:]]
    else:
        from tools.train_detail import Detail

        inputs = 4 if kind == "tonal" else 8
        model = Detail(inputs)
        if kind == "detail":
            weights = weights["weights"]
        input_name, output_name = "pixels", "detail"
        padding = 16
        outputs = ["foreground", "inside_exclusion", "island"]

    model.load_state_dict(weights)
    model.eval()
    torch.set_num_threads(1)
    sample = torch.ones(1, inputs, 160, 160)
    dimensions = {0: "n", 2: "h", 3: "w"}
    axes = {input_name: dimensions, output_name: dimensions}
    if kind in ("caption", "overprint"):
        sample = torch.ones(2, 1, 32, 224)
        axes = {input_name: {0: "n", 3: "width"}, output_name: {0: "n", 1: "length"}}
    elif kind == "inclusions":
        sample = torch.ones(1, inputs, 96, 96)
        axes = None
        outputs = ["aperture", "island", "presence"]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        sample,
        path,
        input_names=[input_name],
        output_names=[output_name],
        opset_version=17,
        dynamic_axes=axes,
        dynamo=False,
    )
    data = path.read_bytes()
    meta = {
        "artifact": {"bytes": len(data), "sha256": sha256(data).hexdigest()},
        "license": "MIT",
        "architecture": f"{kind}-v1",
        "onnx_input_name": input_name,
        "onnx_output_name": output_name,
        "production": {"input_channels": inputs, "spatial_multiple": padding, "logits": outputs},
        "training": {
            "source": "Procedurally generated maps only",
            "script": "tools/train_caption.py" if kind == "overprint" else f"tools/train_{kind}.py",
            "checkpoint": checkpoint.name,
            "versions": {
                key: version(key)
                for key in ("torch", "onnx", "opencv-python-headless", "numpy", "pillow")
            },
        },
    }
    if kind in ("caption", "overprint"):
        meta["production"]["height"] = 32
    elif kind == "inclusions":
        meta["production"].update(height=96, width=96)
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind",
        choices=(
            "detail",
            "tonal",
            "inclusions",
            "districts",
            "lettering",
            "caption",
            "overprint",
            "parcels",
            "neighbors",
        ),
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.kind, args.checkpoint, args.output)
