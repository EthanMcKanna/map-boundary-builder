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


class CornerReader(torch.nn.Module):
    """Read along the bisector, keeping the entire short axis in each feature."""

    def __init__(self, trained):
        super().__init__()
        # Inference samples the two sides along rows of the image buffer.
        for layer in trained:
            if isinstance(layer, torch.nn.Conv2d):
                layer.kernel_size = layer.kernel_size[::-1]
                layer.stride = layer.stride[::-1]
                layer.padding = layer.padding[::-1]
                layer.weight.data = layer.weight.data.transpose(2, 3).contiguous()
        # A 4x5 kernel spanning exactly four rows can return inconsistent
        # results on a single input in ORT 1.27. Fold height into channels
        # on both sides of the convolution. The coefficient order is unchanged.
        bridge = trained[6]
        bridge.weight.data = bridge.weight.data.reshape(32, 96, 1, 5)
        bridge.in_channels = 96
        bridge.kernel_size = (1, 5)
        self.ops = trained

    def forward(self, x):
        features = self.ops[:6](x).reshape(-1, 96, 1, 40)
        return self.ops[6:](features).reshape(-1, 2, 40).transpose(1, 2)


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
    elif kind in ("linework", "rings"):
        from tools.train_linework import Contour

        model = Contour()
        input_name, output_name = "rgb", "lines"
        inputs, padding = 8, 32
        outputs = (
            ["surface", "stroke", "presence"]
            if kind == "linework"
            else ["exterior", "opening", "island"]
        )
    elif kind == "corners":
        from tools.train_corners import net

        model = net()
        input_name, output_name = "corner", "endpoints"
        inputs, padding = 4, 8
        outputs = ["incoming", "outgoing"]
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
    elif kind == "corners":
        sample = torch.randn(4, inputs, 32, 40)
        axes = {input_name: {0: "n"}, output_name: {0: "n"}}
        expected = model(sample.transpose(2, 3)).squeeze(-1).transpose(1, 2)
        model = CornerReader(model).eval()
        torch.testing.assert_close(model(sample), expected, rtol=1e-4, atol=3e-5)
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
    elif kind == "corners":
        meta["production"].update(height=32, width=40)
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
            "linework",
            "rings",
            "tonal",
            "inclusions",
            "districts",
            "lettering",
            "caption",
            "overprint",
            "parcels",
            "neighbors",
            "corners",
        ),
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.kind, args.checkpoint, args.output)
