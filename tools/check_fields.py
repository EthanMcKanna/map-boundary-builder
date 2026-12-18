"""Check native field execution against packaged weights and replay hard OCR inputs."""

from __future__ import annotations

import argparse
import resource
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from map_boundary_builder import model_extract, pipeline

MODELS = Path(model_extract.__file__).parent / "models"


def compare():
    """Run identical inputs through both backends on this machine."""
    rng = np.random.default_rng(77312489)
    for path in sorted(MODELS.glob("*_v1.onnx")):
        if path.stem == "boundary_v1":
            continue
        current = model_extract.load_onnx_session(path)
        use_native = isinstance(current, model_extract._FieldSession)
        assert use_native == model_extract._prefer_fields(path), path
        native = current if use_native else model_extract._FieldSession(path)
        reference = model_extract._ort_session(path)
        spec = reference.get_inputs()[0]
        if spec.name == "text":
            n, h, w = 11, 32, 216
        elif isinstance(spec.shape[2], int):
            n, h, w = 1, *spec.shape[2:]
        elif path.stem == "lettering_v1":
            n, h, w = 1, 504, 672
        elif path.stem in ("linework_v1", "rings_v1"):
            n, h, w = 1, 192, 288
        else:
            n, h, w = 1, 176, 224
        x = rng.normal(size=(n, spec.shape[1], h, w)).astype(np.float32)
        if spec.name == "text" or path.stem in ("districts_v1", "lettering_v1"):
            x = np.clip(128 + 60 * x, 0, 255)
        observations = []
        times = []
        for session in (native, reference):
            args = {spec.name: x}
            observations.append(session.run(None, args)[0])
            elapsed = []
            for _ in range(5):
                start = perf_counter()
                session.run(None, args)
                elapsed.append(1000 * (perf_counter() - start))
            times.append(round(float(np.median(elapsed)), 2))
        np.testing.assert_allclose(*observations, atol=3e-4, rtol=1e-4)
        print(
            path.stem,
            "native and portable median ms",
            *times,
            "selected",
            "native" if use_native else "portable",
        )


def _peak_mib():
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 1)


def replay(rounds):
    """Pass changing inputs with contradictory locations through the real pipeline."""
    rng = np.random.default_rng(20483249)
    opts = pipeline.PipelineOptions(ocr_cache=False, allow_tesseract_fallback=False)
    times, fallback = [], 0
    for i in range(rounds):
        h, w = (720, 960) if i % 2 else (624, 824)
        image = np.full((h, w, 3), 239, np.uint8)
        cv2.fillPoly(
            image,
            [np.int32([(70, 260), (370, 135), (759, 211), (631, 481), (167, 515)])],
            (137, 194, 243),
        )
        for a, b, c, d in rng.integers((0, 0, 0, 0), (w, h, w, h), size=(70, 4)):
            cv2.line(image, (a, b), (c, d), (204, 213, 215), 1, cv2.LINE_AA)
        for j, name in enumerate(("Antibes", "Dublin", "Toulouse", "Kobe", "Denver", "Manila")):
            at = (int(75 + j % 3 * 257 + rng.integers(0, 35)), 173 + j // 3 * 230)
            cv2.putText(image, name, at, 0, rng.uniform(0.48, 0.68), (69, 76, 83), 1, cv2.LINE_AA)
        start = perf_counter()
        result = pipeline.run_pipeline(Path("generated.png"), options=opts, prepared_rgb=image)
        times.append(1000 * (perf_counter() - start))
        assert result.geojson is None and result.extraction is not None
        fallback += any("caption" in name for name in result.summary["timings"])
        if i + 1 in (4, rounds) or (i + 1) % 50 == 0:
            print("Repeated OCR", i + 1, "peak MiB", _peak_mib(), "fallbacks", fallback, flush=True)
    assert fallback
    print("Mixed OCR median ms", round(float(np.median(times)), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    if not args.replay_only:
        compare()
    if args.rounds:
        replay(args.rounds)
