"""Conditional mask-model inference for ambiguous or low-contrast images."""

from __future__ import annotations

import hashlib
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Protocol

import cv2
import numpy as np

from .extract import (
    DEFAULT_SIMPLIFY_PX,
    ExtractionResult,
    extraction_confidence,
    load_rgb,
    mask_to_geometry,
)
from .resources import cached_resource
from .runtime_config import (
    MASK_THREADS,
    MODEL_THREADS,
    ONNXRUNTIME_ENABLE_CPU_MEM_ARENA,
    env_choice,
)

_BACKEND = env_choice(
    "MAP_BOUNDARY_MODEL_BACKEND", "auto", {"auto", "native", "opencv", "ort", "coreml"}
)
_APPLE_ARM64 = platform.system() == "Darwin" and platform.machine() == "arm64"
try:
    import _boundary_mask
except ImportError:
    _boundary_mask = None

try:
    import _boundary_fields
except ImportError:
    _boundary_fields = None


# On one x86 core the portable runtime is faster on short text strips.
# On Apple Silicon the native reader's larger matrix batches win. Both
# targets benefit from bounded activation storage for the line detector.
_X86 = platform.machine().lower() in ("amd64", "x86_64")


def _prefer_fields(path: Path) -> bool:
    if _BACKEND != "auto":
        return _BACKEND == "native"
    return not _X86 or path.stem in ("lettering_v1", "detail_v1")


def mask_backend_signature() -> str:
    signature = f"{_BACKEND}:{MODEL_THREADS}"
    if _BACKEND in {"auto", "native"}:
        if _boundary_mask is not None:
            signature += f":native-{_boundary_mask.MODEL_SHA}:{MASK_THREADS}"
        if _boundary_fields is not None:
            signature += ":fields-x86" if _X86 else ":fields"
    return signature


# OpenCV has one process-wide thread pool, shared by registration and
# inference. Bound it before workers start, also for an ORT mask model.
cv2.setNumThreads(min(MODEL_THREADS, cv2.getNumThreads()))


class InferenceSessionLike(Protocol):
    def get_inputs(self) -> list[Any]: ...

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]: ...


@dataclass(frozen=True)
class ModelExtractionConfig:
    input_width: int = 512
    input_height: int = 512
    threshold: float = 0.5
    simplify_px: float = DEFAULT_SIMPLIFY_PX
    style: str = "model-mask"
    output_activation: Literal["probability", "logits"] = "probability"
    input_channels: int = 3

    def __post_init__(self) -> None:
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError("model input dimensions must be positive")
        if not 0.0 < float(self.threshold) < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.output_activation not in {"probability", "logits"}:
            raise ValueError("output_activation must be 'probability' or 'logits'")
        if self.input_channels != 3:
            raise ValueError("input_channels must be 3")


def extract_service_area_with_model(
    image_path: str | Path,
    model_path: str | Path,
    *,
    config: ModelExtractionConfig | None = None,
) -> ExtractionResult:
    session = load_onnx_session(model_path)
    rgb = load_rgb(image_path)
    return extract_service_area_from_rgb_with_session(rgb, session, config=config)


class _NativeSession:
    """Only the exact 416px residual U-Net is compiled into this runner."""

    name = "image"

    def __init__(self, path: Path):
        self.net = _boundary_mask.Net(path.read_bytes(), MASK_THREADS)

    def get_inputs(self):
        return [self]

    def run(self, output_names, input_feed):
        return [self.net.run(input_feed[self.name], MASK_THREADS)]


class _FieldSession:
    """Bound scratch space during repeated detection and recognition."""

    def __init__(self, path: Path):
        self.net = _boundary_fields.Net(path.read_bytes())
        self.name = self.net.name

    def get_inputs(self):
        return [self]

    def run(self, output_names, input_feed):
        value = input_feed[self.name]
        # Tiny text lines spend longer dispatching parallel jobs than
        # computing them. Reserve strip workers for full images.
        threads = min(8, MODEL_THREADS) if value.size >= 256 * 256 else 1
        return [self.net.run(value, threads)]


class _OpenCVSession:
    """The packaged graph has one input. OpenCV mutates its net on each run."""

    name = "image"

    def __init__(self, path: Path):
        self.path = path
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.lock = Lock()

    def get_inputs(self):
        return [self]

    def run(self, output_names, input_feed):
        with self.lock:
            if self.net is not None:
                try:
                    self.net.setInput(input_feed[self.name])
                    return [self.net.forward()]
                except cv2.error:
                    # Some builds import the graph but lack a required kernel.
                    self.net = None
        return _ort_session(self.path).run(output_names, input_feed)


_mask_lock = Lock()


def load_onnx_session(model_path: str | Path) -> InferenceSessionLike:
    return _load_session(Path(model_path).resolve())


@cached_resource(maxsize=12)
def _load_session(path: Path) -> InferenceSessionLike:
    models = Path(__file__).resolve().with_name("models").resolve()
    packaged = path == models / "boundary_v1.onnx"
    if packaged and _BACKEND in {"auto", "native"} and _boundary_mask is not None:
        try:
            return _NativeSession(path)
        except ValueError:
            # A replaced ONNX file must run through a general graph engine.
            pass
    if (
        not packaged
        and _prefer_fields(path)
        and _boundary_fields is not None
        and path.parent == models
    ):
        try:
            return _FieldSession(path)
        except ValueError:
            # A new graph with the same filename uses the portable runtime.
            pass
    if packaged and _BACKEND == "coreml" and platform.system() == "Darwin":
        # The compiler keys models by path by default. A new version of
        # the weights at the same path must never reuse an old program.
        import onnxruntime as ort

        if "CoreMLExecutionProvider" in ort.get_available_providers():
            try:
                root = Path(os.environ.get("MAP_BOUNDARY_CACHE_DIR", ".cache/map-boundary-builder"))
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                cache = root.resolve() / "coreml" / ort.__version__ / digest
                cache.mkdir(mode=0o700, parents=True, exist_ok=True)
                return _ort_session(path, cache)
            except Exception:  # noqa: BLE001 - vendor EPs raise several session-specific errors
                # Core ML can fail to compile on a read-only worker.
                return _cpu_session(path, packaged)
    return _cpu_session(path, packaged)


def _cpu_session(path: Path, packaged: bool) -> InferenceSessionLike:
    if packaged and (
        _BACKEND in {"opencv", "coreml"} or (_BACKEND in {"auto", "native"} and _APPLE_ARM64)
    ):
        try:
            return _OpenCVSession(path)
        except cv2.error:
            pass
    return _ort_session(path)


@cached_resource(maxsize=6)
def _ort_session(model_path: Path, coreml_cache: Path | None = None) -> InferenceSessionLike:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime is required for model-backed extraction") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = MODEL_THREADS
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = ONNXRUNTIME_ENABLE_CPU_MEM_ARENA
    options.enable_mem_pattern = ONNXRUNTIME_ENABLE_CPU_MEM_ARENA
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if coreml_cache:
        providers.insert(
            0,
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "NeuralNetwork",
                    "MLComputeUnits": "CPUAndNeuralEngine",
                    "ModelCacheDirectory": str(coreml_cache),
                },
            ),
        )
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers,
    )


def rgb_fields(image: np.ndarray, session: InferenceSessionLike, side: int) -> np.ndarray:
    """Run a fully convolutional field model without distorting the map aspect ratio."""
    h, w = image.shape[:2]
    scale = side / min(w, h)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    view = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interpolation)
    a, b = view.shape[:2]
    patch = cv2.copyMakeBorder(view, 0, -a % 16, 0, -b % 16, cv2.BORDER_REPLICATE)
    tensor = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor -= 128
    tensor *= 0.01
    return session.run(None, {"rgb": tensor})[0][0, :, :a, :b]


def extract_service_area_from_rgb_with_session(
    rgb: np.ndarray,
    session: InferenceSessionLike,
    *,
    config: ModelExtractionConfig | None = None,
) -> ExtractionResult:
    cfg = config or ModelExtractionConfig()
    probabilities = predict_mask_probabilities(rgb, session, config=cfg)
    mask = probabilities >= cfg.threshold
    pixel_geometry, contour_count = mask_to_geometry(mask, cfg.simplify_px)
    uncertainty_fraction = float(((probabilities >= 0.40) & (probabilities <= 0.60)).mean())
    confidence = min(
        extraction_confidence(mask, cfg.style, contour_count),
        max(0.0, 1.0 - uncertainty_fraction),
    )
    return ExtractionResult(
        mask=mask,
        style=cfg.style,
        pixel_geometry=pixel_geometry,
        coverage_ratio=float(mask.mean()),
        contour_count=contour_count,
        confidence=confidence,
        diagnostics={
            "model_input_shape": [cfg.input_height, cfg.input_width],
            "model_threshold": cfg.threshold,
            "model_input_channels": cfg.input_channels,
            "probability_min": float(probabilities.min()),
            "probability_max": float(probabilities.max()),
            "probability_mean": float(probabilities.mean()),
            "uncertainty_fraction": uncertainty_fraction,
        },
    )


def predict_mask_probabilities(
    rgb: np.ndarray,
    session: InferenceSessionLike,
    *,
    config: ModelExtractionConfig | None = None,
    output_size: tuple[int, int] | None = None,
) -> np.ndarray:
    cfg = config or ModelExtractionConfig()
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must have shape (height, width, 3), got {rgb.shape}")
    source_height, source_width = rgb.shape[:2]
    input_tensor = preprocess_rgb_for_model(rgb, config=cfg)
    input_name = session.get_inputs()[0].name
    # Limit the peak working set of simultaneous model fallbacks. No lock
    # is required for the ordinary color and outline proposal paths.
    with _mask_lock:
        outputs = session.run(None, {input_name: input_tensor})
    if not outputs:
        raise ValueError("model did not return any outputs")
    probability = normalize_model_output(outputs[0], output_activation=cfg.output_activation)
    resized = cv2.resize(
        probability.astype(np.float32),
        output_size or (source_width, source_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(resized, 0.0, 1.0)


def preprocess_rgb_for_model(
    rgb: np.ndarray,
    *,
    config: ModelExtractionConfig | None = None,
) -> np.ndarray:
    cfg = config or ModelExtractionConfig()
    resized = cv2.resize(rgb, (cfg.input_width, cfg.input_height), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    channels = np.transpose(normalized, (2, 0, 1))
    return channels[np.newaxis, :, :, :]


def normalize_model_output(
    output: np.ndarray,
    *,
    output_activation: Literal["probability", "logits"] = "probability",
) -> np.ndarray:
    arr = np.asarray(output)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got output shape {arr.shape}")
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[:, :, 0]
        else:
            raise ValueError(f"expected single-channel model output, got shape {output.shape}")
    if arr.ndim != 2:
        raise ValueError(f"expected 2D mask probabilities, got shape {output.shape}")
    arr = arr.astype(np.float32, copy=False)
    if output_activation == "logits":
        arr = np.clip(arr, -60.0, 60.0)
        arr = 1.0 / (1.0 + np.exp(-arr))
    elif output_activation == "probability":
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError("probability model output must be between 0 and 1")
    else:
        raise ValueError("output_activation must be 'probability' or 'logits'")
    return arr
