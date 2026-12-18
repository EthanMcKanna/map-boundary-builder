from __future__ import annotations

import hashlib
import os
import platform
import sys
from importlib import resources
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__

PIPELINE_VERSION_ENV = "MAP_BOUNDARY_PIPELINE_VERSION"
PIPELINE_VERSION_PACKAGES = (
    "cairosvg",
    "numpy",
    "onnxruntime",
    "opencv-python",
    "opencv-python-headless",
    "pillow",
    "rapidocr-onnxruntime",
    "resvg-py",
    "shapely",
)
PIPELINE_VERSION_FILES = (
    "records.py",
    "resources.py",
    "label_store.py",
    "alignment.py",
    "atlas.py",
    "decode.py",
    "vector_text.py",
    "diagrams.py",
    "named_roads.npz",
    "native/diagram.cpp",
    "evidence.py",
    "proposals.py",
    "neighbors.py",
    "parcels.py",
    "coating.py",
    "detail.py",
    "linework.py",
    "rings.py",
    "tonal.py",
    "inclusions.py",
    "reader.py",
    "lettering.py",
    "sites.py",
    "public_sites.tsv.gz",
    "omissions.tsv.gz",
    "place_index.py",
    "request_options.py",
    "places.tsv.gz",
    "aliases.tsv.gz",
    "neighborhoods.tsv.gz",
    "villages.tsv.gz",
    "locations.py",
    "qualifiers.tsv.gz",
    "local.tsv.gz",
    "native/bindings.cpp",
    "native/blocks.cpp",
    "native/centerlines.cpp",
    "native/captions.cpp",
    "native/coating.cpp",
    "native/districts.cpp",
    "native/fit.cpp",
    "native/fit.hpp",
    "native/occlusion.cpp",
    "native/ownership.cpp",
    "native/neighbors.cpp",
    "native/charts.cpp",
    "native/paint.cpp",
    "native/palette.cpp",
    "native/paper.cpp",
    "codecs/png.cpp",
    "codecs/blas.hpp",
    "codecs/simd.hpp",
    "codecs/mask.cpp",
    "codecs/mask_weights.hpp",
    "codecs/fields.cpp",
    "codecs/field_weights.hpp",
    "codecs/detector.cpp",
    "codecs/detector_weights.hpp",
    "codecs/recognize.cpp",
    "codecs/tiny_weights.hpp",
    "codecs/svg.cpp",
    "codecs/style.hpp",
    "codecs/path.hpp",
    "codecs/lines.hpp",
    "native/paint.hpp",
    "native/parallel.hpp",
    "native/pixels.hpp",
    "native/places.cpp",
    "native/places.hpp",
    "native/raster.cpp",
    "native/regions.cpp",
    "native/regions.hpp",
    "native/registration.cpp",
    "native/resample.cpp",
    "resample.py",
    "native/restore.cpp",
    "native/rims.cpp",
    "native/rings.hpp",
    "native/streets.cpp",
    "native/strokes.cpp",
    "native/text.cpp",
    "native/vectorize.cpp",
    "native/wire.cpp",
    "native/wire.hpp",
    "landmarks.py",
    "landmarks.npz",
    "streets.npz",
    "civic.py",
    "civic.tsv.gz",
    "extract.py",
    "geocoder.py",
    "geocoder_seed.json",
    "georeference.py",
    "georef_transform.py",
    "geojson.py",
    "image_io.py",
    "model_extract.py",
    "network_policy.py",
    "ocr.py",
    "osm_places.py",
    "osm_places_seed.json.gz",
    "osm_road_points_seed.npz",
    "osm_roads.py",
    "overlay.py",
    "pipeline.py",
    "place_match.py",
    "road_match.py",
    "street_consensus.py",
    "road_atlas.npz",
    "pipeline_version.py",
    "runtime_config.py",
    "runtime_warmup.py",
    "segment.py",
    "upload_payload.py",
    "zone_fill.py",
)
# Model artifacts are hashed when present so a retrained boundary model
# invalidates caches, but a source checkout without the trained model still
# resolves a pipeline version.
PIPELINE_VERSION_OPTIONAL_FILES = (
    "models/boundary_v1.onnx",
    "models/boundary_v1.onnx.json",
    "models/lettering_v1.onnx",
    "models/lettering_v1.onnx.json",
    "models/caption_v1.onnx",
    "models/caption_v1.onnx.json",
    "models/overprint_v1.onnx",
    "models/overprint_v1.onnx.json",
    "models/detail_v1.onnx",
    "models/detail_v1.onnx.json",
    "models/tonal_v1.onnx",
    "models/tonal_v1.onnx.json",
    "models/inclusions_v1.onnx",
    "models/inclusions_v1.onnx.json",
    "models/districts_v1.onnx",
    "models/districts_v1.onnx.json",
    "models/neighbors_v1.onnx",
    "models/neighbors_v1.onnx.json",
    "models/corners_v1.onnx",
    "models/corners_v1.onnx.json",
    "models/linework_v1.onnx",
    "models/linework_v1.onnx.json",
    "models/rings_v1.onnx",
    "models/rings_v1.onnx.json",
    "models/parcels_v1.onnx",
    "models/parcels_v1.onnx.json",
    "ocr_models/ch_PP-OCRv4_det_infer.onnx",
    "ocr_models/PP-OCRv6_rec_tiny.onnx",
    "ocr_models/en_PP-OCRv5_rec_mobile.onnx",
)
PIPELINE_VERSION_REPO_FILES = ("api/index.py",)

_PIPELINE_VERSION: str | None = None


def get_pipeline_version() -> str:
    configured = os.environ.get(PIPELINE_VERSION_ENV)
    if configured:
        return configured

    global _PIPELINE_VERSION
    if _PIPELINE_VERSION is not None:
        return _PIPELINE_VERSION

    digest = hashlib.sha256()
    digest.update(__version__.encode("utf-8"))
    for filename, source in pipeline_version_sources():
        digest.update(filename.encode("utf-8"))
        digest.update(source.read_bytes())
    for package, package_version in pipeline_version_hash_dependency_versions():
        digest.update(package.encode("utf-8"))
        digest.update(package_version.encode("utf-8"))
    _PIPELINE_VERSION = f"pipeline-{digest.hexdigest()[:16]}"
    return _PIPELINE_VERSION


def pipeline_version_sources():
    package_root = resources.files("map_boundary_builder")
    for filename in PIPELINE_VERSION_FILES:
        yield filename, package_root.joinpath(filename)
    for filename in PIPELINE_VERSION_OPTIONAL_FILES:
        source = package_root.joinpath(filename)
        if source.is_file():
            yield filename, source
    repo_root = Path(__file__).resolve().parents[1]
    for filename in PIPELINE_VERSION_REPO_FILES:
        source = repo_root / filename
        # A serverless handler can load the installed wheel instead of a
        # neighbouring source tree. Track the actual handler in that case.
        if filename == "api/index.py":
            handler_path = getattr(sys.modules.get("api.index"), "__file__", None)
            if handler_path:
                source = Path(handler_path)
        if source.is_file():
            yield filename, source


def pipeline_version_dependency_versions():
    yield from pipeline_version_hash_dependency_versions()
    yield "cv2", cv2_runtime_version()


def pipeline_version_hash_dependency_versions():
    from .model_extract import mask_backend_signature
    from .reader import inference_backends

    yield from runtime_dependency_versions(PIPELINE_VERSION_PACKAGES)
    # The default model runner depends on the platform. Quantization
    # and kernel rounding can move pixels near the selection threshold.
    yield "platform", f"{platform.system()}-{platform.machine()}"
    yield "model-backend", mask_backend_signature()
    yield "ocr-backends", inference_backends()
    # Direct vector rendering is optional. Cache entries from fallback
    # rendering must not survive a switch between rasterizers.
    try:
        import _boundary_svg
    except ImportError:
        yield "native-svg-cairo", "missing"
    else:
        yield "native-svg-cairo", str(_boundary_svg.cairo_version)


def runtime_dependency_versions(packages: tuple[str, ...]):
    for package in packages:
        try:
            package_version = version(package)
        except PackageNotFoundError:
            package_version = "missing"
        yield package, package_version


def runtime_dependency_signature(packages: tuple[str, ...]) -> str:
    versions = [
        f"{package}={package_version}"
        for package, package_version in runtime_dependency_versions(packages)
    ]
    versions.append(f"cv2={cv2_runtime_version()}")
    return ",".join(versions)


def cv2_runtime_version() -> str:
    try:
        import cv2
    except (ImportError, OSError):
        return "missing"
    return str(getattr(cv2, "__version__", "unknown"))
