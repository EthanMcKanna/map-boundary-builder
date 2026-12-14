from __future__ import annotations

import hashlib
import os
from importlib.metadata import PackageNotFoundError, version
from importlib import resources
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
    "ocr_models/PP-OCRv6_rec_tiny.onnx",
)
PIPELINE_VERSION_REPO_FILES = (
    "api/index.py",
)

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
        if source.exists():
            yield filename, source


def pipeline_version_dependency_versions():
    yield from runtime_dependency_versions(PIPELINE_VERSION_PACKAGES)
    yield "cv2", cv2_runtime_version()


def pipeline_version_hash_dependency_versions():
    yield from runtime_dependency_versions(PIPELINE_VERSION_PACKAGES)


def runtime_dependency_versions(packages: tuple[str, ...]):
    for package in packages:
        try:
            package_version = version(package)
        except PackageNotFoundError:
            package_version = "missing"
        yield package, package_version


def runtime_dependency_signature(packages: tuple[str, ...]) -> str:
    versions = [f"{package}={package_version}" for package, package_version in runtime_dependency_versions(packages)]
    versions.append(f"cv2={cv2_runtime_version()}")
    return ",".join(versions)


def cv2_runtime_version() -> str:
    try:
        import cv2
    except Exception:
        return "missing"
    return str(getattr(cv2, "__version__", "unknown"))
