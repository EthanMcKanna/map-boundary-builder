from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import io
import json
import os
from importlib import resources
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np

from .geocoder import GeocodeResult
from .georef_transform import GeoreferenceTransform, lonlat_to_mercator, mercator_to_lonlat
from .network_policy import lookup_cache, lookup_timeout, network_blocked, record_lookup_failure
from .ocr import OcrLabel

_CACHE_ROOT = Path(os.environ.get("MAP_BOUNDARY_CACHE_DIR", ".cache/map-boundary-builder"))
CACHE_DIR = _CACHE_ROOT / "overpass"
ROAD_REFINE_CACHE_DIR = _CACHE_ROOT / "road-refine"
ROAD_MATCH_MAX_POINTS = max(500, int(os.environ.get("MAP_BOUNDARY_ROAD_MATCH_MAX_POINTS", "4000")))
ROAD_REFINE_COARSE_FEATURE_SCALE = max(1.0, float(os.environ.get("MAP_BOUNDARY_ROAD_REFINE_COARSE_FEATURE_SCALE", "4")))
ROAD_REFINE_FINE_FEATURE_SCALE = max(1.0, float(os.environ.get("MAP_BOUNDARY_ROAD_REFINE_FINE_FEATURE_SCALE", "2")))
ROAD_REFINE_FULL_FALLBACK_MIN_SCORE = max(
    0.0,
    float(os.environ.get("MAP_BOUNDARY_ROAD_REFINE_FULL_FALLBACK_MIN_SCORE", "0.60")),
)
ROAD_REFINE_CACHE_MAX_PIXELS = max(
    0,
    int(os.environ.get("MAP_BOUNDARY_ROAD_REFINE_CACHE_MAX_PIXELS", "3000000")),
)
ROAD_SCORE_SIGMA_PX = np.float32(6.0)
ROAD_REFINE_CACHE_VERSION = "road-refine-v7"
ROAD_REFINE_MEMORY_CACHE_MAX = 64
OSM_ROAD_POINTS_SEED_FILE = "osm_road_points_seed.npz"
_ROAD_REFINE_MEMORY_CACHE: OrderedDict[str, RoadMatchResult] = OrderedDict()
_ROAD_POINTS_SEED: dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class RoadMatchResult:
    transform: GeoreferenceTransform
    score: float
    sampled_points: int
    anchor_label: OcrLabel | None = None
    base_score: float | None = None
    tie_points: int = 0


def refine_transform_with_osm_roads(
    rgb: np.ndarray,
    city_center: GeocodeResult,
    initial: GeoreferenceTransform,
    *,
    lock_scale: bool = False,
    feature_distance: np.ndarray | Future[np.ndarray] | None = None,
) -> RoadMatchResult | None:
    if city_center.bbox is None:
        return None
    feature_distance = resolved_image_feature_distance(rgb, feature_distance)
    use_cache = should_use_road_refine_cache(feature_distance)
    road_source_digest = road_points_source_digest(city_center.bbox)
    cache_key: str | None = None
    if use_cache:
        cache_key = road_refine_cache_key(
            feature_distance,
            city_center,
            initial,
            lock_scale=lock_scale,
            road_source_digest=road_source_digest,
        )
        cached = read_road_refine_cache(cache_key)
        if cached is not None:
            return cached

    road_points = load_road_points(city_center.bbox, road_source_digest=road_source_digest)
    if road_points.size == 0:
        return None
    loaded_source_digest = road_points_source_digest(city_center.bbox)
    if use_cache and loaded_source_digest != road_source_digest:
        road_source_digest = loaded_source_digest
        cache_key = road_refine_cache_key(
            feature_distance,
            city_center,
            initial,
            lock_scale=lock_scale,
            road_source_digest=road_source_digest,
        )
        cached = read_road_refine_cache(cache_key)
        if cached is not None:
            return cached
    road_points = sample_road_points(road_points, max_points=ROAD_MATCH_MAX_POINTS).astype(np.float32, copy=False)
    feature_scores = feature_score_image(feature_distance)
    base_score, base_count = score_georeference_transform_on_score_image(road_points, feature_scores, initial)
    if base_count < 1000:
        return None

    base_tx, base_ty = lonlat_to_mercator(initial.lon, initial.lat)
    best_score = base_score
    best_count = base_count
    best_transform = initial

    grids = road_refine_search_grids(lock_scale=lock_scale)
    coarse = search_near_transform_at_feature_scale(
        road_points,
        feature_distance,
        initial,
        base_tx,
        base_ty,
        feature_scores=feature_scores,
        feature_scale=ROAD_REFINE_COARSE_FEATURE_SCALE,
        scale_multipliers=grids["coarse_scale_multipliers"],
        rotation_offsets=grids["coarse_rotation_offsets"],
        offset_meters=grids["coarse_offset_meters"],
        min_count=1000,
    )
    if coarse is not None:
        best_score, best_count, best_transform = coarse
        best_tx, best_ty = lonlat_to_mercator(best_transform.lon, best_transform.lat)
        fine = search_near_transform_at_feature_scale(
            road_points,
            feature_distance,
            best_transform,
            best_tx,
            best_ty,
            feature_scores=feature_scores,
            feature_scale=ROAD_REFINE_FINE_FEATURE_SCALE,
            scale_multipliers=grids["fine_scale_multipliers"],
            rotation_offsets=grids["fine_rotation_offsets"],
            offset_meters=grids["fine_offset_meters"],
            min_count=1000,
        )
        if fine is not None and fine[0] > best_score:
            best_score, best_count, best_transform = fine
        polish_tx, polish_ty = lonlat_to_mercator(best_transform.lon, best_transform.lat)
        polish = search_near_transform(
            road_points,
            feature_distance,
            best_transform,
            polish_tx,
            polish_ty,
            feature_scores=feature_scores,
            scale_multipliers=grids["polish_scale_multipliers"],
            rotation_offsets=grids["polish_rotation_offsets"],
            offset_meters=grids["polish_offset_meters"],
            min_count=1000,
        )
        if polish is not None and polish[0] > best_score:
            best_score, best_count, best_transform = polish

    if should_try_full_resolution_road_search(best_score, base_score):
        full_search = full_resolution_road_search(
            road_points,
            feature_distance,
            initial,
            base_tx,
            base_ty,
            feature_scores=feature_scores,
            grids=grids,
        )
        if full_search is not None and full_search[0] > best_score:
            best_score, best_count, best_transform = full_search

    if best_score < road_refine_acceptance_score(base_score):
        return None

    refined = GeoreferenceTransform(
        city=initial.city,
        lon=best_transform.lon,
        lat=best_transform.lat,
        origin_x_ratio=initial.origin_x_ratio,
        origin_y_ratio=initial.origin_y_ratio,
        meters_per_pixel=best_transform.meters_per_pixel,
        rotation_radians=best_transform.rotation_radians,
        confidence=min(0.93, max(initial.confidence, initial.confidence + min(0.08, best_score - base_score))),
        source=f"{initial.source}+osm-road-refine",
    )
    result = RoadMatchResult(
        transform=refined,
        score=round(best_score, 6),
        sampled_points=best_count,
        base_score=round(base_score, 6),
    )
    if cache_key is not None:
        write_road_refine_cache(cache_key, result)
    return result


def road_refine_acceptance_score(base_score: float) -> float:
    return max(float(base_score) + 0.04, 0.32)


def should_try_full_resolution_road_search(best_score: float, base_score: float) -> bool:
    if float(best_score) >= ROAD_REFINE_FULL_FALLBACK_MIN_SCORE:
        return False
    return float(best_score) < road_refine_acceptance_score(base_score)


def resolved_image_feature_distance(
    rgb: np.ndarray,
    feature_distance: np.ndarray | Future[np.ndarray] | None = None,
) -> np.ndarray:
    if isinstance(feature_distance, Future):
        try:
            return feature_distance.result()
        except Exception:
            feature_distance = None
    if feature_distance is None:
        return image_feature_distance(rgb)
    return feature_distance


def should_use_road_refine_cache(feature_distance: np.ndarray) -> bool:
    if ROAD_REFINE_CACHE_MAX_PIXELS <= 0:
        return False
    if int(feature_distance.size) <= ROAD_REFINE_CACHE_MAX_PIXELS:
        return True
    return road_refine_cache_has_entries()


def road_refine_cache_has_entries() -> bool:
    if _ROAD_REFINE_MEMORY_CACHE:
        return True
    try:
        return next(ROAD_REFINE_CACHE_DIR.glob("*.json"), None) is not None
    except OSError:
        return False


def road_refine_cache_key(
    feature_distance: np.ndarray,
    city_center: GeocodeResult,
    initial: GeoreferenceTransform,
    *,
    lock_scale: bool,
    road_source_digest: str,
) -> str:
    feature_digest = hashlib.sha256(np.ascontiguousarray(feature_distance).data).hexdigest()
    bbox = tuple(round(value, 5) for value in (city_center.bbox or ()))
    parts = [
        ROAD_REFINE_CACHE_VERSION,
        feature_digest,
        json.dumps(bbox, separators=(",", ":")),
        f"road-source={road_source_digest}",
        initial.source,
        f"{initial.lon:.8f}",
        f"{initial.lat:.8f}",
        f"{initial.meters_per_pixel:.8f}",
        f"{initial.rotation_radians:.10f}",
        f"{initial.confidence:.6f}",
        f"road-points={ROAD_MATCH_MAX_POINTS}",
        f"coarse-feature-scale={ROAD_REFINE_COARSE_FEATURE_SCALE:.3f}",
        f"fine-feature-scale={ROAD_REFINE_FINE_FEATURE_SCALE:.3f}",
        f"full-fallback-min-score={ROAD_REFINE_FULL_FALLBACK_MIN_SCORE:.3f}",
        "lock" if lock_scale else "free",
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def road_points_source_digest(bbox: tuple[float, float, float, float] | None) -> str:
    if bbox is None:
        return "none"
    key = overpass_cache_file(bbox).stem
    seeded_digest = seeded_road_points_source_digest(key)
    if seeded_digest is not None:
        return seeded_digest

    return overpass_source_digest(bbox)


@lru_cache(maxsize=256)
def seeded_road_points_source_digest(key: str) -> str | None:
    seeded = seed_road_points(key)
    if seeded is None:
        return None
    contiguous = np.ascontiguousarray(seeded)
    digest = hashlib.sha256()
    digest.update(b"seed")
    digest.update(key.encode("ascii"))
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(contiguous.data)
    return digest.hexdigest()


def overpass_source_digest(bbox: tuple[float, float, float, float]) -> str:
    key = overpass_cache_file(bbox).stem
    cache_path = overpass_cache_file(bbox)
    if not cache_path.exists():
        return f"missing:{key}"
    try:
        digest = hashlib.sha256()
        digest.update(b"overpass")
        digest.update(key.encode("ascii"))
        digest.update(cache_path.read_bytes())
        return digest.hexdigest()
    except OSError:
        return f"overpass-unreadable:{key}"


def road_refine_search_grids(*, lock_scale: bool) -> dict[str, np.ndarray]:
    if lock_scale:
        return {
            "coarse_scale_multipliers": np.array([1.0]),
            "coarse_rotation_offsets": np.deg2rad(np.linspace(-1.0, 1.0, 5)),
            "coarse_offset_meters": np.linspace(-2400.0, 2400.0, 13),
            "fine_scale_multipliers": np.array([1.0]),
            "fine_rotation_offsets": np.deg2rad(np.linspace(-0.5, 0.5, 5)),
            "fine_offset_meters": np.linspace(-500.0, 500.0, 5),
            "polish_scale_multipliers": np.array([1.0]),
            "polish_rotation_offsets": np.deg2rad(np.linspace(-0.5, 0.5, 5)),
            "polish_offset_meters": np.linspace(-200.0, 200.0, 5),
        }
    return {
        "coarse_scale_multipliers": np.linspace(0.86, 1.10, 9),
        "coarse_rotation_offsets": np.deg2rad(np.linspace(-3.0, 3.0, 7)),
        "coarse_offset_meters": np.linspace(-1600.0, 1600.0, 9),
        "fine_scale_multipliers": np.linspace(0.97, 1.03, 7),
        "fine_rotation_offsets": np.deg2rad(np.linspace(-1.0, 1.0, 7)),
        "fine_offset_meters": np.linspace(-400.0, 400.0, 5),
        "polish_scale_multipliers": np.linspace(0.98, 1.02, 5),
        "polish_rotation_offsets": np.deg2rad(np.linspace(-0.5, 0.5, 5)),
        "polish_offset_meters": np.linspace(-200.0, 200.0, 5),
    }


def full_resolution_road_search(
    road_points: np.ndarray,
    feature_distance: np.ndarray,
    initial: GeoreferenceTransform,
    base_tx: float,
    base_ty: float,
    *,
    feature_scores: np.ndarray,
    grids: dict[str, np.ndarray],
) -> tuple[float, int, GeoreferenceTransform] | None:
    coarse = search_near_transform(
        road_points,
        feature_distance,
        initial,
        base_tx,
        base_ty,
        feature_scores=feature_scores,
        scale_multipliers=grids["coarse_scale_multipliers"],
        rotation_offsets=grids["coarse_rotation_offsets"],
        offset_meters=grids["coarse_offset_meters"],
        min_count=1000,
    )
    if coarse is None:
        return None
    best_score, best_count, best_transform = coarse
    best_tx, best_ty = lonlat_to_mercator(best_transform.lon, best_transform.lat)
    fine = search_near_transform(
        road_points,
        feature_distance,
        best_transform,
        best_tx,
        best_ty,
        feature_scores=feature_scores,
        scale_multipliers=grids["fine_scale_multipliers"],
        rotation_offsets=grids["fine_rotation_offsets"],
        offset_meters=grids["fine_offset_meters"],
        min_count=1000,
    )
    if fine is not None and fine[0] > best_score:
        return fine
    return best_score, best_count, best_transform


def search_near_transform_at_feature_scale(
    road_points: np.ndarray,
    feature_distance: np.ndarray,
    base_transform: GeoreferenceTransform,
    base_tx: float,
    base_ty: float,
    *,
    feature_scores: np.ndarray | None = None,
    feature_scale: float,
    scale_multipliers: np.ndarray,
    rotation_offsets: np.ndarray,
    offset_meters: np.ndarray,
    min_count: int,
) -> tuple[float, int, GeoreferenceTransform] | None:
    if feature_scale <= 1.0:
        return search_near_transform(
            road_points,
            feature_distance,
            base_transform,
            base_tx,
            base_ty,
            feature_scores=feature_scores,
            scale_multipliers=scale_multipliers,
            rotation_offsets=rotation_offsets,
            offset_meters=offset_meters,
            min_count=min_count,
        )

    scaled_feature_distance = downsample_feature_distance(feature_distance, feature_scale)
    scaled_feature_scores = feature_score_image(scaled_feature_distance)
    scaled_base_transform = scale_transform_for_feature_distance(base_transform, feature_scale)
    result = search_near_transform(
        road_points,
        scaled_feature_distance,
        scaled_base_transform,
        base_tx,
        base_ty,
        feature_scores=scaled_feature_scores,
        scale_multipliers=scale_multipliers,
        rotation_offsets=rotation_offsets,
        offset_meters=offset_meters,
        min_count=min_count,
    )
    if result is None:
        return None
    _, _, scaled_transform = result
    transform = unscale_transform_for_feature_distance(scaled_transform, feature_scale)
    score_image = feature_scores if feature_scores is not None else feature_score_image(feature_distance)
    score, count = score_georeference_transform_on_score_image(road_points, score_image, transform)
    if count < min_count:
        return None
    return score, count, transform


def downsample_feature_distance(feature_distance: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 1.0:
        return feature_distance
    height, width = feature_distance.shape
    size = (
        max(1, int(round(width / factor))),
        max(1, int(round(height / factor))),
    )
    scaled = cv2.resize(feature_distance, size, interpolation=cv2.INTER_AREA)
    return (scaled / float(factor)).astype(np.float32, copy=False)


def scale_transform_for_feature_distance(
    transform: GeoreferenceTransform,
    factor: float,
) -> GeoreferenceTransform:
    return replace(transform, meters_per_pixel=transform.meters_per_pixel * factor)


def unscale_transform_for_feature_distance(
    transform: GeoreferenceTransform,
    factor: float,
) -> GeoreferenceTransform:
    return replace(transform, meters_per_pixel=transform.meters_per_pixel / factor)


def read_road_refine_cache(cache_key: str) -> RoadMatchResult | None:
    if cache_key in _ROAD_REFINE_MEMORY_CACHE:
        _ROAD_REFINE_MEMORY_CACHE.move_to_end(cache_key)
        return _ROAD_REFINE_MEMORY_CACHE[cache_key]
    cache_path = ROAD_REFINE_CACHE_DIR / f"{cache_key}.json"
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text())
        transform = GeoreferenceTransform(**data["transform"])
        result = RoadMatchResult(
            transform=transform,
            score=float(data["score"]),
            sampled_points=int(data["sampled_points"]),
            base_score=float(data["base_score"]) if data.get("base_score") is not None else None,
        )
    except Exception:
        return None
    remember_road_refine_memory_cache(cache_key, result)
    return result


def write_road_refine_cache(cache_key: str, result: RoadMatchResult) -> None:
    remember_road_refine_memory_cache(cache_key, result)
    cache_path = ROAD_REFINE_CACHE_DIR / f"{cache_key}.json"
    payload = {
        "transform": {
            "city": result.transform.city,
            "lon": result.transform.lon,
            "lat": result.transform.lat,
            "origin_x_ratio": result.transform.origin_x_ratio,
            "origin_y_ratio": result.transform.origin_y_ratio,
            "meters_per_pixel": result.transform.meters_per_pixel,
            "rotation_radians": result.transform.rotation_radians,
            "confidence": result.transform.confidence,
            "source": result.transform.source,
        },
        "score": result.score,
        "sampled_points": result.sampled_points,
        "base_score": result.base_score,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, separators=(",", ":")))
        tmp_path.replace(cache_path)
    except OSError:
        return


def remember_road_refine_memory_cache(cache_key: str, result: RoadMatchResult) -> None:
    _ROAD_REFINE_MEMORY_CACHE[cache_key] = result
    _ROAD_REFINE_MEMORY_CACHE.move_to_end(cache_key)
    while len(_ROAD_REFINE_MEMORY_CACHE) > ROAD_REFINE_MEMORY_CACHE_MAX:
        _ROAD_REFINE_MEMORY_CACHE.popitem(last=False)


def search_near_transform(
    road_points: np.ndarray,
    feature_distance: np.ndarray,
    base_transform: GeoreferenceTransform,
    base_tx: float,
    base_ty: float,
    *,
    feature_scores: np.ndarray | None = None,
    scale_multipliers: np.ndarray,
    rotation_offsets: np.ndarray,
    offset_meters: np.ndarray,
    min_count: int,
) -> tuple[float, int, GeoreferenceTransform] | None:
    best: tuple[float, int, float, float, float, float] | None = None
    score_image = feature_scores if feature_scores is not None else feature_score_image(feature_distance)
    h, w = score_image.shape
    road_x = road_points[:, 0].astype(np.float32, copy=False)
    road_y = road_points[:, 1].astype(np.float32, copy=False)
    offsets = np.asarray([(float(x), float(y)) for x in offset_meters for y in offset_meters], dtype=np.float32)

    for scale_multiplier in scale_multipliers:
        scale = float(base_transform.meters_per_pixel * scale_multiplier)
        inv_scale = np.float32(1.0 / scale)
        dx0 = (road_x - np.float32(base_tx)) * inv_scale
        dy0 = (road_y - np.float32(base_ty)) * inv_scale
        for rotation_offset in rotation_offsets:
            rotation = float(base_transform.rotation_radians + rotation_offset)
            cos_r = np.float32(np.cos(rotation))
            sin_r = np.float32(np.sin(rotation))
            base_px = dx0 * cos_r + dy0 * sin_r
            base_py = dx0 * sin_r - dy0 * cos_r
            shift_x = -((offsets[:, 0] * cos_r + offsets[:, 1] * sin_r) * inv_scale)
            shift_y = -((offsets[:, 0] * sin_r - offsets[:, 1] * cos_r) * inv_scale)
            ix = np.rint(base_px[np.newaxis, :] + shift_x[:, np.newaxis]).astype(np.int32)
            iy = np.rint(base_py[np.newaxis, :] + shift_y[:, np.newaxis]).astype(np.int32)
            keep = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            counts = keep.sum(axis=1).astype(np.int32)
            valid = counts >= min_count
            if not np.any(valid):
                continue

            np.clip(ix, 0, max(w - 1, 0), out=ix)
            np.clip(iy, 0, max(h - 1, 0), out=iy)
            scores = score_image[iy, ix]
            scores *= keep
            sums = scores.sum(axis=1)
            means = np.divide(sums, counts, out=np.zeros_like(sums, dtype=float), where=counts > 0)
            valid_scores = np.where(valid, means, -np.inf)
            best_index = int(np.argmax(valid_scores))
            score = float(means[best_index])
            count = int(counts[best_index])
            if best is None or score > best[0]:
                offset_x, offset_y = offsets[best_index]
                best = (
                    score,
                    count,
                    scale,
                    rotation,
                    base_tx + float(offset_x),
                    base_ty + float(offset_y),
                )
    if best is None:
        return None
    score, count, scale, rotation, tx, ty = best
    lon, lat = mercator_to_lonlat(tx, ty)
    candidate = GeoreferenceTransform(
        city=base_transform.city,
        lon=lon,
        lat=lat,
        origin_x_ratio=base_transform.origin_x_ratio,
        origin_y_ratio=base_transform.origin_y_ratio,
        meters_per_pixel=scale,
        rotation_radians=rotation,
        confidence=base_transform.confidence,
        source=base_transform.source,
    )
    return score, count, candidate


def georeference_from_osm_roads(
    rgb: np.ndarray,
    city: str,
    city_center: GeocodeResult,
    anchor_labels: list[OcrLabel],
) -> RoadMatchResult | None:
    if not anchor_labels:
        return None
    if city_center.bbox is None:
        return None
    city_anchors = [label for label in anchor_labels[:8] if city.lower() in label.text.lower()]
    if not city_anchors:
        return None

    h, w = rgb.shape[:2]
    road_points = load_road_points(city_center.bbox)
    if road_points.size == 0:
        return None
    road_points = sample_road_points(road_points, max_points=ROAD_MATCH_MAX_POINTS).astype(np.float32, copy=False)
    feature_distance = image_feature_distance(rgb)

    west, south, east, north = city_center.bbox
    west_m, south_m = lonlat_to_mercator(west, south)
    east_m, north_m = lonlat_to_mercator(east, north)
    base_scale = max(abs(east_m - west_m) / max(w, 1), abs(north_m - south_m) / max(h, 1))
    if base_scale <= 0:
        return None

    best: tuple[float, float, float, float, OcrLabel, int] | None = None
    city_x, city_y = city_center.mercator
    scale_candidates = base_scale * np.geomspace(0.18, 1.25, 44)
    offset_candidates = (-180, -90, 0, 90, 180)

    for anchor in city_anchors:
        anchor_x, anchor_y = city_x, city_y
        for scale in scale_candidates:
            for dx in offset_candidates:
                for dy in offset_candidates:
                    tx = anchor_x - scale * (anchor.x + dx)
                    ty = anchor_y - scale * (-anchor.y + dy)
                    score, count = score_transform(road_points, feature_distance, scale, tx, ty)
                    if count < 1500:
                        continue
                    if best is None or score > best[0]:
                        best = (score, float(scale), float(tx), float(ty), anchor, count)

    if best is None:
        return None
    score, scale, tx, ty, anchor, count = best
    if score < 0.75:
        return None

    lon, lat = mercator_to_lonlat(tx, ty)
    geo_transform = GeoreferenceTransform(
        city=city_center.display_name.split(",")[0],
        lon=lon,
        lat=lat,
        origin_x_ratio=0.0,
        origin_y_ratio=0.0,
        meters_per_pixel=scale,
        rotation_radians=0.0,
        confidence=min(0.82, max(0.56, score + 0.14)),
        source="osm-road-match:nominatim-overpass",
    )
    return RoadMatchResult(transform=geo_transform, score=round(score, 6), sampled_points=count, anchor_label=anchor)


def image_feature_distance(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    bright_linear = (((b > 165) & (g > 150) & (r < 190)) | ((val > 180) & (sat < 80))).astype(np.uint8)
    if bright_linear.mean() < 0.75:
        features = (edges > 0) | (bright_linear > 0)
    else:
        features = edges > 0
    return cv2.distanceTransform((features == 0).astype(np.uint8), cv2.DIST_L2, 5)


def feature_score_image(feature_distance: np.ndarray) -> np.ndarray:
    return np.exp(-np.square(feature_distance / ROAD_SCORE_SIGMA_PX)).astype(np.float32, copy=False)


def score_transform(
    road_points: np.ndarray,
    feature_distance: np.ndarray,
    scale: float,
    tx: float,
    ty: float,
) -> tuple[float, int]:
    h, w = feature_distance.shape
    px = ((road_points[:, 0] - tx) / scale).round().astype(np.int32)
    py = (-(road_points[:, 1] - ty) / scale).round().astype(np.int32)
    keep = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if keep.sum() == 0:
        return 0.0, 0
    distances = feature_distance[py[keep], px[keep]]
    scores = np.exp(-((distances / float(ROAD_SCORE_SIGMA_PX)) ** 2))
    return float(scores.mean()), int(keep.sum())


def score_georeference_transform(
    road_points: np.ndarray,
    feature_distance: np.ndarray,
    geo_transform: GeoreferenceTransform,
) -> tuple[float, int]:
    h, w = feature_distance.shape
    tx, ty = lonlat_to_mercator(geo_transform.lon, geo_transform.lat)
    dx = (road_points[:, 0] - tx) / geo_transform.meters_per_pixel
    dy = (road_points[:, 1] - ty) / geo_transform.meters_per_pixel
    cos_r = np.cos(geo_transform.rotation_radians)
    sin_r = np.sin(geo_transform.rotation_radians)
    px = dx * cos_r + dy * sin_r
    py = -(-dx * sin_r + dy * cos_r)
    ix = np.round(px).astype(np.int32)
    iy = np.round(py).astype(np.int32)
    keep = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    if keep.sum() == 0:
        return 0.0, 0
    distances = feature_distance[iy[keep], ix[keep]]
    scores = np.exp(-((distances / float(ROAD_SCORE_SIGMA_PX)) ** 2))
    return float(scores.mean()), int(keep.sum())


def score_georeference_transform_on_score_image(
    road_points: np.ndarray,
    feature_scores: np.ndarray,
    geo_transform: GeoreferenceTransform,
) -> tuple[float, int]:
    h, w = feature_scores.shape
    tx, ty = lonlat_to_mercator(geo_transform.lon, geo_transform.lat)
    dx = (road_points[:, 0] - tx) / geo_transform.meters_per_pixel
    dy = (road_points[:, 1] - ty) / geo_transform.meters_per_pixel
    cos_r = np.cos(geo_transform.rotation_radians)
    sin_r = np.sin(geo_transform.rotation_radians)
    px = dx * cos_r + dy * sin_r
    py = -(-dx * sin_r + dy * cos_r)
    ix = np.round(px).astype(np.int32)
    iy = np.round(py).astype(np.int32)
    keep = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    if keep.sum() == 0:
        return 0.0, 0
    return float(feature_scores[iy[keep], ix[keep]].mean()), int(keep.sum())


def score_transform_batch(
    road_points: np.ndarray,
    feature_distance: np.ndarray,
    transforms: list[tuple[float, float, float, float]],
) -> list[tuple[float, int]]:
    return score_transform_batch_on_score_image(road_points, feature_score_image(feature_distance), transforms)


def score_transform_batch_on_score_image(
    road_points: np.ndarray,
    feature_scores: np.ndarray,
    transforms: list[tuple[float, float, float, float]],
) -> list[tuple[float, int]]:
    if not transforms:
        return []
    params = np.asarray(transforms, dtype=np.float32)
    scores, counts = score_transform_batch_arrays_on_score_image(road_points, feature_scores, params)
    return [(float(score), int(count)) for score, count in zip(scores, counts)]


def score_transform_batch_arrays_on_score_image(
    road_points: np.ndarray,
    feature_scores: np.ndarray,
    transforms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if transforms.size == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=np.int32)
    h, w = feature_scores.shape
    params = np.asarray(transforms, dtype=np.float32)
    scales = params[:, 0][:, np.newaxis]
    rotations = params[:, 1][:, np.newaxis]
    txs = params[:, 2][:, np.newaxis]
    tys = params[:, 3][:, np.newaxis]
    road_x = road_points[:, 0][np.newaxis, :]
    road_y = road_points[:, 1][np.newaxis, :]

    dx = (road_x - txs) / scales
    dy = (road_y - tys) / scales
    cos_r = np.cos(rotations)
    sin_r = np.sin(rotations)
    px = dx * cos_r + dy * sin_r
    py = -(-dx * sin_r + dy * cos_r)
    ix = np.rint(px).astype(np.int32)
    iy = np.rint(py).astype(np.int32)
    keep = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    counts = keep.sum(axis=1).astype(np.int32)
    if not np.any(counts):
        return np.zeros(len(params), dtype=float), counts

    np.clip(ix, 0, max(w - 1, 0), out=ix)
    np.clip(iy, 0, max(h - 1, 0), out=iy)
    scores = feature_scores[iy, ix]
    scores *= keep
    sums = scores.sum(axis=1)
    means = np.divide(sums, counts, out=np.zeros_like(sums, dtype=float), where=counts > 0)
    return means, counts


def sample_road_points(road_points: np.ndarray, *, max_points: int) -> np.ndarray:
    if len(road_points) <= max_points:
        return road_points
    step = int(np.ceil(len(road_points) / max_points))
    return road_points[::step]


def load_road_points(
    bbox: tuple[float, float, float, float],
    *,
    road_source_digest: str | None = None,
) -> np.ndarray:
    if road_source_digest is None:
        road_source_digest = road_points_source_digest(bbox)
    return _load_road_points_cached(bbox, road_source_digest)


@lookup_cache(maxsize=256)
def _load_road_points_cached(bbox: tuple[float, float, float, float], road_source_digest: str) -> np.ndarray:
    seeded = seed_road_points(overpass_cache_file(bbox).stem)
    if seeded is not None:
        return seeded
    payload = load_overpass_roads(bbox, road_source_digest=road_source_digest)
    points: list[tuple[float, float]] = []
    for element in payload.get("elements", []):
        geometry = element.get("geometry", [])
        projected = [lonlat_to_mercator(point["lon"], point["lat"]) for point in geometry]
        points.extend(sample_line(projected, spacing_m=140.0))
    if not points:
        return np.empty((0, 2), dtype=float)
    arr = np.array(points, dtype=float)
    if len(arr) > 45000:
        step = int(np.ceil(len(arr) / 45000))
        arr = arr[::step]
    return arr


load_road_points.cache_clear = _load_road_points_cached.cache_clear  # type: ignore[attr-defined]
load_road_points.cache_info = _load_road_points_cached.cache_info  # type: ignore[attr-defined]


def seed_road_points(key: str) -> np.ndarray | None:
    seed = load_road_points_seed()
    return seed.get(key)


def has_local_road_points(bbox: tuple[float, float, float, float] | None) -> bool:
    if bbox is None:
        return False
    key = overpass_cache_file(bbox).stem
    return seed_road_points(key) is not None or overpass_cache_file(bbox).exists()


def load_road_points_seed() -> dict[str, np.ndarray]:
    global _ROAD_POINTS_SEED
    if _ROAD_POINTS_SEED is not None:
        return _ROAD_POINTS_SEED
    try:
        seed_file = resources.files("map_boundary_builder").joinpath(OSM_ROAD_POINTS_SEED_FILE)
        with np.load(io.BytesIO(seed_file.read_bytes())) as archive:
            payload = {key: np.asarray(archive[key], dtype=float) for key in archive.files}
    except Exception:
        payload = {}
    _ROAD_POINTS_SEED = payload
    return _ROAD_POINTS_SEED


@lookup_cache(maxsize=256)
def load_road_segments(bbox: tuple[float, float, float, float]) -> np.ndarray:
    payload = load_overpass_roads(bbox)
    segments: list[tuple[float, float, float, float, float]] = []
    for element in payload.get("elements", []):
        geometry = element.get("geometry", [])
        projected = [lonlat_to_mercator(point["lon"], point["lat"]) for point in geometry]
        for start, end in zip(projected, projected[1:]):
            sx, sy = start
            ex, ey = end
            length = float(np.hypot(ex - sx, ey - sy))
            if length >= 30.0:
                segments.append((sx, sy, ex, ey, length))
    if not segments:
        return np.empty((0, 5), dtype=float)
    return np.array(segments, dtype=float)


def sample_line(points: list[tuple[float, float]], spacing_m: float) -> list[tuple[float, float]]:
    samples: list[tuple[float, float]] = []
    for start, end in zip(points, points[1:]):
        sx, sy = start
        ex, ey = end
        length = float(np.hypot(ex - sx, ey - sy))
        if length <= 0:
            continue
        count = max(1, int(length / spacing_m))
        for idx in range(count + 1):
            t = idx / count
            samples.append((sx + (ex - sx) * t, sy + (ey - sy) * t))
    return samples


def load_overpass_roads(
    bbox: tuple[float, float, float, float],
    *,
    road_source_digest: str | None = None,
) -> dict[str, object]:
    if road_source_digest is None:
        road_source_digest = overpass_source_digest(bbox)
    return _load_overpass_roads_cached(bbox, road_source_digest)


@lookup_cache(maxsize=256)
def _load_overpass_roads_cached(
    bbox: tuple[float, float, float, float],
    road_source_digest: str,
) -> dict[str, object]:
    west, south, east, north = bbox
    cache_path = overpass_cache_file(bbox)
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    if network_blocked():
        return {"elements": []}
    query = f"""
[out:json][timeout:25];
(
  way[highway~"motorway|trunk|primary|secondary|tertiary"]({south},{west},{north},{east});
);
out geom;
"""
    request = Request(
        "https://overpass-api.de/api/interpreter",
        data=urlencode({"data": query}).encode("utf-8"),
        headers={"User-Agent": "map-boundary-builder/0.1 local road matcher"},
    )
    try:
        with urlopen(request, timeout=lookup_timeout(35, cache_path)) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        record_lookup_failure(cache_path)
        return {"elements": []}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload) + "\n")
    return payload


load_overpass_roads.cache_clear = _load_overpass_roads_cached.cache_clear  # type: ignore[attr-defined]
load_overpass_roads.cache_info = _load_overpass_roads_cached.cache_info  # type: ignore[attr-defined]


def overpass_cache_file(bbox: tuple[float, float, float, float]) -> Path:
    rounded = ",".join(f"{value:.4f}" for value in bbox)
    key = hashlib.sha256(rounded.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / f"{key}.json"
