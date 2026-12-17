"""Observations and camera fits shared by the pipeline and offline evaluators."""

from __future__ import annotations

from dataclasses import dataclass

from .geocoder import GeocodeResult
from .georef_transform import GeoreferenceTransform


@dataclass(frozen=True)
class OcrLabel:
    text: str
    x: float
    y: float
    width: float
    height: float
    confidence: float
    angle: float = 0.0  # radians along the text baseline in image coordinates

    @property
    def oriented_box(self):
        return self.x, self.y, self.width, self.height, self.angle


@dataclass(frozen=True)
class RoadMatchResult:
    transform: GeoreferenceTransform
    score: float
    sampled_points: int
    anchor_label: OcrLabel | None = None
    base_score: float | None = None
    tie_points: int = 0
    centerline_adjustment_px: float = 0.0
    stroke_pixels: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class ControlPoint:
    label: OcrLabel
    geocode: GeocodeResult

    @property
    def pixel(self) -> tuple[float, float]:
        return self.label.x, -self.label.y

    @property
    def mercator(self) -> tuple[float, float]:
        return self.geocode.mercator


@dataclass(frozen=True)
class GeoreferenceResult:
    transform: GeoreferenceTransform
    control_points: list[ControlPoint]
    residual_median_m: float
    residual_p90_m: float
    road_match: RoadMatchResult | None = None
    road_match_elapsed_s: float | None = None
    city_basis: str | None = None
    # A sparse fit may be usable for the target but not the whole image.
    # Maximum distance from the centroid of the control pixels.
    supported_radius_px: float | None = None
