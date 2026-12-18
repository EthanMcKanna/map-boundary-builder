from __future__ import annotations

import math
import re

AUTO_CITY_TOKENS = {"auto", "automatic", "autodetect", "detect"}
FALSE_BOOLEAN_TOKENS = {"0", "false", "no", "off", ""}


def float_field(fields: dict[str, str], name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(fields.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def int_field(fields: dict[str, str], name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(fields.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def bool_field(fields: dict[str, str], name: str, *, default: bool) -> bool:
    value = fields.get(name)
    if value is None:
        return default
    return value.strip().lower() not in FALSE_BOOLEAN_TOKENS


def city_hint_for_request(fields: dict[str, str]) -> str | None:
    city = fields.get("city", "").strip()
    if not city:
        return None
    if re.sub(r"[^a-z0-9]+", "", city.lower()) in AUTO_CITY_TOKENS:
        return None
    return city


def include_overlay_for_request(fields: dict[str, str]) -> bool:
    return bool_field(fields, "include_overlay", default=True)


def extraction_hints_for_request(fields: dict[str, str]) -> dict[str, object] | None:
    hints: dict[str, object] = {}
    seed_x = fields.get("seed_x", "").strip()
    seed_y = fields.get("seed_y", "").strip()
    if seed_x and seed_y:
        try:
            point = (float(seed_x), float(seed_y))
            if all(math.isfinite(value) and value >= 0.0 for value in point):
                hints["seed_point"] = point
        except ValueError:
            pass

    target = fields.get("target_color", "").strip().lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{6}", target):
        hints["target_rgb"] = tuple(int(target[index : index + 2], 16) for index in (0, 2, 4))
    return hints or None


def proposal_field(fields: dict[str, str]) -> int | None:
    value = fields.get("proposal", "").strip()
    if not value:
        return None
    if not re.fullmatch("[1-5]", value) or extraction_hints_for_request(fields):
        raise ValueError("Choose one numbered proposal, a seed, or a target color.")
    return int(value)


def selection_payload(result):
    """Serializable, stateless choices for streaming and serverless clients.

    Only the selected outcome enters the client history. All candidates
    share a single camera, so switching takes no additional HTTP request.
    """
    proposals = []
    for item, choice in zip(result.summary["proposals"], result.choices, strict=True):
        summary = dict(
            choice.summary,
            can_resume=choice.status == "needs_city" and result.summary.get("can_resume", False),
        )
        proposals.append(
            dict(
                item,
                outcome={
                    "status": choice.status,
                    "summary": summary,
                    "city": summary.get("city"),
                    "artifacts": {"geojson_inline": choice.geojson} if choice.geojson else {},
                },
            )
        )
    return dict(result.summary, proposals=proposals)
