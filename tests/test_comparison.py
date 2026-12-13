import pytest
from shapely.geometry import MultiPolygon, Polygon, box, mapping, shape

from map_boundary_builder.comparison import measure


def test_direction_and_holes():
    a = box(0, 0, 2, 1)
    b = box(1, 0, 4, 1)
    result = measure({"before": mapping(a), "after": mapping(b)})
    info = result["summary"]
    assert info["percent"] == pytest.approx(50)
    assert info["added_km2"] == pytest.approx(24727, abs=2)
    assert info["removed_km2"] == pytest.approx(info["retained_km2"])
    pieces = {f["properties"]["change"]: shape(f["geometry"]) for f in result["features"]}
    assert pieces["added"].equals(b - a)
    assert pieces["removed"].equals(a - b)
    inner = box(0.1, 0.1, 1.9, 0.9)
    donut = mapping(a - inner)
    result = measure({"before": donut, "after": mapping(a)})
    assert shape(result["features"][0]["geometry"]).equals(inner)
    assert measure({"before": donut})["area_km2"] == pytest.approx(result["summary"]["retained_km2"])


def test_identical_disjoint_multipart_and_latitude():
    a = box(1, 0, 2, 1)
    pair = mapping(a | box(4, 0, 5, 1))
    b = mapping(box(1, 60, 2, 61))
    unchanged = measure({"before": pair, "after": pair})
    assert [f["properties"]["change"] for f in unchanged["features"]] == ["retained"]
    assert unchanged["summary"]["percent"] == 0
    disjoint = measure({"before": pair, "after": b})["summary"]
    assert disjoint["retained_km2"] == 0
    assert disjoint["added_km2"] / disjoint["removed_km2"] == pytest.approx(0.246, abs=0.001)


@pytest.mark.parametrize("geometry", [
    mapping(Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])),
    mapping(box(-179, 0, 179, 1)), mapping(box(0, 89, 1, 90)),
    {"type": "Point", "coordinates": [0, 0]},
    {"type": "Polygon", "coordinates": [[[1, 1]] * 6001]},
])
def test_reject_invalid_geometry(geometry):
    with pytest.raises(ValueError):
        measure({"before": geometry})


def test_interleaved_strips_rejected_before_overlay():
    horizontal = MultiPolygon([box(0, i / 120, 1, (i + .5) / 120) for i in range(120)])
    vertical = MultiPolygon([box(i / 120, 0, (i + .5) / 120, 1) for i in range(120)])
    with pytest.raises(ValueError, match="overlapping edges"):
        measure({"before": mapping(horizontal), "after": mapping(vertical)})


def test_split_edges_preserve_area_totals():
    a = Polygon([(0, 20), (4, 26), (5, 20)])
    b = Polygon([(0, 22), (4, 19), (5, 25)])
    info = measure({"before": mapping(a), "after": mapping(b)})["summary"]
    assert info["retained_km2"] + info["added_km2"] == pytest.approx(info["after_km2"], abs=1e-7)
    assert info["retained_km2"] + info["removed_km2"] == pytest.approx(info["before_km2"], abs=1e-7)


@pytest.mark.parametrize("inline", [True, False])
def test_geometry_endpoints(inline):
    from io import BytesIO
    import json
    from unittest.mock import Mock

    from api.index import handler
    from map_boundary_builder.web import BoundaryWebHandler

    cls = handler if inline else BoundaryWebHandler
    request = cls.__new__(cls)
    request.path = "/api/geometry"
    request.send_json = Mock()
    for doc in ({"before": mapping(box(0, 0, 1, 1))}, {"before": "bad"}, None):
        data = json.dumps(doc).encode()
        request.headers = {"Content-Length": str(len(data))}
        request.rfile = BytesIO(data)
        request.do_POST()
        args, kwargs = request.send_json.call_args
        if isinstance(doc, dict) and isinstance(doc["before"], dict):
            assert args[0]["area_km2"] > 12000
        else:
            assert kwargs["status"] == 400 and "error" in args[0]
