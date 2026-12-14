import json
from contextlib import closing
from io import BytesIO

import pytest

from map_boundary_builder import geocoder, georeference, osm_places, osm_roads
from map_boundary_builder.network_policy import live_lookups, local_lookups, lookup_timeout, network_blocked


@pytest.fixture
def services(tmp_path, monkeypatch):
    monkeypatch.delenv("MAP_BOUNDARY_BLOCK_NETWORK", raising=False)
    for module in (geocoder, osm_places, osm_roads):
        monkeypatch.setattr(module, "CACHE_DIR", tmp_path / module.__name__)
    monkeypatch.setattr(geocoder, "PHOTON_CACHE_DIR", tmp_path / "photon")
    yield
    for fn in (geocoder._geocode_cached, osm_places.load_place_points, osm_places.load_overpass_places,
               osm_roads.load_road_points, osm_roads.load_overpass_roads):
        fn.cache_clear()


def test_local_misses_cannot_poison_live_geocodes_or_derived_arrays(services, monkeypatch):
    calls = []

    def request(req, timeout):
        calls.append(timeout)
        if "nominatim" in req.full_url:
            payload = [{"lon": 1, "lat": 2}]
        else:
            payload = {"elements": [{"tags": {"name": "Island"}, "lon": 1, "lat": 2,
                                    "geometry": [{"lon": 1, "lat": 2}, {"lon": 1.1, "lat": 2}]}]}
        return closing(BytesIO(json.dumps(payload).encode()))

    for module in (geocoder, osm_places, osm_roads):
        monkeypatch.setattr(module, "urlopen", request)
    bbox = (1, 2, 1.1, 2.1)
    with local_lookups():
        assert not geocoder.geocode("Missing Island")
        assert not osm_places.load_place_points(bbox)
        assert not osm_roads.load_road_points(bbox).size
    assert not calls
    with live_lookups(1) as budget:
        assert geocoder.geocode("Missing Island")
        assert osm_places.load_place_points(bbox)
        assert osm_roads.load_road_points(bbox).size
    assert len(calls) == 3 and all(0 < t <= 1 for t in calls)
    assert not budget.failed


def test_ambiguous_street_fragment_does_not_invent_a_city():
    assert "Willowbrook" not in georeference.place_query_text("Ook Ave")
    assert georeference.place_query_text("Willowbrook") == "Willowbrook"


def test_failed_provider_queries_are_only_skipped_for_the_current_run(services, monkeypatch):
    calls = []

    def request(req, timeout):
        calls.append(req.host)
        if len(calls) <= 2:
            raise TimeoutError
        return BytesIO(b'[{"lon":1,"lat":2}]')

    monkeypatch.setattr(geocoder, "urlopen", request)
    with live_lookups(1) as budget:
        assert not geocoder.geocode("Retry Island")
        assert not geocoder.geocode("Retry Island")
        assert budget.failed
    assert len(calls) == len(set(calls)) == 2
    with live_lookups(1) as retry:
        assert geocoder.geocode("Retry Island")
        assert not retry.failed
    assert len(calls) == 3


def test_expired_budget_reaches_threads_and_misses_are_retryable(services, monkeypatch):
    calls = []

    def request(req, timeout):
        calls.append(timeout)
        return BytesIO(b'[{"lon":1,"lat":2}]')

    monkeypatch.setattr(geocoder, "urlopen", request)
    queries = [("First Island", 1), ("Second Island", 1)]
    with live_lookups(0) as budget:
        assert georeference.geocode_many(queries) == [[], []]
        with pytest.raises(TimeoutError):
            lookup_timeout(5)
    assert budget.failed and not calls
    assert all(georeference.geocode_many(queries))
    assert len(calls) == 2


def test_nested_place_worker_inherits_policy(services, monkeypatch):
    modes = []

    def places(*args, **kwargs):
        modes.append(network_blocked())
        return []

    monkeypatch.setattr(georeference, "build_osm_place_control_points", places)
    monkeypatch.setattr(georeference, "build_geocoded_control_points", lambda *a, **kw: [])
    with local_lookups():
        assert georeference.build_control_points([], "Island", None) == []
    assert modes == [True]
    assert not network_blocked()
