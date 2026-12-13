import hashlib
from dataclasses import replace
from http import HTTPStatus

import numpy as np
import pytest
from shapely.geometry import box

from map_boundary_builder import web
from map_boundary_builder.extract import ExtractionResult
from map_boundary_builder.pipeline import PipelineOptions, PipelineResult


@pytest.fixture
def prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "CITY_RETRIES", {})
    path = tmp_path / "image.png"
    path.write_bytes(b"original image")
    state = web.RunState("test", None, path.name, tmp_path, path, tmp_path / "result", tmp_path)
    mask = np.ones((20, 30), dtype=bool)
    extraction = ExtractionResult(mask, "test", box(0, 0, 30, 20), 1, 1, 1)
    result = PipelineResult("needs_city", "no_city_context", {}, extraction=extraction)
    options = PipelineOptions()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return state, result, options, digest


def test_city_retry_requires_same_image_and_options_and_is_one_use(prompt):
    state, result, options, digest = prompt
    assert web.remember_city_retry(state, options, result)
    for key, settings in (("different", options), (digest, replace(options, seed_point=(3, 7)))):
        with pytest.raises(web.RequestError) as error:
            web.take_city_retry(state.run_id, key, settings)
        assert error.value.status == HTTPStatus.CONFLICT
    retry = web.take_city_retry(state.run_id, digest, options)
    assert retry.result is result and retry.image_path == state.image_path
    with pytest.raises(web.RequestError):
        web.take_city_retry(state.run_id, digest, options)


def test_city_retry_expires_and_caps_retained_masks(prompt, monkeypatch):
    state, result, options, digest = prompt
    monkeypatch.setattr(web, "MAX_RETRY_MASK_BYTES", result.extraction.mask.nbytes)
    monkeypatch.setattr(web.time, "monotonic", lambda: 0)
    web.remember_city_retry(state, options, result)
    web.remember_city_retry(replace(state, run_id="new"), options, result)
    assert list(web.CITY_RETRIES) == ["new"]
    monkeypatch.setattr(web.time, "monotonic", lambda: 121)
    with pytest.raises(web.RequestError):
        web.take_city_retry("new", digest, options)


def test_city_retry_never_retains_failed_or_transient_results(prompt):
    state, result, options, _ = prompt
    assert not web.remember_city_retry(state, options, replace(result, status="failed"))
    assert not web.remember_city_retry(state, options, replace(result, cacheable=False))
    assert not web.CITY_RETRIES
