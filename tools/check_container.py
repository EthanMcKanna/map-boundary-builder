"""Test the installed Linux wheel from a read-only tools mount, offline."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from map_boundary_builder import place_index
from map_boundary_builder.pipeline import PipelineOptions, run_pipeline
from map_boundary_builder.pipeline_version import get_pipeline_version
from map_boundary_builder.runtime_warmup import prewarm_generation_runtime
from tools.check_picker import fixtures


def main():
    for module in ("native", "png", "svg", "mask", "detector", "fields"):
        import_module(f"_boundary_{module}")
    for name in place_index.TABLES:
        assert (place_index.directory() / f"{name}.idx").is_file(), name
        assert len(place_index.load(name)), name
    status = prewarm_generation_runtime()
    print(status)
    assert status["status"] == "ok"
    options = PipelineOptions(
        ocr_cache=False, allow_manual_placement=True, allow_tesseract_fallback=False
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixtures(root)
        for name, expected in (("one", 1), ("two", 2), ("blank", 2)):
            result = run_pipeline(root / f"{name}.png", options=options)
            items = result.choices or (result,)
            print(name, result.status, result.summary["total_s"], len(items))
            assert result.status == ("complete" if expected == 1 else "needs_selection")
            assert len(items) == expected
            for item in items:
                assert item.extraction.pixel_geometry.is_valid
                if name == "blank":
                    assert item.status == "needs_city" and item.georeference is None
                else:
                    assert item.status == "complete" and item.summary["city"] == "Austin"
    print(get_pipeline_version())


if __name__ == "__main__":
    main()
