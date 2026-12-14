"""Marker association on crowded printed maps."""
from map_boundary_builder import civic
from map_boundary_builder.ocr import OcrLabel


def test_consistent_offsets_discard_the_neighbor_under_a_name():
    # The last dot is closer to the text box than the true first dot.
    markers = [((100, y), 10) for y in (80, 160, 240, 320)]
    markers.append(((121, 82), 10))
    labels = [OcrLabel(f"School {i}", 109 + w/2, y, w, 14, 95)
              for i, (w, y) in enumerate(zip((90, 50, 60, 100), (80, 160, 240, 320)))]
    adjacent = civic._adjacent_labels(labels, markers)
    assert [list(adjacent[f"school {i}"]) for i in range(4)] == [[0], [1], [2], [3]]


def test_repeated_text_on_one_marker_does_not_override_mixed_alignment():
    markers = [((100, 80), 10), ((100, 180), 10)]
    labels = [OcrLabel(f"Alias {i}", 139, 80, 60, 14, 95) for i in range(5)]
    labels.append(OcrLabel("Library", 61, 180, 60, 14, 95))
    assert list(civic._adjacent_labels(labels, markers)["library"]) == [1]
