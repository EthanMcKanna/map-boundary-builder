"""Exercise the real server and UI with temporary, offline inputs in Chrome.

Run from the checkout with python -m tools.check_picker. Install playwright-core
and maplibre-gl@5.24.0 locally first. No map tiles or outside APIs are used.
"""

from __future__ import annotations

import os
import subprocess
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import cv2
import numpy as np
from PIL import Image


def fixtures(root: Path) -> None:
    # Independently draw paint over road pixels. The third map deliberately
    # contains no geographic clues, so it should require manual placement.
    from map_boundary_builder import atlas

    ink = atlas.tile("Austin")[734:1314, 584:1464].astype(np.float32)
    for name, count in (("one", 1), ("two", 2), ("blank", 2)):
        image = np.full((580, 880, 3), 245, dtype=np.uint8)
        for i, color in enumerate(((55, 138, 232), (250, 153, 73))[:count]):
            ring = np.array(
                [(50, 130), (230, 90), (325, 125), (395, 320), (291, 423), (140, 445), (45, 322)],
                dtype=np.int32,
            )
            cv2.fillPoly(
                image, [ring + np.array([430 * i, 0], np.int32)], color if name != "blank" else (55, 138, 232)
            )
        if name != "blank":
            image = np.clip(image - ink[:, :, None] * (60 / ink.max()), 0, 255).astype(np.uint8)
            cv2.putText(image, "Austin", (370, 60), 0, 1.15, (57, 66, 78), 2, cv2.LINE_AA)
        Image.fromarray(image).save(root / f"{name}.png")


def main() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        os.environ["MAP_BOUNDARY_BLOCK_NETWORK"] = "1"
        os.environ["MAP_BOUNDARY_WEB_OUT"] = str(root / "runs")
        os.environ["MAP_BOUNDARY_CACHE_DIR"] = str(root / "cache")
        serve(root)


def serve(root: Path) -> None:
    from map_boundary_builder.web import BoundaryWebHandler

    with ThreadingHTTPServer(("127.0.0.1", 0), BoundaryWebHandler) as server:
        fixtures(root)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            subprocess.run(
                ["node", Path(__file__).with_suffix(".cjs"), f"http://127.0.0.1:{server.server_port}", root],
                check=True,
                timeout=150,
            )
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
