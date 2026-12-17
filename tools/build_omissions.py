"""Index names with missing glyphs for a Latin-only map reader.

A missing letter is not a spelling variant. Keep these hypotheses in a
separate table so they can never become exact matches or city hints.
Rebuild after the three regular GeoNames tables have been generated.
"""

from __future__ import annotations

import argparse
import gzip
import unicodedata
from pathlib import Path

from tools.build_places import PACKAGE, key, write


def omissions(folder):
    for table in ("places", "neighborhoods", "public_sites"):
        with gzip.open(folder / f"{table}.tsv.gz", "rt", encoding="utf8") as rows:
            for row in rows:
                _, name, lon, lat, population, region, kind = row.rstrip("\n").split("\t")
                if name.isascii():
                    continue
                # Strip unsupported characters before case folding. Otherwise
                # a missing ß would become two lowercase s characters.
                text = unicodedata.normalize("NFKD", name)
                token = key(text.encode("ascii", "ignore").decode())
                if 4 <= len(token) <= 48 and 1 <= len(key(name)) - len(token) <= 3:
                    yield token, name, int(lon) / 1e5, int(lat) / 1e5, population, region, kind


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=PACKAGE)
    args = parser.parse_args()
    write(omissions(args.folder), args.folder / "omissions.tsv.gz")
