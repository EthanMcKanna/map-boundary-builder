"""Index named public landmarks from the GeoNames world dump for offline matching.

The table complements the regional OSM extracts. Keep non-Latin spellings
as well as ASCII names. Use the same offline name index as towns, including
the original display name, normalized spellings and administrative area.
"""

from __future__ import annotations

import argparse
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

from tools.build_places import PACKAGE, key, write

FEATURES = frozenset(
    [
        "AIRP",
        "BUSTN",
        "GDN",
        "HSP",
        "HSPC",
        "LIBR",
        "MALL",
        "MTRO",
        "MUS",
        "PRK",
        "RSTN",
        "RSTP",
        "SCHC",
        "SQR",
        "STDM",
        "STNB",
        "STNM",
        "THTR",
        "UNIV",
        "ZOO",
    ]
)


def public_sites(archive, *, require_country=True):
    with ZipFile(archive) as data, data.open("allCountries.txt") as src:
        for line in src:
            if b"\tS\t" not in line and b"\tL\tPRK\t" not in line:
                continue
            fields = line.decode("utf8").split("\t")
            if (
                fields[7] not in FEATURES
                or (require_country and not fields[8])
                or abs(float(fields[4])) >= 85
            ):
                continue
            yield fields[1], fields[2], float(fields[5]), float(fields[4]), fields[8] + "." + fields[10]


def spellings(archive):
    for name, alias, lon, lat, region in public_sites(archive, require_country=False):
        for token in {key(name), key(alias)}:
            if 5 <= len(token.encode()) <= 80:
                yield token, name, lon, lat, 0, region, "landmark"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path, help="GeoNames allCountries.zip")
    parser.add_argument("--out", type=Path, default=PACKAGE / "public_sites.tsv.gz")
    args = parser.parse_args()
    with args.world.open("rb") as src:
        print("source", file_digest(src, "sha256").hexdigest())
    write(spellings(args.world), args.out)
