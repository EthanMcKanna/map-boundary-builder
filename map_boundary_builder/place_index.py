"""Optional container build step for the offline place-name tables."""

from __future__ import annotations

import argparse
import gzip
import os
import zlib
from hashlib import sha256
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile

import _boundary_native as native

try:
    from _boundary_png import inflate as _inflate
except ImportError:
    _inflate = gzip.decompress

TABLES = ("places", "local", "neighborhoods", "villages", "aliases", "public_sites", "omissions")
_HEADER = Struct("<4s32sI")
_MAX_BYTES = 64 * 1024 * 1024


def directory():
    cache = Path(os.environ.get("MAP_BOUNDARY_CACHE_DIR", ".cache/map-boundary-builder"))
    return Path(os.environ.get("MAP_BOUNDARY_INDEX_DIR", cache / "indexes"))


def _source(name):
    if name not in TABLES:
        raise ValueError("Unknown name table")
    return Path(__file__).with_name(name + ".tsv.gz").read_bytes()


def _load(source, index):
    # The source digest pins an index to its exact input. The checksum is
    # for interrupted or corrupted copies, not a substitute for validation
    # of the individual field lengths and bounds in the native loader.
    try:
        with index.open("rb") as stream:
            header = stream.read(_HEADER.size)
            if len(header) == _HEADER.size:
                magic, digest, check = _HEADER.unpack(header)
                if magic == b"MBG1" and digest == sha256(source).digest():
                    data = stream.read(_MAX_BYTES + 1)
                    if len(data) <= _MAX_BYTES and check == zlib.crc32(data):
                        return native.Gazetteer.unpack(data)
    except (OSError, ValueError):
        pass
    return native.Gazetteer(_inflate(source))


def load(name):
    return _load(_source(name), directory() / (name + ".idx"))


def build(name, folder):
    source = _source(name)
    table = native.Gazetteer(_inflate(source))
    data = table.pack()
    if len(data) > _MAX_BYTES:
        raise ValueError("Place index exceeds the size limit")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (name + ".idx")
    with NamedTemporaryFile(dir=folder, delete_on_close=False) as f:
        f.write(_HEADER.pack(b"MBG1", sha256(source).digest(), zlib.crc32(data)))
        f.write(data)
        f.close()
        path = Path(f.name)
        path.chmod(0o644)
        path.replace(target)
    return len(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=directory())
    args = parser.parse_args()
    for name in TABLES:
        print(name, build(name, args.out), "entries")


if __name__ == "__main__":
    main()
