"""Build offline landmark data from NCES EDGE 2024–25 and IMLS PLS FY2024.

Pass the two original archives. Only institution names, postal cities,
states and coordinates are retained. No geometry or source map is included.
"""
import csv
import gzip
import hashlib
import io
from pathlib import Path
import sys
import zipfile

SCHOOLS = "9dc51ecd5cdf6e38bdb679f7ac95e2bf73ee3fb48718b8612cf830800cffb288"
LIBRARIES = "73910b723f23d5ab6a45d472195621d5733a26c79e089494ae1e45f908bbbb8c"


def rows(path, digest, member):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Review changed data source {path} before rebuilding")
    with zipfile.ZipFile(path) as archive:
        data = archive.read(member)
    try:
        return io.StringIO(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        return io.StringIO(data.decode("cp1252"))


def build(schools, libraries, output):
    records = set()

    def add(kind, name, city, state, lon, lat):
        if not name or not city or not lon or not lat:
            return
        if not (-180 <= float(lon) < -50 and 15 < float(lat) < 73):
            return
        key, title = (" ".join(v.lower().split()) for v in (city, name))
        records.add(f"{key}\t{state}\t{kind}\t{title}\t{float(lon):.5f}\t{float(lat):.5f}\n")

    for school in csv.reader(rows(schools, SCHOOLS, "EDGE_GEOCODE_PUBLICSCH_2425.TXT"), delimiter="|"):
        add("S", school[2], school[5], school[6], school[13], school[12])
    for lib in csv.DictReader(rows(libraries, LIBRARIES, "CSV/pls_fy24_outlet_pud24i.csv")):
        if lib["C_OUT_TY"] in {"CE", "BR"}:
            add("L", lib["LIBNAME"], lib["CITY"], lib["STABR"], lib["LONGITUD"], lib["LATITUDE"])
    with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as stream:
        stream.write("".join(sorted(records)).encode())
    print(len(records), "landmarks")


if __name__ == "__main__":
    with open(sys.argv[3], "wb") as dst:
        build(sys.argv[1], sys.argv[2], dst)
