"""Build the offline name tables. The two licensed data sets stay separate."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import unicodedata
from pathlib import Path
from zipfile import ZipFile

PACKAGE = Path(__file__).resolve().parents[1] / "map_boundary_builder"


def key(name: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", name.casefold()) if c.isalnum())


def geonames(archive, *, aliases=False):
    with ZipFile(archive) as z, z.open("cities500.txt") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            fields = line.split("\t")
            population = int(fields[14])
            name = fields[1]
            region = fields[8] + "." + fields[10]
            kind = "city" if population >= 50000 or fields[7] == "PPLC" else "town"
            primary = {key(name), key(fields[2])}
            if not aliases:
                tokens = primary
            elif kind == "city":
                # Alternate names can include old names and airport codes.
                # Keep these separate from the default automatic matches.
                tokens = {key(v) for v in fields[3].split(",") if not v.startswith("http")} - primary
                tokens = {v for v in tokens if (4 if v.isascii() else 2) <= len(v) <= 40}
            else:
                continue
            for token in sorted(tokens):
                yield token, name, fields[5], fields[4], population, region, kind


def qualifiers(admin, countries, path):
    # cities500 uses GeoNames' first-level codes, e.g. CA.08 for Ontario.
    display = {}
    names = {"GB": ["uk"], "US": ["unitedstatesofamerica"]}
    for line in countries.read_text(encoding="utf8").splitlines():
        if line.startswith("#") or not line:
            continue
        code, alpha3, _, _, country, *_ = line.split("\t")
        names.setdefault(code, []).extend([code, alpha3, country])
        display[code] = country
    canadian = ["AB", "BC", "MB", "NB", "NL", "-", "NS", "ON", "PE", "QC", "SK", "YT", "NT", "NU"]
    for line in admin.read_text(encoding="utf8").splitlines():
        code, name, ascii_name, _ = line.split("\t")
        country, _, sub = code.partition(".")
        names[code] = [name, ascii_name]
        display[code] = sub if country == "US" else name
        if sub.isalpha():
            names[code].append(sub)
        if country == "CA" and sub.isdigit() and 0 < int(sub) <= len(canadian):
            names[code].append(canadian[int(sub) - 1])
    with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as f:
        for code, labels in sorted(names.items()):
            f.write(
                (
                    "\t".join([code, display[code].replace(",", " "), *sorted(set(map(key, labels)))]) + "\n"
                ).encode()
            )
    print(path.name, len(names), "entries", hashlib.sha256(path.read_bytes()).hexdigest())


def neighborhoods(archive):
    """Keep populated-place subdivisions separate from municipalities.

    Streaming the world file avoids extracting two gigabytes of unrelated
    features. Index the local spelling and the ASCII transliteration.
    """
    with ZipFile(archive) as data, data.open("allCountries.txt") as src:
        for line in src:
            if b"\tP\tPPLX\t" not in line:
                continue
            fields = line.decode("utf8").split("\t")
            name = fields[1]
            region = fields[8] + "." + fields[10]
            for token in sorted({key(name), key(fields[2])}):
                yield token, name, fields[5], fields[4], int(fields[14]), region, "neighborhood"


def villages(archive, cities):
    """Small inhabited places absent from the main index.

    Administrative seats may be in cities500 even below its population
    cutoff. Deduplicate by GeoNames ID, not by spelling or region.
    """
    with ZipFile(cities) as data, data.open("cities500.txt") as src:
        known = {line.split(b"\t", 1)[0] for line in src}
    with ZipFile(archive) as data, data.open("allCountries.txt") as src:
        for line in src:
            if b"\tP\tPPL" not in line:
                continue
            raw = line.split(b"\t")
            if raw[7] not in {b"PPL", b"PPLL"} or raw[0] in known or not 0 < int(raw[14]) < 500:
                continue
            fields = line.decode("utf8").split("\t")
            name = fields[1]
            region = fields[8] + "." + fields[10]
            for token in sorted({key(name), key(fields[2])}):
                yield token, name, fields[5], fields[4], int(fields[14]), region, "village"


def osm():
    with gzip.open(PACKAGE / "osm_places_seed.json.gz") as f:
        places = json.load(f)["overpass_places"]
    for payload in places.values():
        for elem in payload.get("elements", []):
            tags = elem.get("tags", {})
            name = tags.get("name")
            coords = elem.get("center", elem)
            if name and "lon" in coords and "lat" in coords:
                yield key(name), name, coords["lon"], coords["lat"], 0, "", tags.get("place", "locality")
    seed = json.loads((PACKAGE / "geocoder_seed.json").read_text())
    for payload in seed["nominatim"].values():
        for item in payload:
            if name := item.get("name"):
                yield key(name), name, item["lon"], item["lat"], 0, "", item.get("addresstype", "poi")
    for payload in seed["photon"].values():
        for feature in payload.get("features", []):
            props = feature["properties"]
            if name := props.get("name"):
                lon, lat = feature["geometry"]["coordinates"]
                yield key(name), name, lon, lat, 0, "", props.get("osm_value", "poi")


def write(rows, path):
    records = set()
    for token, name, lon, lat, population, region, kind in rows:
        if len(token.encode("utf8")) < 3 or len(token) > 80 or token.isdecimal() or abs(float(lat)) >= 85:
            continue
        fields = (
            token,
            " ".join(name.split()),
            str(round(1e5 * float(lon))),
            str(round(1e5 * float(lat))),
            str(population),
            region,
            kind,
        )
        records.add("\t".join(fields))
    with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as f:
        for row in sorted(records):
            f.write((row + "\n").encode())
    print(path.name, len(records), "entries", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cities500", type=Path)
    parser.add_argument("--world", type=Path, help="GeoNames allCountries.zip containing named subdivisions")
    parser.add_argument("--admin", type=Path)
    parser.add_argument("--countries", type=Path)
    parser.add_argument("--out", type=Path, default=PACKAGE)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    print("source", hashlib.sha256(args.cities500.read_bytes()).hexdigest())
    write(geonames(args.cities500), args.out / "places.tsv.gz")
    write(geonames(args.cities500, aliases=True), args.out / "aliases.tsv.gz")
    if args.world:
        with args.world.open("rb") as src:
            print("neighborhood source", hashlib.file_digest(src, "sha256").hexdigest())
        write(neighborhoods(args.world), args.out / "neighborhoods.tsv.gz")
        write(villages(args.world, args.cities500), args.out / "villages.tsv.gz")
    write(osm(), args.out / "local.tsv.gz")
    qualifiers(
        args.admin or args.cities500.with_name("admin1CodesASCII.txt"),
        args.countries or args.cities500.with_name("countryInfo.txt"),
        args.out / "qualifiers.tsv.gz",
    )
