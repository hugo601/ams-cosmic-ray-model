"""Fetch the official, time-integrated elemental tables for the inventory.

The normal Phase A run uses the archived files and needs no network.
"""
from pathlib import Path
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
TABLES = {"Ne": "202001/table-si", "Mg": "202001/table-sii", "Si": "202001/table-siii",
          "Fe": "202101/table-si", "Na": "202104/table-si", "Al": "202104/table-sii",
          "F": "202302/table-sm-vi-F", "S": "202302/table-sm-i-S",
          "P": "202601/table-s1", "Cl": "202601/table-s2", "Ar": "202601/table-s3",
          "K": "202601/table-s4", "Ca": "202601/table-s5"}


def source(element):
    return "https://ams02.space/sites/default/files/publication/" + TABLES[element] + ".csv"


def archive(element):
    return HERE / "inputs" / f"ams_{element}_time_averaged.csv"


def main():
    for element in TABLES:
        path = archive(element)
        if path.exists():
            continue
        path.parent.mkdir(exist_ok=True)
        with urlopen(source(element), timeout=30) as response:
            data = response.read()
        header = data.splitlines()[0].lower()
        if b"rigidity" not in header or b"flux" not in header:
            raise ValueError(f"Unexpected AMS CSV header for {element}: {header!r}")
        path.write_bytes(data)
        print(element, len(data), flush=True)


if __name__ == "__main__":
    main()
