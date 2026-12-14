#!/usr/bin/env python3
"""Freeze the 2020 elemental kinetic-energy LIS or the updated 2021 Fe LIS."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://arxiv.org/pdf/2006.01337v3"
PDF_SHA = "ddd31668a54dd3cc75d29f09e816f9cc51ad008def100fd8d4d4b1786fa72b66"
FE_SHA = "72c53c0966b696b6b92731e7b999ad00527dd81e8a8240277fb4c0fea4e3fd2a"
ELEMENTS = {"p": 1, "He": 2, "C": 6, "N": 7, "O": 8, "Ne": 10, "Mg": 12,
            "Si": 14, "S": 16, "Ca": 20, "Fe": 26}
NUMBER = r"(\d\.\d{3}e[+-]\d{2})"


def extract(pdf, *, iron_2021=False):
    digest = sha256(pdf.read_bytes()).hexdigest()
    if digest != (FE_SHA if iron_2021 else PDF_SHA):
        raise ValueError("Unexpected PDF. Check version and tables before updating the frozen hash.")
    doc = PdfReader(pdf)
    tables = {}
    elements = {"Fe": 26} if iron_2021 else ELEMENTS
    for name, z in elements.items():
        page = 12 if iron_2021 else 33 + 2*z
        table = "5" if iron_2021 else f"C{2*z}"
        text = doc.pages[page-1].extract_text()
        if not re.search(rf"Table {table}\.\s*Z\s*=\s*{z}\b", text) or "GeV/n" not in text:
            raise ValueError(f"Wrong table or units on p. {page}")
        # PDF columns are independent (T, J) pairs. Some final cells are ellipses.
        pairs = sorted((float(t), float(j)) for t, j in re.findall(NUMBER + r"\s+" + NUMBER, text))
        t, j = zip(*pairs)
        if (len(set(t)) != len(pairs) or len(pairs) != (200 if z <= 2 else 172)
                or min(j) <= 0 or t[0] != .001 or t[-1] < 9e4):
            raise ValueError(f"Incomplete LIS table for {name}")
        tables[name] = dict(Z=z, table=table, page=page, T_GeV_n=t, J=j)
    if iron_2021:
        return dict(source="https://arxiv.org/pdf/2101.12735v2", doi="10.3847/1538-4357/abf11c",
                    pdf_sha256=digest, units="m^-2 s^-1 sr^-1 (GeV/n)^-1", tables=tables)
    return dict(source=SOURCE, doi="10.3847/1538-4365/aba901", pdf_sha256=digest,
                scenario="I", units="m^-2 s^-1 sr^-1 (GeV/n)^-1", tables=tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--iron-2021", action="store_true", help="Extract arXiv:2101.12735v2 Table 5")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = extract(args.pdf, iron_2021=args.iron_2021)
    name = "boschini2021_fe_lis.json" if args.iron_2021 else "boschini2020_lis.json"
    output = args.output or ROOT / "data/raw" / name
    # Keep the original Windows extraction's hash on all platforms.
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8",
                      newline="\n" if args.iron_2021 else "\r\n")
    print(output, sha256(output.read_bytes()).hexdigest())
