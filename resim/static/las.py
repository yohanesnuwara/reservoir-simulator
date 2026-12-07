"""LAS 2.0 well-log files (no lasio needed).

    d = read_las("well.las")        # {MNEMONIC: array}, NULL values as NaN; wrapped files supported
"""
from __future__ import annotations

import re

import numpy as np


def read_las(path) -> dict:
    """{mnemonic (upper case): array} from a LAS 2.0 file, with the file's NULL value as NaN."""
    names, rows, null, section = [], [], -999.25, ""
    with open(path, errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("~"):
                section = s[1].upper()
                continue
            if section == "W" and s.upper().startswith("NULL"):
                null = float(re.split(r"\s+", s.split(":")[0].split(".", 1)[1].strip())[-1])
            elif section == "C":
                names.append(s.split(".")[0].strip().upper())
            elif section == "A":
                rows += s.split()               # wrapped files spread one depth over many lines
    a = np.array(rows, float).reshape(-1, len(names))
    a[np.isclose(a, null)] = np.nan
    return {n: a[:, i] for i, n in enumerate(names)}
