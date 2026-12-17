"""Convert the original PROMISE .arff files into the clean CSVs in data/.

Only needed if you want to rebuild data/ from scratch:
    python scripts/prepare_data.py <folder containing the .arff files>

Expected files: chinaOriginal.arff, cocomonasa_v1.arff, desharnais_1_1.arff, maxwell.arff
"""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"

# Standard COCOMO-81 effort multipliers (Boehm, 1981).
COCOMO = {
    "RELY": dict(Very_Low=0.75, Low=0.88, Nominal=1.00, High=1.15, Very_High=1.40),
    "DATA": dict(Low=0.94, Nominal=1.00, High=1.08, Very_High=1.16),
    "CPLX": dict(Very_Low=0.70, Low=0.85, Nominal=1.00, High=1.15, Very_High=1.30, Extra_High=1.65),
    "TIME": dict(Nominal=1.00, High=1.11, Very_High=1.30, Extra_High=1.66),
    "STOR": dict(Nominal=1.00, High=1.06, Very_High=1.21, Extra_High=1.56),
    "VIRT": dict(Low=0.87, Nominal=1.00, High=1.15, Very_High=1.30),
    "TURN": dict(Low=0.87, Nominal=1.00, High=1.07, Very_High=1.15),
    "ACAP": dict(Very_Low=1.46, Low=1.19, Nominal=1.00, High=0.86, Very_High=0.71),
    "AEXP": dict(Very_Low=1.29, Low=1.13, Nominal=1.00, High=0.91, Very_High=0.82),
    "PCAP": dict(Very_Low=1.42, Low=1.17, Nominal=1.00, High=0.86, Very_High=0.70),
    "VEXP": dict(Very_Low=1.21, Low=1.10, Nominal=1.00, High=0.90),
    "LEXP": dict(Very_Low=1.14, Low=1.07, Nominal=1.00, High=0.95),
    "MODP": dict(Very_Low=1.24, Low=1.10, Nominal=1.00, High=0.91, Very_High=0.82),
    "TOOL": dict(Very_Low=1.24, Low=1.10, Nominal=1.00, High=0.91, Very_High=0.83),
    "SCED": dict(Very_Low=1.23, Low=1.08, Nominal=1.00, High=1.04, Very_High=1.10),
}


def read_arff(path):
    """Minimal ARFF reader: attribute names plus comma-separated rows."""
    names, rows, in_data = [], [], False
    for raw in Path(path).read_text(errors="replace").splitlines():
        line = raw.split("%")[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("@attribute"):
            names.append(line.split()[1])
        elif low.startswith("@data"):
            in_data = True
        elif in_data:
            rows.append([v.strip() for v in line.split(",")])
    return pd.DataFrame(rows, columns=names)


def main(src):
    src = Path(src)
    china = read_arff(src / "chinaOriginal.arff").apply(pd.to_numeric)
    cocomo = read_arff(src / "cocomonasa_v1.arff")
    for col, table in COCOMO.items():
        cocomo[col] = cocomo[col].map(table)
    cocomo = cocomo.apply(pd.to_numeric)
    desharnais = read_arff(src / "desharnais_1_1.arff").apply(pd.to_numeric)
    maxwell = read_arff(src / "maxwell.arff").apply(pd.to_numeric)
    for name, df in dict(china=china, cocomo81=cocomo, desharnais=desharnais, maxwell=maxwell).items():
        assert not df.isna().any().any(), f"{name}: unmapped or missing values"
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:<11} {df.shape[0]} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    main(sys.argv[1])
