"""Run the genetic algorithm and print the features it keeps.

    python select_features.py                 # every dataset
    python select_features.py cocomo81        # one dataset
    python select_features.py --quick         # small population, for a fast demo

Only the training rows are used, so the test set stays unseen.
"""
import argparse
import json

import pandas as pd

from effort.config import DATASETS, RESULTS_DIR
from effort.genetic import select_features
from effort.models import split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", metavar="dataset", help=f"any of: {', '.join(DATASETS)}")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    unknown = set(args.datasets) - DATASETS.keys()
    if unknown:
        ap.error(f"unknown dataset: {', '.join(sorted(unknown))}")
    size = dict(population=20, generations=8, patience=4) if args.quick else {}

    out = RESULTS_DIR / ("ga_features_quick.json" if args.quick else "ga_features.json")
    found = json.loads(out.read_text()) if out.exists() else {}
    for key in args.datasets or DATASETS:
        ds = DATASETS[key]
        df = pd.read_csv(ds.csv)
        X = df.drop(columns=[ds.target, *ds.exclude])
        X_train, _, y_train, _ = split(X, df[ds.target])
        print(f"\n{ds.title}: {X.shape[1]} candidate features")
        res = select_features(X_train, y_train, verbose=True, **size)
        print(f"  kept {len(res.features)}: {', '.join(res.features)}")
        found[key] = dict(features=res.features, cv_mae=round(res.score, 2), subsets_tried=res.evaluated)
        out.write_text(json.dumps(found, indent=2) + "\n")
    print(f"\nSaved to {out.relative_to(RESULTS_DIR.parent)}")


if __name__ == "__main__":
    main()
