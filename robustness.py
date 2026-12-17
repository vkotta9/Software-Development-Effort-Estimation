"""How much do the scores depend on the train/test split?

    python robustness.py              # 20 random splits per dataset
    python robustness.py --splits 5   # quicker

The datasets are small, so one split can flatter or punish a model. This repeats
the evaluation over many splits and reports the median R² and its middle-50%
range. China is also scored without NPDR_AFP, which is close to effort / size
and so gives most of the answer away.
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from effort.config import DATASETS, RESULTS_DIR, TEST_SIZE
from effort.models import all_models, load


def one_split(ds, features, seed):
    X, y = load(ds, features)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed)
    return {name: r2_score(y_test, m.fit(X_train, y_train).predict(X_test)) for name, m in all_models(ds).items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=int, default=20)
    args = ap.parse_args()

    runs = [(ds.title, ds, ds.features) for ds in DATASETS.values()]
    china = DATASETS["china"]
    runs.insert(1, ("China without NPDR_AFP", china, [f for f in china.features if f != "NPDR_AFP"]))

    rows = []
    for title, ds, features in runs:
        scores = pd.DataFrame(Parallel(n_jobs=-1)(
            delayed(one_split)(ds, features, seed) for seed in range(args.splits)))
        q1, med, q3 = np.percentile(scores, [25, 50, 75], axis=0)
        for i, model in enumerate(scores.columns):
            rows.append(dict(Dataset=title, Model=model, Median_R2=med[i], Q1=q1[i], Q3=q3[i]))
        print(f"\n{title}")
        print(pd.DataFrame(rows[-len(scores.columns):]).drop(columns="Dataset").round(3).to_string(index=False))
    pd.DataFrame(rows).round(3).to_csv(RESULTS_DIR / "robustness.csv", index=False)


if __name__ == "__main__":
    main()
