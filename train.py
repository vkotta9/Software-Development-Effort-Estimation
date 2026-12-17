"""Train and evaluate every model, then save the stacking models for the web app.

    python train.py                 # every dataset
    python train.py china maxwell   # some of them

Writes metrics and plots to results/ and fitted models to models/.
"""
import argparse

import joblib
import matplotlib
import pandas as pd

from effort.config import DATASETS, MODEL_DIR, RESULTS_DIR
from effort.models import all_models, load, metrics, split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREY = "#1f5fa8", "#d9772b", "#a9b4c2"


def plot(ds, scores, y_test, pred):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    fig.suptitle(ds.title, fontweight="bold")

    order = scores["R2"].sort_values()
    ax[0].barh(order.index, order, color=[BLUE if m == "Stacking" else GREY for m in order.index])
    ax[0].bar_label(ax[0].containers[0], fmt="%.2f", padding=3)
    ax[0].margins(x=0.15)
    ax[0].set(title="R² on the test set", xlabel="R²")

    n = range(1, len(y_test) + 1)
    ax[1].plot(n, y_test, color=BLUE, label="Actual")
    ax[1].plot(n, pred, color=ORANGE, label="Predicted")
    ax[1].set(title="Actual and predicted effort (stacking)", xlabel="Test project", ylabel=f"Effort ({ds.unit})")
    ax[1].legend(frameon=False)

    ax[2].scatter(pred, y_test - pred, s=18, color=BLUE, alpha=0.7)
    ax[2].axhline(0, color="black", lw=0.8)
    ax[2].set(title="Residuals (stacking)", xlabel=f"Predicted effort ({ds.unit})", ylabel="Actual minus predicted")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(RESULTS_DIR / f"{ds.key}.png", dpi=110)
    plt.close(fig)


def train(ds):
    X, y = load(ds)
    X_train, X_test, y_train, y_test = split(X, y)
    rows = {}
    for name, model in all_models(ds).items():
        pred = model.fit(X_train, y_train).predict(X_test)
        rows[name] = metrics(y_test, pred)
    scores = pd.DataFrame(rows).T
    scores.index.name = "Model"
    # `model` and `pred` now belong to the last entry, which is the stacking ensemble.
    plot(ds, scores, y_test.to_numpy(), pred)
    scores.round(3).to_csv(RESULTS_DIR / f"{ds.key}.csv")
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{ds.key}.joblib")
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", metavar="dataset", help=f"any of: {', '.join(DATASETS)}")
    args = ap.parse_args()
    unknown = set(args.datasets) - DATASETS.keys()
    if unknown:
        ap.error(f"unknown dataset: {', '.join(sorted(unknown))}")
    RESULTS_DIR.mkdir(exist_ok=True)
    for key in args.datasets or DATASETS:
        ds = DATASETS[key]
        print(f"\n{ds.title} ({ds.unit})")
        print(train(ds).to_string(float_format=lambda v: f"{v:,.3f}"))


if __name__ == "__main__":
    main()
