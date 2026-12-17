"""Web app: choose a dataset, describe a project, get an effort estimate.

    python app.py        then open http://127.0.0.1:5000
"""
import math

import joblib
import pandas as pd
from flask import Flask, abort, redirect, render_template, request, url_for

from effort.config import DATASETS, MODEL_DIR

app = Flask(__name__)
_models = {}


def get_model(key):
    if key not in _models:
        path = MODEL_DIR / f"{key}.joblib"
        if not path.exists():
            abort(503, description="This model has not been trained yet. Run: python train.py")
        _models[key] = joblib.load(path)
    return _models[key]


def data_ranges(ds):
    df = pd.read_csv(ds.csv)
    return {f.name: (df[f.name].min(), df[f.name].max()) for f in ds.fields}


RANGES = {key: data_ranges(ds) for key, ds in DATASETS.items()}


def read_form(ds, form):
    """Return (values, errors) for a submitted form."""
    values, errors = {}, {}
    for f in ds.fields:
        raw = form.get(f.name, "").strip()
        try:
            value = float(raw)
        except ValueError:
            errors[f.name] = "Enter a number."
            continue
        if not math.isfinite(value) or value < 0:
            errors[f.name] = "Enter a number that is zero or more."
        elif f.choices and value not in [c[0] for c in f.choices]:
            errors[f.name] = "Choose one of the options."
        else:
            values[f.name] = value
    return values, errors


@app.get("/")
def home():
    key = request.args.get("dataset")
    if key in DATASETS:
        return redirect(url_for("predict", key=key))
    return render_template("home.html", datasets=DATASETS.values())


@app.route("/predict/<key>", methods=["GET", "POST"])
def predict(key):
    ds = DATASETS.get(key) or abort(404, description="There is no dataset with that name.")
    if request.method == "GET":
        return render_template("form.html", ds=ds, ranges=RANGES[key], form={}, errors={})

    values, errors = read_form(ds, request.form)
    if errors:
        return render_template("form.html", ds=ds, ranges=RANGES[key], form=request.form, errors=errors), 400

    effort = float(get_model(key).predict(pd.DataFrame([values])[ds.features])[0])
    outside = [f.label for f in ds.fields
               if not RANGES[key][f.name][0] <= values[f.name] <= RANGES[key][f.name][1]]
    return render_template("result.html", ds=ds, effort=effort, outside=outside)


@app.errorhandler(404)
@app.errorhandler(503)
def show_error(err):
    return render_template("error.html", message=err.description), err.code


if __name__ == "__main__":
    app.run()
