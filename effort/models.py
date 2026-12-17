"""Base learners, the stacking ensemble and the evaluation metrics."""
import math

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import CV_FOLDS, SEED, TEST_SIZE


def load(ds, features=None):
    """Return X (selected features) and y for a dataset."""
    df = pd.read_csv(ds.csv)
    return df[features or ds.features].astype(float), df[ds.target].astype(float)


def split(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


def base_learners(ds):
    p = ds.params
    return {
        "RF": RandomForestRegressor(random_state=SEED, **p["rf"]),
        "XGB": XGBRegressor(objective="reg:squarederror", random_state=SEED, n_jobs=1,
                            verbosity=0, **p["xgb"]),
        "GB": GradientBoostingRegressor(random_state=SEED, **p["gb"]),
        "EN": ElasticNet(max_iter=50_000, **p["en"]),
        "KNN": KNeighborsRegressor(**p["knn"]),
    }


def stacking(ds):
    """Five base learners whose out-of-fold predictions feed a linear regression."""
    return StackingRegressor(
        estimators=list(base_learners(ds).items()),
        final_estimator=LinearRegression(),
        cv=CV_FOLDS,
    )


def all_models(ds):
    """Every model in the comparison, each behind its own StandardScaler."""
    models = {**base_learners(ds), "LR": LinearRegression(), "Stacking": stacking(ds)}
    return {name: make_pipeline(StandardScaler(), m) for name, m in models.items()}


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "RMSE": math.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
    }
