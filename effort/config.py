"""Per-dataset settings: features, tuned hyperparameters and web-form fields.

Features come from Table 3.2 of the project report and hyperparameters from
Tables 3.3 - 3.7. For Cocomo81 the gradient-boosting values follow the report's
source-code appendix, which differs from Table 3.5.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SEED = 1
TEST_SIZE = 0.30
CV_FOLDS = 5


@dataclass(frozen=True)
class Field:
    """One input on the web form."""
    name: str
    label: str
    help: str = ""
    choices: tuple = ()   # (value, text) pairs; empty means a number box


@dataclass(frozen=True)
class Dataset:
    key: str
    title: str
    target: str
    unit: str
    fields: tuple
    params: dict
    # Never offered to feature selection: IDs, and columns that restate the target.
    exclude: tuple = ()
    about: str = ""

    @property
    def features(self):
        return [f.name for f in self.fields]

    @property
    def csv(self):
        return DATA_DIR / f"{self.key}.csv"


def _scale(low, high):
    return tuple((i, f"{i}{' - ' + low if i == 1 else ' - ' + high if i == 5 else ''}") for i in range(1, 6))


_RATING = _scale("very low", "very high")

DATASETS = {
    "china": Dataset(
        key="china", title="China", target="Effort", unit="person-hours",
        about="499 projects sized in function points.",
        exclude=("ID", "N_effort"),
        fields=(
            Field("AFP", "Adjusted function points (AFP)", "Overall size of the software"),
            Field("Deleted", "Deleted function points", "Function points removed from existing code"),
            Field("NPDR_AFP", "Normalised productivity (NPDR_AFP)", "Hours needed per function point"),
            Field("Resource", "Resource type", "Team type", tuple((i, str(i)) for i in (1, 2, 3, 4))),
        ),
        params=dict(
            rf=dict(n_estimators=100, max_depth=100, max_features=3, min_samples_leaf=1, min_samples_split=2),
            knn=dict(n_neighbors=4, leaf_size=7, p=1),
            gb=dict(n_estimators=500, learning_rate=0.05, max_depth=100),
            xgb=dict(n_estimators=1500, max_depth=2, learning_rate=0.05, min_child_weight=1,
                     booster="gbtree", base_score=1),
            en=dict(alpha=1.0, l1_ratio=0.27),
        ),
    ),
    "cocomo81": Dataset(
        key="cocomo81", title="Cocomo81", target="ACT_EFFORT", unit="person-months",
        about="60 NASA projects described with COCOMO cost drivers.",
        fields=(
            Field("TIME", "CPU time constraint (TIME)", "", (
                (1.00, "Nominal"), (1.11, "High"), (1.30, "Very high"), (1.66, "Extra high"))),
            Field("VIRT", "Machine volatility (VIRT)", "", (
                (0.87, "Low"), (1.00, "Nominal"), (1.15, "High"))),
            Field("ACAP", "Analyst capability (ACAP)", "", (
                (1.00, "Nominal"), (0.86, "High"), (0.71, "Very high"))),
            Field("AEXP", "Application experience (AEXP)", "", (
                (1.00, "Nominal"), (0.91, "High"), (0.82, "Very high"))),
            Field("MODP", "Modern programming practices (MODP)", "", (
                (1.10, "Low"), (1.00, "Nominal"), (0.91, "High"), (0.82, "Very high"))),
            Field("LOC", "Size (LOC)", "Thousands of lines of code"),
        ),
        params=dict(
            rf=dict(n_estimators=100, max_depth=1000, max_features=3, min_samples_leaf=2, min_samples_split=4),
            knn=dict(n_neighbors=7, leaf_size=1, p=2),
            gb=dict(n_estimators=69, max_leaf_nodes=6, learning_rate=0.3),
            xgb=dict(n_estimators=900, max_depth=3, learning_rate=0.15, min_child_weight=1,
                     booster="gbtree", base_score=1),
            en=dict(alpha=0.01, l1_ratio=0.52),
        ),
    ),
    "maxwell": Dataset(
        key="maxwell", title="Maxwell", target="Effort", unit="person-hours",
        about="62 projects from a commercial bank in Finland.",
        fields=(
            Field("Ifc", "User interface (Ifc)", "", ((1, "Graphical"), (2, "Text"))),
            Field("Telonuse", "Telon used", "", ((0, "No"), (1, "Yes"))),
            Field("T02", "Development environment adequacy (T02)", "", _RATING),
            Field("T05", "Use of modern methods (T05)", "", _RATING),
            Field("T10", "Efficiency requirements (T10)", "", _RATING),
            Field("T14", "Staff tool skills (T14)", "", _RATING),
            Field("Duration", "Duration", "Months"),
            Field("Size", "Size", "Function points"),
        ),
        params=dict(
            rf=dict(n_estimators=100, max_depth=100, max_features=3, min_samples_leaf=1, min_samples_split=2),
            knn=dict(n_neighbors=5, leaf_size=25, p=1),
            gb=dict(n_estimators=500, learning_rate=0.01, max_depth=3),
            xgb=dict(n_estimators=100, max_depth=2, learning_rate=0.1, min_child_weight=2,
                     booster="gbtree", base_score=0.25),
            en=dict(alpha=10.0, l1_ratio=0.16),
        ),
    ),
    "desharnais": Dataset(
        key="desharnais", title="Desharnais", target="Effort", unit="person-hours",
        about="81 projects from Canadian software houses.",
        exclude=("Project",),
        fields=(
            Field("ManagerExp", "Manager experience", "Years"),
            Field("Length", "Length", "Months"),
            Field("PointsNonAdjust", "Unadjusted function points", "Transactions plus entities"),
            Field("PointsAjust", "Adjusted function points", "After the complexity adjustment"),
            Field("Language", "Language group", "", ((1, "1"), (2, "2"), (3, "3"))),
        ),
        params=dict(
            rf=dict(n_estimators=100, max_depth=20, max_features=2, min_samples_leaf=3, min_samples_split=4),
            knn=dict(n_neighbors=28, leaf_size=5, p=1),
            gb=dict(n_estimators=100, learning_rate=0.01, max_depth=3),
            xgb=dict(n_estimators=100, learning_rate=0.05, booster="gblinear", base_score=1),
            en=dict(alpha=10.0, l1_ratio=0.67),
        ),
    ),
}
