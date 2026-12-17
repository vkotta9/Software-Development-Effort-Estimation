# Software effort estimation with a genetic algorithm and stacking

**Author:** Vijay Kumar Kotta ([@vkotta9](https://github.com/vkotta9))

Predicts how much work a software project will take, using a genetic algorithm to choose the input
features and a stacked ensemble to make the estimate. It includes a small Flask web app.

This is a 2026 rebuild of our B.Tech final-year project (GMR Institute of Technology, May 2022). The
code was rewritten from the project report.

| Choose a dataset | Describe the project | Get an estimate |
|---|---|---|
| ![Dataset choice](docs/home.png) | ![Input form](docs/form.png) | ![Estimated effort](docs/result.png) |

## Run it

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                  # trains the models, under a minute
python app.py                    # then open http://127.0.0.1:5000
```

Other commands:

```bash
python select_features.py --quick   # watch the genetic algorithm choose features
python robustness.py                # score every model on 20 random splits (a few minutes)
python -m pytest                    # run the tests
```

## How it works

```mermaid
flowchart LR
    A[Dataset] --> B[Genetic algorithm<br>feature selection]
    B --> C[Standardisation]
    C --> D[Random forest]
    C --> E[XGBoost]
    C --> F[Gradient boosting]
    C --> G[Elastic net]
    C --> H[KNN]
    D & E & F & G & H --> I[Linear regression]
    I --> J[Estimated effort]
```

1. **Feature selection.** Each candidate solution is a set of columns, scored by the cross-validated
   error of a gradient-boosting model. Better sets are combined and mutated over up to 50 generations.
2. **Base models.** Five regressors are trained with the hyperparameters tuned in the original project.
3. **Stacking.** A linear regression learns how to combine their 5-fold out-of-fold predictions.

| Path | What it does |
|---|---|
| `effort/genetic.py` | The genetic algorithm |
| `effort/models.py` | Base models, stacking and metrics |
| `effort/config.py` | Features and hyperparameters for each dataset |
| `train.py`, `select_features.py`, `robustness.py` | Command-line scripts |
| `app.py`, `templates/`, `static/` | The web app |
| `data/`, `results/` | Datasets with their sources, and saved results |

## Results

Stacking model, 70/30 split with `random_state=1`:

| Dataset | R², rebuild | R², 2022 report | RMSE, rebuild | MAE, rebuild |
|---|---|---|---|---|
| China | 0.960 | 0.956 | 1,074 person-hours | 704 person-hours |
| Cocomo81 | 0.942 | 0.94 | 206 person-months | 145 person-months |
| Maxwell | 0.492 | 0.886 | 3,341 person-hours | 2,491 person-hours |
| Desharnais | 0.574 | 0.702 | 2,579 person-hours | 2,016 person-hours |

China and Cocomo81 closely match the report. Maxwell and Desharnais score lower. The report only
includes source code for Cocomo81, so the exact setup for the other datasets is unknown.

![China results](results/china.png)

Scores for every model, and plots for the other datasets, are in [`results/`](results).

### How reliable are these scores?

The datasets are small, so a single split can be lucky or unlucky. This table shows the median R² over
20 random splits (`python robustness.py`):

| Dataset | Stacking | Best single model |
|---|---|---|
| China | 0.84 | 0.89 (XGBoost) |
| China without `NPDR_AFP` | 0.47 | 0.43 (KNN) |
| Cocomo81 | 0.83 | 0.86 (elastic net and linear regression) |
| Maxwell | 0.50 | 0.68 (XGBoost) |
| Desharnais | 0.51 | 0.61 (linear regression) |

- **Stacking does not win consistently.** It has the best median only for China without `NPDR_AFP`.
- **The China score is inflated.** `NPDR_AFP` is normalised effort divided by size, so size × `NPDR_AFP`
  nearly gives the answer. It would not be known before a project starts.
- **Length and duration are also known only afterwards**, so treat the Maxwell and Desharnais models the
  same way unless you have a planned schedule.

### Differences from the 2022 project

- The genetic algorithm is written from scratch instead of using the `sklearn-genetic` package, and it
  only sees the training rows.
- The models use the features listed in the report, so the web app asks for the same inputs. The rebuilt
  algorithm keeps somewhat different sets, saved in `results/ga_features.json`.
- The Maxwell form leaves out "Time", which was in the old app but not in the report's feature table.
- The hyperparameters come from the report and were not tuned again.

## Original 2022 project team

P. Praveen Kumar, P. Sai Tarun, K. Vijay Kumar (Vijay Kumar Kotta), K. S. Swapanthi, K. Sai Ram and P. Satya Swaroopa,
guided by Mr. B. Kiran Kumar, Department of CSE, GMRIT.
