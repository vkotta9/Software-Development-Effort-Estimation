# Datasets

| File | Projects | Effort unit | Original PROMISE file |
|---|---|---|---|
| `china.csv` | 499 | person-hours | `chinaOriginal.arff` |
| `cocomo81.csv` | 60 | person-months | `cocomonasa_v1.arff` |
| `maxwell.csv` | 62 | person-hours | `maxwell.arff` |
| `desharnais.csv` | 81 | person-hours | `desharnais_1_1.arff` |

The files came from two public mirrors of the PROMISE Software Engineering Repository:
[danrodgar/DASE](https://github.com/danrodgar/DASE) and
[Derek-Jones/Software-estimation-datasets](https://github.com/Derek-Jones/Software-estimation-datasets) (Maxwell).
`scripts/prepare_data.py` turns them into these CSVs.

- **Cocomo81** is the name used in the project report. The data is the 60-project NASA set
  (`cocomonasa_v1`), not Boehm's original 63 projects. Its ratings, such as "High", are stored as the
  standard COCOMO-81 effort multipliers.
- **Desharnais** has four projects where missing experience values are recorded as `-1`. They are kept,
  because the report used all 81 projects.
