# Credit Card Sales Forecasting

This project reviews Donghwan Lee’s second-place Random Forest solution to the DACON Store Credit Card Sales Forecast Contest and explores changes to the model, feature set, and tuning. The task is to forecast each store’s total card sales for March–May 2019. The contest metric is mean absolute error (MAE) across stores after summing the three monthly predictions for each store.

[DACON competition and data](https://dacon.io/competitions/official/140472/data) · [Second-place solution](https://dacon.io/competitions/official/140472/codeshare/420)

## Project details

- **Researcher** · Hyunjoon Kim, Kookmin University
- **Major** · Department of Commerce and Finance
- **Second major** · Department of AI, Big Data & Management
- **Faculty advisor** · **Yoonho Cho**, Professor, Department of AI, Big Data & Management, Kookmin University
- **Project period** · September–December 2025

## Presentation

- **Presentation Materials** · [Google Drive](https://drive.google.com/file/d/15faPctkKtmsI5OWYiTF7WQi1VxBVnTOa/view?usp=sharing) · [English PDF](output/pdf/credit-card-sales-forecasting-en.pdf) · [Korean source PDF](output/pdf/credit-card-sales-forecasting-ko.pdf)

The deck covers monthly aggregation, zero filling, calendar and weather features, store and business aggregates, exploratory analysis, backward feature elimination, and the improvement attempts. The English edition preserves the slide layout, figures, code examples, and reported results. Dataset strings inside the source code and chart images are retained.

## Run the team notebook

Download `funda_train.csv` from the [DACON data page](https://dacon.io/competitions/official/140472/data) and place it in the repository root. This is the roughly 481 MB transaction file. The repository includes the team's holiday and monthly weather tables and a blank submission template in [data/](data/).

```sh
python -m pip install -r requirements.txt
python -m notebook notebooks/dacon-random-forest.ipynb
```

Run all cells. The [team notebook](notebooks/dacon-random-forest.ipynb) fits the 15-feature baseline, selects features by backward elimination, refits a 500-tree Random Forest, and writes `predictions/submission.csv` with columns `store_id` and `amount`. Its historical validation design uses December 2018–February 2019 as the holdout and builds store and group aggregates from the full transaction history before splitting. Those aggregates include holdout-period information.

The presentation reports **738,222 validation MAE** and **775,359 test MAE**, with 11 selected features. The available saved team notebook shows **754,222.43 validation MAE** and 12 features. The published notebook selects **11 features** and scores **751,679.05 validation MAE** when run with pandas 2.2.3 and scikit-learn 1.6.1. It includes compatibility and data-preparation fixes, including parsing the supplied holiday dates and ensuring one forecast row per store and month. The competition test labels are unavailable in the project.

## Run the reconstructed improvement experiments

```sh
python experiments.py
```

The implementation in [experiments.py](experiments.py) reconstructs the five approaches from the final slide because their original run code was unavailable. It fits a direct model of three-month totals and reports September–November 2018 and December 2018–February 2019 validation MAEs in `predictions/experiment_mae.csv`. Each prediction uses history through its forecast origin. Training includes only targets whose full three-month windows end by that origin, and hyperparameter selection uses an earlier validation window.

| Experiment | What the script compares |
| --- | --- |
| A | Gradient boosting and an equal-weight forest/boosting ensemble |
| B | All candidate features and a subset ranked by forest feature importance |
| C | Recent sales, month-over-month changes, and short rolling statistics |
| D | Longer rolling statistics and sales in the corresponding quarter a year earlier |
| E | Random Forest tuning with grid search and Optuna |

For a quick run, use `python experiments.py --trees 10 --optuna-trials 0`.
