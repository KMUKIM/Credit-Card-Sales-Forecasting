"""Reconstruct the slide deck's experiments on chronological three-month windows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error


BASE = [
    "forecast_month", "history_months", "active_months", "total_sales",
    "total_transactions", "total_open_days", "sales_per_transaction",
    "sales_per_open_day", "transactions_per_open_day", "sales_mean_6", "sales_mean_12",
]
SHORT = ["sales_current", "sales_previous", "sales_growth", "sales_mean_3", "sales_std_3"]
LONG = ["sales_std_12", "sales_mean_previous_6", "sales_same_quarter_last_year"]
SEED = 777
HORIZON = 3


def make_panel(source, stores):
    daily_chunks = []
    columns = ["store_id", "transacted_date", "amount"]
    for chunk in pd.read_csv(source, usecols=columns, chunksize=500_000):
        daily_chunks.append(
            chunk.groupby(["store_id", "transacted_date"])["amount"].agg(["sum", "size"])
        )
    daily = pd.concat(daily_chunks).groupby(level=[0, 1]).sum().reset_index()
    daily["month"] = pd.PeriodIndex(daily["transacted_date"], freq="M")
    monthly = daily.groupby(["store_id", "month"]).agg(
        sales=("sum", "sum"), transactions=("size", "sum"), open_days=("size", "size")
    )
    months = pd.period_range(daily["month"].min(), daily["month"].max(), freq="M")
    full_index = pd.MultiIndex.from_product([stores, months], names=["store_id", "month"])
    return monthly.reindex(full_index, fill_value=0).reset_index()


def make_features(panel):
    data = panel.copy()
    by_store = data.groupby("store_id", sort=False)
    sales = by_store["sales"]
    data["forecast_month"] = data["month"].dt.month.mod(12) + 1
    data["history_months"] = by_store.cumcount() + 1
    data["active_months"] = data["open_days"].gt(0).groupby(data["store_id"]).cumsum()
    for c in ("sales", "transactions", "open_days"):
        data[f"total_{c}"] = by_store[c].cumsum()
    for name, numerator, denominator in [
        ("sales_per_transaction", "total_sales", "total_transactions"),
        ("sales_per_open_day", "total_sales", "total_open_days"),
        ("transactions_per_open_day", "total_transactions", "total_open_days"),
    ]:
        data[name] = data[numerator] / data[denominator].where(data[denominator].ne(0))

    data["sales_current"] = data["sales"]
    data["sales_previous"] = sales.shift(1)
    data["sales_growth"] = data["sales_current"] - data["sales_previous"]
    for window in (3, 6, 12):
        data[f"sales_mean_{window}"] = sales.transform(
            lambda history: history.rolling(window, min_periods=1).mean()
        )
    for window in (3, 12):
        data[f"sales_std_{window}"] = sales.transform(
            lambda history: history.rolling(window, min_periods=2).std()
        )
    data["sales_mean_previous_6"] = sales.transform(
        lambda history: history.shift(6).rolling(6, min_periods=1).mean()
    )
    data["sales_same_quarter_last_year"] = sales.transform(
        lambda history: history.shift(9).rolling(3, min_periods=3).sum()
    )
    data["target"] = sum(sales.shift(-step) for step in range(1, HORIZON + 1))
    data[BASE + SHORT + LONG] = data[BASE + SHORT + LONG].fillna(0)
    return data


def split(data, origin):
    eligible = data[data["target"].notna()]
    train = eligible[eligible["month"] <= origin - HORIZON]
    validate = eligible[eligible["month"] == origin]
    if train.empty or validate.empty:
        raise ValueError(f"Insufficient observations for forecast origin {origin}")
    return train, validate


def forest(args, **params):
    return RandomForestRegressor(
        n_estimators=args.trees, random_state=SEED, n_jobs=args.jobs, **params
    )


def predict(model, columns, train, validate):
    model.fit(train[columns], train["target"])
    return model.predict(validate[columns])


def tune(data, origin, args):
    inner_train, inner_valid = split(data, origin - HORIZON)

    def score(params):
        predicted = predict(forest(args, **params), BASE, inner_train, inner_valid)
        return mean_absolute_error(inner_valid["target"], predicted)

    candidates = [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth in (12, 24, None)
        for leaf in (2, 6)
    ]
    best = min(((score(params), params) for params in candidates), key=lambda candidate: candidate[0])
    if args.optuna_trials:
        import optuna

        def objective(trial):
            return score({
                "max_depth": trial.suggest_int("max_depth", 8, 32),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
                "max_features": trial.suggest_float("max_features", 0.5, 1.0),
            })

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=args.optuna_trials)
        if study.best_value < best[0]:
            best = (study.best_value, study.best_params)
    return best[1]


def compare(data, origin, args):
    train, validate = split(data, origin)
    base = predict(forest(args), BASE, train, validate)
    boosted = predict(HistGradientBoostingRegressor(random_state=SEED), BASE, train, validate)
    candidates = BASE + SHORT + LONG
    full_forest = forest(args)
    full = predict(full_forest, candidates, train, validate)
    ranking = np.argsort(-full_forest.feature_importances_, kind="stable")
    selected = [candidates[i] for i in ranking[:len(BASE)]]
    settings = tune(data, origin, args)
    predictions = {
        "baseline": base,
        "A_boosting": boosted,
        "A_ensemble": (base + boosted) / 2,
        "B_all_features": full,
        "B_importance_selection": predict(forest(args), selected, train, validate),
        "C_short_term": predict(forest(args), BASE + SHORT, train, validate),
        "D_long_term": predict(forest(args), BASE + LONG, train, validate),
        "E_tuned_forest": predict(forest(args, **settings), BASE, train, validate),
    }
    return [
        {
            "forecast_start": str(origin + 1),
            "forecast_end": str(origin + HORIZON),
            "experiment": name,
            "store_count": len(validate),
            "mae": mean_absolute_error(validate["target"], values),
            "settings": str(settings) if name == "E_tuned_forest" else "",
        }
        for name, values in predictions.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("funda_train.csv"))
    parser.add_argument("--stores", type=Path, default=Path("data/submission_template.csv"))
    parser.add_argument("--output", type=Path, default=Path("predictions/experiment_mae.csv"))
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--optuna-trials", type=int, default=10)
    args = parser.parse_args()
    stores = pd.read_csv(args.stores, usecols=["store_id"])["store_id"].unique()
    data = make_features(make_panel(args.train, stores))
    windows = pd.PeriodIndex(["2018-08", "2018-11"], freq="M")
    rows = [row for origin in windows for row in compare(data, origin, args)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} validation results to {args.output}")


if __name__ == "__main__":
    main()
