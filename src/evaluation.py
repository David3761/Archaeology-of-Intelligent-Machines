"""Evaluation of the four models on the concrete data.

One set of splits is created once and used for every model:
GroupShuffleSplit, 30 splits, 20% test, grouped by mix (column `mix_id`).

Method 1 (accuracy):  mean and spread of RMSE and R2, plus training time.
Method 2 (small data): train on 20, 80, 320, 700 rows, several times each,
                       and plot the median error against the number of rows.

Run from the project root:
    python src/evaluation.py            # full run
    python src/evaluation.py --quick    # 5 splits, 3 repeats, for a fast check
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

try:
    from src.models import FEATURES, TARGET, make_models
except ImportError:
    from models import FEATURES, TARGET, make_models

DATA_PATH = "data/concrete_clean.csv"
RESULTS_DIR = "results"
N_SPLITS = 30
TEST_SIZE = 0.2
SEED = 0
SIZES = [20, 80, 320, 700]
N_REPEATS = 10


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    X = df[FEATURES].to_numpy()
    y = df[TARGET].to_numpy()
    groups = df["mix_id"].to_numpy()
    return X, y, groups


def make_splits(X, y, groups, n_splits=N_SPLITS, test_size=TEST_SIZE, seed=SEED):
    """The single set of splits used for every model. No mix is in both sides."""
    splitter = GroupShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    splits = list(splitter.split(X, y, groups))
    for train_idx, test_idx in splits:
        assert not set(groups[train_idx]) & set(groups[test_idx]), "mix in both train and test!"
    return splits


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def accuracy_table(X, y, groups, splits):
    """Method 1: RMSE, R2 and training time for each model on each split."""
    rows = []
    for split_id, (train_idx, test_idx) in enumerate(splits):
        for name, model in make_models().items():
            start = time.perf_counter()
            model.fit(X[train_idx], y[train_idx], groups=groups[train_idx])
            fit_time = time.perf_counter() - start
            pred = model.predict(X[test_idx])
            rows.append({"split": split_id, "model": name,
                         "rmse": rmse(y[test_idx], pred),
                         "r2": r2_score(y[test_idx], pred),
                         "train_time_s": fit_time})
        print(f"  split {split_id + 1}/{len(splits)} done")
    return pd.DataFrame(rows)


def summarize(results):
    order = list(make_models().keys())
    g = results.groupby("model")
    table = pd.DataFrame({
        "RMSE mean": g["rmse"].mean(),
        "RMSE std": g["rmse"].std(),
        "R2 mean": g["r2"].mean(),
        "R2 std": g["r2"].std(),
        "Train time mean (s)": g["train_time_s"].mean(),
    }).loc[order]
    return table.round(3)


def small_data_curve(X, y, groups, splits, sizes=SIZES, n_repeats=N_REPEATS):
    """Method 2: error against number of training rows.

    For each repeat we take one of the splits (its test rows stay the same for
    all sizes), draw `size` rows at random from its training rows, train, and
    measure RMSE on the split's test rows.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(n_repeats):
        train_idx, test_idx = splits[rep % len(splits)]
        for size in sizes:
            if size > len(train_idx):
                continue
            sub = rng.choice(train_idx, size=size, replace=False)
            for name, model in make_models().items():
                model.fit(X[sub], y[sub], groups=groups[sub])
                pred = model.predict(X[test_idx])
                rows.append({"repeat": rep, "n_rows": size, "model": name,
                             "rmse": rmse(y[test_idx], pred)})
        print(f"  repeat {rep + 1}/{n_repeats} done")
    return pd.DataFrame(rows)


def plot_curve(curve, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    med = curve.groupby(["model", "n_rows"])["rmse"].median().unstack(0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in med.columns:
        ax.plot(med.index, med[name], marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xticks(med.index)
    ax.set_xticklabels([str(s) for s in med.index])
    ax.minorticks_off()
    ax.set_xlabel("number of training rows")
    ax.set_ylabel("median RMSE on test rows (MPa)")
    ax.set_title("Error against training set size")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main(quick=False):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    warnings.filterwarnings("ignore")
    X, y, groups = load_data()
    n_splits = 5 if quick else N_SPLITS
    n_repeats = 3 if quick else N_REPEATS
    splits = make_splits(X, y, groups, n_splits=n_splits)
    print(f"{len(y)} rows, {len(np.unique(groups))} mixes, {len(splits)} splits")

    print("Method 1: accuracy")
    results = accuracy_table(X, y, groups, splits)
    results.to_csv(os.path.join(RESULTS_DIR, "accuracy_all_splits.csv"), index=False)
    table = summarize(results)
    table.to_csv(os.path.join(RESULTS_DIR, "accuracy_table.csv"))
    print(table.to_string())

    print("Method 2: small-data curve")
    curve = small_data_curve(X, y, groups, splits, n_repeats=n_repeats)
    curve.to_csv(os.path.join(RESULTS_DIR, "small_data_curve.csv"), index=False)
    plot_curve(curve, os.path.join(RESULTS_DIR, "small_data_curve.png"))
    print(curve.groupby(["model", "n_rows"])["rmse"].median().unstack(0).round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
