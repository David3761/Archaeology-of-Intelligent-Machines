"""Deseneaza graficele din raport. Se ruleaza din folderul proiectului: python report/make_figures.py"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_FOLDER = Path(__file__).parent.parent
FIGURES_FOLDER = PROJECT_FOLDER / "report" / "figures"
sys.path.append(str(PROJECT_FOLDER / "src"))
from economy import CHECK_YEARS, TRAIN_YEARS, build_inputs, get_deviations, load_table
from gmdh import GMDH

BLUE = "#257de0"
BLACK = "#191919"
GREY = "#8a8a8a"
LIGHT_GREY = "#c2c2c2"


def draw_layer(axis, x, kept_count):
    """Deseneaza un strat: unitatile pastrate cu albastru, cele eliminate goale."""
    for position in range(6):
        is_kept = position < kept_count
        color = BLUE if is_kept else "white"
        edge = BLUE if is_kept else LIGHT_GREY
        axis.plot(x, 5 - position, "o", markersize=11, color=color, markeredgecolor=edge, markeredgewidth=1.2)


def draw_connections(axis, x_from, x_to, kept_count):
    """Uneste fiecare unitate cu cele doua intrari ale ei."""
    pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    for position, pair in enumerate(pairs):
        color = BLUE if position < kept_count else LIGHT_GREY
        for source in pair:
            axis.plot([x_from + 0.1, x_to - 0.1], [5 - source, 5 - position], color=color, linewidth=0.7, zorder=0)


def draw_network():
    figure, axis = plt.subplots(figsize=(6.3, 2))

    for position, name in enumerate(["x1", "x2", "x3", "x4", "...", "x14"]):
        axis.text(0, 5 - position, name, ha="center", va="center", color=BLACK)

    draw_connections(axis, 0.05, 1.5, kept_count=4)
    draw_layer(axis, 1.5, kept_count=4)
    draw_connections(axis, 1.5, 3, kept_count=4)
    draw_layer(axis, 3, kept_count=4)
    draw_connections(axis, 3, 4.5, kept_count=1)
    draw_layer(axis, 4.5, kept_count=1)

    axis.annotate("prediction", xy=(4.62, 5), xytext=(5.1, 5), color=BLACK, va="center",
                  arrowprops={"arrowstyle": "<-", "color": BLUE})

    titles = ["14 inputs", "Layer 1", "Layer 2", "Layer 3"]
    notes = ["", "91 units, 14 kept", "91 units, 14 kept", "the best unit"]
    for position in range(4):
        x = position * 1.5
        axis.text(x, 6.6, titles[position], ha="center", weight="bold", color=BLACK)
        axis.text(x, 5.85, notes[position], ha="center", fontsize=7, color=GREY)

    axis.set_xlim(-0.4, 5.9)
    axis.set_ylim(-0.5, 7.2)
    axis.axis("off")
    figure.savefig(FIGURES_FOLDER / "network.pdf")


def draw_rebuilt_network():
    deviations = get_deviations(load_table())
    phi1 = deviations["Phi1"]
    inputs = build_inputs(deviations).loc[1956:1968].fillna(0)

    network = GMDH(width=14, max_layers=3)
    network.fit(inputs.loc[TRAIN_YEARS], phi1.loc[TRAIN_YEARS], inputs.loc[CHECK_YEARS], phi1.loc[CHECK_YEARS])

    figure, axis = plt.subplots(figsize=(3.1, 2))
    axis.plot(inputs.index, network.predict(inputs) * 100, color=BLUE, linewidth=1.5, label="Network")
    axis.plot(inputs.index, phi1.loc[1956:1968] * 100, "o", color=BLACK, markersize=4, label="Real value")
    axis.set_ylabel("Φ1, % from its trend")
    axis.set_xticks(range(1956, 1969, 3))
    axis.legend(loc="lower right")
    figure.savefig(FIGURES_FOLDER / "rebuilt.pdf")


def draw_small_data_curve():
    curve = pd.read_csv(PROJECT_FOLDER / "results" / "small_data_curve.csv")
    medians = curve.groupby(["n_rows", "model"])["rmse"].median().unstack()

    styles = {
        "Cubic + ridge": (GREY, "s"),
        "GMDH": (BLUE, "o"),
        "Linear regression": (GREY, "^"),
        "Neural network": (BLACK, "D"),
    }

    figure, axis = plt.subplots(figsize=(3.1, 2.2))
    for model, (color, marker) in styles.items():
        axis.plot(medians.index, medians[model], marker=marker, color=color, linewidth=1.5, markersize=4, label=model)

    axis.set_xscale("log")
    axis.set_xticks(medians.index, medians.index)
    axis.minorticks_off()
    axis.set_xlabel("Training rows")
    axis.set_ylabel("Median RMSE (MPa)")
    axis.legend(loc="upper right")
    figure.savefig(FIGURES_FOLDER / "small_data.pdf")


plt.style.use(PROJECT_FOLDER / "src" / "plots.mplstyle")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7})
FIGURES_FOLDER.mkdir(exist_ok=True)

draw_network()
draw_rebuilt_network()
draw_small_data_curve()
