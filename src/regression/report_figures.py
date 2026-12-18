"""Architecture diagrams for the regression report (boxes and arrows, no data).

Run: python -m src.regression.report_figures
Writes reports/figures/regression/diagram_*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.regression.plots import BLUE, ORANGE, TEXT, TEXT_2

OUT = Path("reports/figures/regression")
GREEN, GRAY, RED = "#00b894", "#8a8a8a", "#d63031"


def box(ax, x, y, w, h, title, body="", color=BLUE):
    """Rounded box: bold title, then up to two short lines of body text."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                fc=color + "1a", ec=color, lw=1.6))
    ty = y + h / 2 + (0.13 if body else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=10, fontweight="bold", color=TEXT)
    if body:
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center", fontsize=8.5,
                color=TEXT_2, linespacing=1.3)


def arrow(ax, start, end, color=TEXT_2, style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=14, lw=1.4,
                                 color=color, shrinkA=2, shrinkB=2))


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    ax.text(w / 2, h - 0.3, title, ha="center", va="center", fontsize=12, fontweight="bold", color=TEXT)
    return fig, ax


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def pipeline(path):
    """1. From the shared inputs to the saved final model."""
    fig, ax = canvas(11, 4.6, "Regression pipeline (ADR)")
    w, h, y = 2.0, 1.0, 2.6
    steps = [("Given inputs", "shared split, 27\nfeatures, preprocessor", GRAY),
             ("ADR > 0 filter", "train 46,867\nval 15,601 · test 15,623", BLUE),
             ("Tune 5 models", "random search,\n5-fold CV on train", BLUE),
             ("Compare + freeze", "1-SE rule on CV RMSE\n→ XGBoost", ORANGE),
             ("Final model", "refit train + val,\nscore test", RED)]
    xs = [0.1 + i * 2.2 for i in range(len(steps))]
    for x, (t, b, c) in zip(xs, steps):
        box(ax, x, y, w, h, t, b, c)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    # side checks that informed the decisions but did not pick the model
    box(ax, 3.0, 0.5, 5.0, 0.95, "Checks (train / val only)",
        "year ablation · strict features · temporal 2017 · overlap · PCA", GREEN)
    arrow(ax, (xs[2] + w / 2, y), (5.5, 1.45), GREEN)
    arrow(ax, (6.0, 1.45), (xs[3] + w / 2, y), GREEN)
    return save(fig, path)


def data_use(path):
    """2. Which split each step is allowed to see."""
    fig, ax = canvas(11, 4.4, "Which data each step uses")
    cols = [("Train (60%)", "46,867 rows", BLUE,
             ["tuning (5-fold CV)", "model selection (CV only)", "ablations + temporal test"]),
            ("Validation (20%)", "15,601 rows", ORANGE,
             ["comparison check", "interpretation charts", "overlap diagnostic"]),
            ("Test (20%)", "15,623 rows", RED,
             ["final score of the", "frozen models", "(after selection)"])]
    w = 3.2
    for i, (t, n, c, items) in enumerate(cols):
        x = 0.3 + i * 3.6
        box(ax, x, 2.75, w, 0.9, t, n, c)
        ax.add_patch(FancyBboxPatch((x, 0.35), w, 2.1, boxstyle="round,pad=0.02,rounding_size=0.04",
                                    fc="white", ec=c, lw=1.2, ls="--"))
        for j, item in enumerate(items):
            ax.text(x + w / 2, 2.05 - j * 0.55, item, ha="center", va="center", fontsize=9.5, color=TEXT)
        arrow(ax, (x + w / 2, 2.75), (x + w / 2, 2.47), c)
    ax.text(5.5, 0.05, "Preprocessing is fitted inside each CV fold; same-booking twins never cross splits.",
            ha="center", fontsize=8.5, color=TEXT_2, style="italic")
    return save(fig, path)


def boosting(path):
    """3. How XGBoost adds trees that fix the previous error."""
    fig, ax = canvas(11, 3.6, "XGBoost: each new tree fixes the remaining error")
    w, h, y = 1.9, 1.05, 1.5
    steps = [("Start", "ŷ = average ADR", GRAY),
             ("Tree 1", "learns error\ny − ŷ", BLUE),
             ("Tree 2", "learns what is\nstill wrong", BLUE),
             ("Tree T", "T = 1,172 trees\nsmall fixes", BLUE),
             ("Prediction", "ŷ = start + η·(sum\nof all trees)", ORANGE)]
    xs = [0.2 + i * 2.2 for i in range(len(steps))]
    for x, (t, b, c) in zip(xs, steps):
        box(ax, x, y, w, h, t, b, c)
    for k, (a, b) in enumerate(zip(xs, xs[1:])):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2), style="-|>" if k != 2 else "-")
    ax.text((xs[2] + w + xs[3]) / 2, y + h / 2 + 0.15, "...", ha="center", fontsize=14, color=TEXT_2)
    ax.text(5.5, 0.75, "η = 0.117 (learning rate) shrinks each tree's fix · depth ≤ 6 · "
                       "L1 / L2 penalties keep leaf values small", ha="center", fontsize=9, color=TEXT_2)
    return save(fig, path)


def run(out=OUT):
    return [pipeline(out / "diagram_1_pipeline.png"),
            data_use(out / "diagram_2_data_use.png"),
            boosting(out / "diagram_3_boosting.png")]


if __name__ == "__main__":
    for p in run():
        print("saved", p)
