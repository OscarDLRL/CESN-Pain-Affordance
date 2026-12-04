"""Figures of the forecast-training study (reads outputs/final/forecast_training/{summary,ae_ceiling}.csv).

    python -m CLEAVER_OPTIMIZED.forecast_training.figures
-> outputs/final/forecast_training/fig_images.png   image MSE of the generated frames vs k (main figure)
   outputs/final/forecast_training/fig_context.png  task accuracy, goal error, latent NRMSE vs k
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from CLEAVER_OPTIMIZED.forecast_training.run import OUT  # noqa: E402

SETS = {"test": "Held-out grid positions", "offgrid": "Off-grid positions"}
METHODS = [("tf", "Teacher forcing (deployed)", "#8a8a8a"),
           ("tf_noise", "Teacher forcing + feedback noise", "#f47230"),
           ("closed_loop", "Closed-loop refit", "#257de0")]
INK, GRID = "#2b2b2b", "#e4e4e4"


def read(name):
    with open(OUT / name) as f:
        return [{k: (v if k in ("method", "set") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def style(ax, title, ylabel):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel("observed prefix k (% of episode)", color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)


def series(summ, method, st, key):
    rr = sorted([r for r in summ if r["method"] == method and r["set"] == st], key=lambda r: r["pct"])
    return [r["pct"] for r in rr], [r[key] for r in rr], [r.get(key + "_sd", 0) for r in rr]


def legend_below(fig, ax, ncol=3):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, fontsize=8)


def main():
    summ, ceil = read("summary.csv"), read("ae_ceiling.csv")
    # main figure: image accuracy of the generated frames
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (st, title) in zip(axes, SETS.items()):
        for m, lab, col in METHODS:
            x, y, sd = series(summ, m, st, "img_mse_inferred")
            ax.errorbar(x, y, yerr=sd, color=col, lw=2, marker="o", ms=5, capsize=2, label=f"{lab}, inferred context")
            x, y, _ = series(summ, m, st, "img_mse_true")
            ax.plot(x, y, "--", color=col, lw=1.2, alpha=0.8, label=f"{lab}, true context")
        cc = sorted([r for r in ceil if r["set"] == st], key=lambda r: r["pct"])
        ax.plot([r["pct"] for r in cc], [r["img_mse_ae_ceiling"] for r in cc], ":", color=INK, lw=1.5,
                label="autoencoder ceiling (true latents decoded)")
        style(ax, title, "image MSE x1000 of generated frames" if ax is axes[0] else "")
    legend_below(fig, axes[0], ncol=3)
    fig.suptitle("Generated images after context inversion (task + goal XY inferred; mean +- sd of 5 seeds; lower is better)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(OUT / "fig_images.png", dpi=160)
    plt.close(fig)
    # context + latent
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    panels = [("task_acc", "Task accuracy (%)", "%"), ("goal_err_mm", "Goal XY error (mm)", "mm"),
              ("nrmse_inferred", "Latent NRMSE of generated part", "NRMSE")]
    for ax, (key, title, yl) in zip(axes, panels):
        for m, lab, col in METHODS:
            for st, ls in (("test", "-"), ("offgrid", "--")):
                x, y, _ = series(summ, m, st, key)
                ax.plot(x, y, ls, color=col, lw=2, marker="o", ms=4, label=f"{lab}, {SETS[st].lower()}")
        style(ax, title, yl)
    axes[0].set_ylim(0, 105)
    legend_below(fig, axes[0], ncol=3)
    fig.suptitle("Context inversion and latent forecast (mean of 5 seeds)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(OUT / "fig_context.png", dpi=160)
    plt.close(fig)
    print("->", OUT)


if __name__ == "__main__":
    main()
