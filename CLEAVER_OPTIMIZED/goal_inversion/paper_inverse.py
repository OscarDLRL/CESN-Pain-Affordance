"""Paper figures with the INFERRED context (joint grid inversion of outcome and goal, deployed teacher-forced
CESN fitted on train, seed 42). Inferred (label, goal) are read from <arch>/grid_k<k>/ (grid_k.py).
Forecast and examples read every frame of the prefix (k = 1); panels (a, b) also show k = 5 (stop rule).

    python -m CLEAVER_OPTIMIZED.goal_inversion.paper_inverse --dest DIR
-> DIR/08_inversion_vs_prefix.png   outcome accuracy, goal error and image MSE of the generated frames vs the
                                    observed share of the episode (held-out grid, off-grid)
   DIR/09_inverse_examples.png      representative held-out pair: real vs generated frames after 30 %
   outputs/final/goal_inversion/A1_static/grid/image_mse.csv
"""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from CLEAVER_OPTIMIZED import config as cfg  # noqa: E402
from CLEAVER_OPTIMIZED import data as D  # noqa: E402
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint  # noqa: E402
from CLEAVER_OPTIMIZED.cesn import model as cesn  # noqa: E402
from CLEAVER_OPTIMIZED.forecast_training.figures import GRID, INK  # noqa: E402
from CLEAVER_OPTIMIZED.forecast_training.paper_figures import CROP, font  # noqa: E402
from CLEAVER_OPTIMIZED.forecast_training.run import Images  # noqa: E402
from CLEAVER_OPTIMIZED.goal_inversion import common as C  # noqa: E402

SRC = C.OUT / "A1_static" / "grid_k1"
IMG_NS = (23, 45, 67, 111, 155)
EX_N = 67
EX_STEPS = (67, 100, 130, 170, 221)
COL = {"test": "#257de0", "offgrid": "#f47230"}
NAME = {"test": "Held-out grid", "offgrid": "Off-grid"}


SEEDS = (42, 1, 2, 3, 4)


def per_episode(seed):
    out = {}
    with open(SRC / f"seed{seed}" / "per_episode.csv") as f:
        for r in csv.DictReader(f):
            out[r["set"], int(r["n"]), r["key"]] = r
    return out


def estimates(pe, name, n, keys):
    rr = [pe[name, n, k] for k in keys]
    return (np.array([int(r["label_hat"]) for r in rr]),
            np.array([[float(r["goal_x"]), float(r["goal_y"])] for r in rr]),
            np.array([float(r["err_mm"]) for r in rr]))


def summary(k):
    s = {}
    with open(C.OUT / "A1_static" / f"grid_k{k}" / "summary_mean.csv") as f:
        for r in csv.DictReader(f):
            s[r["set"], int(r["n"])] = (float(r["acc"]), float(r["goal_err_mm"]))
    return s


def plot_inversion(dest):
    """Single-column figure: rows = outcome accuracy, goal error, image MSE; columns = held-out grid, off-grid."""
    with open(SRC / "image_mse.csv") as f:
        img = [{k: (v if k == "set" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    summ = {k: summary(k) for k in (1, 5)}
    kcol = {1: "#257de0", 5: "#f47230"}
    plt.rcParams.update({"font.size": 6})
    fig, axes = plt.subplots(3, 2, figsize=(3.45, 3.3), sharex=True, sharey="row")
    for j, st in enumerate(("test", "offgrid")):
        for k, ls, mk in ((1, "-", "o"), (5, "--", "s")):
            ns = sorted(n for (s_, n) in summ[k] if s_ == st)
            x = [100 * n / cfg.SEQ_LEN for n in ns]
            lab = "every frame ($k=1$)" if k == 1 else "every 5th frame ($k=5$)"
            axes[0, j].plot(x, [summ[k][st, n][0] for n in ns], ls, marker=mk, color=kcol[k], ms=2, lw=1, label=lab)
            axes[1, j].plot(x, [summ[k][st, n][1] for n in ns], ls, marker=mk, color=kcol[k], ms=2, lw=1, label=lab)
        rr = sorted([r for r in img if r["set"] == st], key=lambda r: r["n"])
        xi = [100 * r["n"] / cfg.SEQ_LEN for r in rr]
        axes[2, j].plot(xi, [r["img_mse_inferred"] for r in rr], "-o", color=kcol[1], ms=2, lw=1)
        axes[2, j].plot(xi, [r["img_mse_ae_ceiling"] for r in rr], ":", color=INK, lw=1, label="AE ceiling")
        axes[0, j].set_title(NAME[st], fontsize=7, color=INK)
        axes[2, j].set_xlabel("observed share of episode (%)", fontsize=6, color=INK)
    for i, yl in enumerate(("outcome acc. (%)", "goal error (mm)", "image MSE $\\times10^3$")):
        axes[i, 0].set_ylabel(yl, fontsize=6, color=INK)
    for ax in axes.flat:
        ax.axvline(100 * EX_N / cfg.SEQ_LEN, color="#9a9a9a", ls="--", lw=0.6)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=5.5, colors=INK, length=2)
        ax.set_xlim(0, 72)
    axes[0, 0].set_ylim(40, 104)
    axes[1, 0].set_ylim(0, 100)
    axes[2, 0].set_ylim(0, 8)
    h, l = axes[1, 0].get_legend_handles_labels()
    h2, l2 = axes[2, 0].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="lower center", ncol=3, frameon=False, fontsize=5.5, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1), pad=0.2, h_pad=0.3, w_pad=0.4)
    fig.savefig(dest / "08_inversion_vs_prefix.png", dpi=300)
    plt.close(fig)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    if a.figure_only:
        plot_inversion(a.dest)
        return
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, _, space = C.load(dev)
    info, _, _ = cesn.normalize(sets, dev)
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    ae.eval()

    def predict(model, d, lab, goal_m, n):
        g = space.to_n(goal_m)
        g = g.float() if torch.is_tensor(g) else torch.as_tensor(g, device=dev, dtype=torch.float32)
        c = model.context(torch.as_tensor(lab, device=dev), d["static_n"], g)
        return model.predict(c, cfg.SEQ_LEN, d["yn"][:, :n], 1)

    # ---- image MSE of the generated frames vs prefix
    rows, imgs, ceil = [], {}, {}
    for name, path in (("test", cfg.RGB), ("offgrid", cfg.OFFGRID)):
        imgs[name] = Images(ae, sets[name], path, info, dev)
        for n in IMG_NS:
            ceil[name, n] = imgs[name].mse(sets[name]["yn"], n)
    for seed in SEEDS:
        model = C.build("A1_static", dev, seed)
        model.fit(sets["train"], cfg.RIDGE)
        pe = per_episode(seed)
        for name in ("test", "offgrid"):
            d = sets[name]
            for n in IMG_NS:
                lab, goal_m, _ = estimates(pe, name, n, d["keys"])
                rows.append(dict(seed=seed, set=name, n=n,
                                 img_mse_inferred=imgs[name].mse(predict(model, d, lab, goal_m, n), n),
                                 img_mse_ae_ceiling=ceil[name, n]))
                print(rows[-1], flush=True)
    cesn.csv_write(SRC / "image_mse_seeds.csv", rows)
    from CLEAVER_OPTIMIZED.goal_inversion.grid_k import mean_rows
    cesn.csv_write(SRC / "image_mse.csv", mean_rows(rows, ("img_mse_inferred", "img_mse_ae_ceiling"), ("set", "n")))

    plot_inversion(a.dest)

    # ---- representative example: test pair whose two goal errors at EX_N are closest to the set mean
    model = C.build("A1_static", dev, cfg.SEED)  # example: seed 42
    model.fit(sets["train"], cfg.RIDGE)
    pe = per_episode(cfg.SEED)
    te = sets["test"]
    lab_all, goal_all, err_all = estimates(pe, "test", EX_N, te["keys"])
    target = err_all.mean()
    best, pair = None, None
    for p in sorted(set(te["pair"])):
        idx = [int(np.flatnonzero((te["pair"] == p) & (te["label"] == lb))[0]) for lb in (0, 1)]
        if not all(lab_all[i] == te["label"][i] for i in idx):
            continue
        score = abs(err_all[idx].mean() - target) + 0.5 * abs(err_all[idx[0]] - err_all[idx[1]])
        if best is None or score < best:
            best, pair = score, (p, idx)
    p, idx = pair
    tt = torch.as_tensor(idx, device=dev)
    d = {k: (v[tt] if torch.is_tensor(v) else v[idx] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(te["keys"])
             else [v[i] for i in idx] if k == "keys" else v) for k, v in te.items()}
    pred = predict(model, d, lab_all[idx], goal_all[idx], EX_N)
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    names, rows_img = ("SAFE", "PAIN"), []
    with h5py.File(cfg.RGB, "r") as f:
        for j in range(2):
            rgb = f[d["keys"][j]]["rgb"]
            ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
            z = pred[j, list(EX_STEPS)] * float(info["dynamic_scale"]) + zm
            with torch.autocast("cuda", dtype=torch.float16):
                img, _ = ae.decode(ref.expand(len(z), -1, -1, -1), z,
                                   torch.as_tensor(d["static"][j], device=dev)[None].expand(len(z), -1))
            gen = (img.float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            rows_img.append((f"{names[j]}\nreal", [rgb[cfg.REFERENCE_FRAME + t] for t in EX_STEPS], False))
            rows_img.append((f"{names[j]}\ngenerated\ninferred {names[int(lab_all[idx[j]])]}\n"
                             f"goal err {err_all[idx[j]]:.0f} mm", list(gen), True))
    tw, th = 300, 228
    head, lab_w, gap, bw = 34, 200, 6, 5
    W = lab_w + len(EX_STEPS) * (tw + gap)
    H = head + 4 * (th + gap) + gap
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    red, ink = (200, 40, 40), (30, 42, 54)
    for c, t in enumerate(EX_STEPS):
        dr.text((lab_w + c * (tw + gap) + 6, 6), f"t = {t}" + ("  (first generated)" if t == EX_N else ""),
                fill=ink, font=font(22))
    for r, (label, imgs, gen_row) in enumerate(rows_img):
        y = head + r * (th + gap) + (gap if r >= 2 else 0)
        dr.multiline_text((6, y + 20), label, fill=red if gen_row else ink, font=font(21), spacing=4)
        for c, im in enumerate(imgs):
            x = lab_w + c * (tw + gap)
            canvas.paste(Image.fromarray(np.asarray(im)).crop(CROP).resize((tw, th), Image.LANCZOS), (x, y))
            if gen_row:
                dr.rectangle([x, y, x + tw - 1, y + th - 1], outline=red, width=bw)
    canvas.save(a.dest / "09_inverse_examples.png")
    print("example pair", p, "goal err mm", err_all[idx], "set mean", round(float(target), 1), flush=True)


if __name__ == "__main__":
    main()
