"""Paper figures of the forecast-training study (full-width, IEEE two-column).

    python -m CLEAVER_OPTIMIZED.forecast_training.paper_figures [--dest DIR]
-> 06_forecast_results.png   image MSE of generated frames (held-out grid, off-grid) + task accuracy, goal error,
                             latent NRMSE, vs observed prefix k; three readout regimes, 5 seeds
   07_forecast_examples.png  held-out pair: real vs generated frames after observing 30 % (outcome and goal
                             inferred, deployed teacher-forced readout, seed 42)
"""
import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from CLEAVER_OPTIMIZED import config as cfg  # noqa: E402
from CLEAVER_OPTIMIZED import data as D  # noqa: E402
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint  # noqa: E402
from CLEAVER_OPTIMIZED.cesn import model as cesn  # noqa: E402
from CLEAVER_OPTIMIZED.forecast_training import methods as M  # noqa: E402
from CLEAVER_OPTIMIZED.forecast_training import run as R  # noqa: E402
from CLEAVER_OPTIMIZED.forecast_training.figures import INK, METHODS, SETS, read, series, style  # noqa: E402
from CLEAVER_OPTIMIZED.goal_inversion import common as C  # noqa: E402

EX_PAIR, EX_PCT = 36, 30
EX_STEPS = (67, 100, 130, 170, 221)
CROP = (0, 0, 232, 176)  # x0, y0, x1, y1: arm + cleaver region


def results(dest):
    """Inverse results: image MSE of the generated frames with the INFERRED context, per readout regime."""
    summ, ceil = read("summary.csv"), read("ae_ceiling.csv")
    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.0), sharey=True)
    for ax, (st, title) in zip(axes, (("test", "(a) Held-out grid positions"), ("offgrid", "(b) Off-grid positions"))):
        for m, lab, col in METHODS:
            x, y, sd = series(summ, m, st, "img_mse_inferred")
            ax.errorbar(x, y, yerr=sd, color=col, lw=1.4, marker="o", ms=3.5, capsize=1.5, label=lab)
        cc = sorted([r for r in ceil if r["set"] == st], key=lambda r: r["pct"])
        ax.plot([r["pct"] for r in cc], [r["img_mse_ae_ceiling"] for r in cc], ":", color=INK, lw=1.2,
                label="AE ceiling")
        style(ax, title, "image MSE $\\times10^{3}$" if st == "test" else "")
        ax.set_xticks([10, 20, 30, 50, 70])
        ax.title.set_fontsize(8)
        ax.xaxis.label.set_fontsize(7); ax.yaxis.label.set_fontsize(7)
        ax.set_ylim(0, 8.2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1), pad=0.3, w_pad=1.0)
    fig.savefig(dest / "06_forecast_results.png", dpi=300)
    plt.close(fig)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


@torch.no_grad()
def examples(dest):
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, _, space = C.load(dev)
    info, _, _ = cesn.normalize(sets, dev)
    model = M.fit(R.build(cfg.SEED, dev), sets["train"], "tf")
    te = sets["test"]
    idx = [int(np.flatnonzero((te["pair"] == EX_PAIR) & (te["label"] == lab))[0]) for lab in (0, 1)]
    d = {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(te["keys"]) else
             v[torch.as_tensor(idx, device=dev)] if torch.is_tensor(v) else [v[i] for i in idx] if k == "keys" else v)
         for k, v in te.items()}
    n = R.n_of(EX_PCT)
    with torch.enable_grad():
        lab, goal_m, _ = M.infer(model, d, space, n)
    pred = M.forecast(model, d, lab, space.to_n(goal_m), n)
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    ae.eval()
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    px, rows, names = 160, [], ("SAFE", "PAIN")
    with h5py.File(cfg.RGB, "r") as f:
        for j in range(2):
            rgb = f[d["keys"][j]]["rgb"]
            ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
            z = pred[j, list(EX_STEPS)] * float(info["dynamic_scale"]) + zm
            with torch.autocast("cuda", dtype=torch.float16):
                img, _ = ae.decode(ref.expand(len(z), -1, -1, -1), z,
                                   torch.as_tensor(d["static"][j], device=dev)[None].expand(len(z), -1))
            gen = (img.float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
            real = [rgb[cfg.REFERENCE_FRAME + t] for t in EX_STEPS]
            err = np.linalg.norm(goal_m[j] - d["xy"][j]) * 1000
            rows.append((f"{names[j]} real", real))
            rows.append((f"{names[j]} generated (inferred {names[int(lab[j])]}, goal err {err:.0f} mm)", list(gen)))
    tw, th = 300, 228  # tile size (crop aspect)
    head, lab_w, gap, bw = 34, 200, 6, 5
    W = lab_w + len(EX_STEPS) * (tw + gap)
    H = head + 4 * (th + gap) + gap
    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    red, ink = (200, 40, 40), (30, 42, 54)
    for c, t in enumerate(EX_STEPS):
        dr.text((lab_w + c * (tw + gap) + 6, 6), f"t = {t}" + ("  (first generated)" if t == n else ""), fill=ink, font=font(22))
    for r, (title, imgs) in enumerate(rows):
        y = head + r * (th + gap) + (gap if r >= 2 else 0)
        gen_row = "generated" in title
        name = title.split(" ")[0]
        label = f"{name}\nreal" if not gen_row else f"{name}\ngenerated\n" + title[title.index("(") + 1:-1].replace(", ", "\n")
        dr.multiline_text((6, y + 20), label, fill=red if gen_row else ink, font=font(21), spacing=4)
        for c, im in enumerate(imgs):
            x = lab_w + c * (tw + gap)
            tile = Image.fromarray(np.asarray(im)).crop(CROP).resize((tw, th), Image.LANCZOS)
            canvas.paste(tile, (x, y))
            if gen_row:
                dr.rectangle([x, y, x + tw - 1, y + th - 1], outline=red, width=bw)
    canvas.save(dest / "07_forecast_examples.png")
    print("example: inferred", lab, "goal err mm", np.linalg.norm(goal_m - d["xy"], axis=1) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=R.OUT)
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    results(a.dest)
    examples(a.dest)
    print("->", a.dest)


if __name__ == "__main__":
    main()
