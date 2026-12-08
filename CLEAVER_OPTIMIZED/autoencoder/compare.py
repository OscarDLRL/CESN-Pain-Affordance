"""Compare autoencoder variants on the VALIDATION split (nothing is chosen on test; --split test only confirms).

For every run: size and training time, image quality of the AE itself (true latents decoded = "AE ceiling"),
and what matters downstream: CESN (A1_static, seed 42, fitted on train latents of that AE) with joint grid
inversion of outcome and goal (every frame observed, k = 1), and the frames it generates autonomously.
All image errors are measured at 256 px against the original frames (lower-resolution AEs are upsampled), so
runs with different input sizes are comparable.

    python -m CLEAVER_OPTIMIZED.autoencoder.compare --runs v6_ref1 mm_v0 mm_v1 mm_v2 mm_v3 mm_v4
-> outputs/autoencoder/compare/{summary.csv, summary.md}
"""
import argparse
import json
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data
from CLEAVER_OPTIMIZED.autoencoder.losses import MASK_THRESHOLD
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.methods import grid

NS = (10, 23, 45, 67, 111)
SPLIT = "validation"
N_FORECAST = 67  # 30 % of the episode, as in the paper
OUT = cfg.OUT / "autoencoder" / "compare"


def up256(x):
    return x if x.shape[-1] == cfg.IMAGE_SIZE else F.interpolate(x.float(), size=(cfg.IMAGE_SIZE,) * 2,
                                                                 mode="bilinear", align_corners=False)


@torch.no_grad()
def decode_seq(ae, ref, z_static, z_dyn, batch=74):
    """Decoded frames at the resolution of ref (pass the original 256 px reference: background at full resolution,
    only the predicted change upsampled), float [T, 3, H, W]."""
    out = []
    for i in range(0, len(z_dyn), batch):
        zz = z_dyn[i:i + batch]
        with torch.autocast("cuda", dtype=torch.float16):
            img, _ = ae.decode(ref.expand(len(zz), -1, -1, -1), zz, z_static.expand(len(zz), -1))
        out.append(up256(img.float()))
    return torch.cat(out)


def image_errors(pred, real, ref):
    """MSE over the whole frame and over the moving region (pixels that differ from the reference)."""
    moving = ((real - ref).abs().mean(1, keepdim=True) > MASK_THRESHOLD).float()
    se = (pred - real).square().mean(1, keepdim=True)
    return float(se.mean()), float((se * moving).sum() / moving.sum().clamp_min(1))


@torch.no_grad()
def evaluate(run, dev):
    folder = cfg.OUT / "autoencoder" / run
    ae, ckpt = load_checkpoint(folder / "autoencoder.pt", "cuda")
    S = getattr(ae, "image_size", 256)
    summ = json.loads((folder / "training_summary.json").read_text())
    hist = summ["history"]
    row = dict(run=run, image_size=S, slim=ckpt.get("slim", 0), detail_size=ckpt.get("detail_size", 64),
               params_M=summ["parameters"] / 1e6, best_epoch=summ["best_epoch"], joint_epochs=len(hist),
               sec_per_epoch=float(np.median([h["seconds"] for h in hist])),
               train_min=sum(h["seconds"] for h in hist) / 60)

    # ---- CESN on this AE's latents
    sets = cesn.load_latents(folder / "latents.h5")
    info, lo, hi = cesn.normalize(sets, dev)
    space = C.Space(lo, hi)
    model = C.build("A1_static", dev, cfg.SEED)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.fit(sets["train"], cfg.RIDGE)
    torch.cuda.synchronize()
    row["cesn_fit_s"] = time.perf_counter() - t0
    row["cesn_trainable_M"] = (cfg.RESERVOIR_SIZE + 5) * cfg.DYNAMIC_LATENT_DIM / 1e6  # ridge readout only
    C.K = 1
    ep = sets[SPLIT]
    if SPLIT == "offgrid":
        raise SystemExit("off-grid images are in another file; use validation or test")
    inv = grid.invert(model, ep, space, dict(ns=NS))
    est = inv["est"]
    # all 2178 hypotheses x all trajectories advanced together on the GPU: cost of one control step per trajectory
    row["inversion_ms_per_step"] = 1e3 * inv["seconds"] / (C.T * len(ep["keys"]))
    row["hypotheses"] = inv["candidates"] * 2
    for n in NS:
        r, _ = C.summarise(ep, space, n, *est[n])
        row[f"acc_{n}"], row[f"goal_mm_{n}"] = r["acc"], r["goal_err_mm"]
    lab, goal_m = est[N_FORECAST]
    c = model.context(torch.as_tensor(lab, device=dev), ep["static_n"], space.to_n(goal_m))
    pred = model.predict(c, C.T, ep["yn"][:, :N_FORECAST], 1)
    row["forecast_latent_nrmse"] = float((pred[:, N_FORECAST:] - ep["yn"][:, N_FORECAST:]).square().mean().sqrt())
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    zs = float(info["dynamic_scale"])

    # ---- images: AE ceiling (true latents) and CESN forecast (inferred context), 256 px
    ceil, ceil_mv, fc, fc_mv, enc_t, n_enc = [], [], [], [], 0.0, 0
    with h5py.File(cfg.RGB, "r") as f:
        for j, key in enumerate(ep["keys"]):
            rgb = f[key]["rgb"][()]
            real = data.to_tensor(rgb[cfg.REFERENCE_FRAME:], "cuda")  # [222, 3, 256, 256]
            ref = real[:1]
            ref_s = data.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda", S)
            zst = torch.as_tensor(ep["static"][j], device=dev)[None]
            # encoder speed (frames resized + encoded), measured on this trajectory
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                ae.encode_dynamic(data.to_tensor(rgb[cfg.REFERENCE_FRAME:], "cuda", S) - ref_s)
            torch.cuda.synchronize()
            enc_t += time.perf_counter() - t0
            n_enc += len(real)
            z_true = torch.as_tensor(ep["z"][j], device=dev)
            a, b = image_errors(decode_seq(ae, ref, zst, z_true), real, ref)
            ceil.append(a), ceil_mv.append(b)
            z_pred = pred[j] * zs + zm
            dec = decode_seq(ae, ref, zst, z_pred[N_FORECAST:])
            a, b = image_errors(dec, real[N_FORECAST:], ref)
            fc.append(a), fc_mv.append(b)
    row.update(ae_ceiling_mse_e3=1e3 * np.mean(ceil), ae_ceiling_moving_mse_e3=1e3 * np.mean(ceil_mv),
               forecast_mse_e3=1e3 * np.mean(fc), forecast_moving_mse_e3=1e3 * np.mean(fc_mv),
               encode_ms_per_frame=1e3 * enc_t / n_enc)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "test"],
                    help="choose variants on validation; test only to confirm a choice already made")
    a = ap.parse_args()
    global SPLIT, OUT
    SPLIT = a.split
    if SPLIT != "validation":
        OUT = OUT.parent / f"compare_{SPLIT}"
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in a.runs:
        rows.append(evaluate(run, dev))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    cesn.csv_write(OUT / "summary.csv", rows)
    cols = [("run", "{}"), ("image_size", "{}"), ("params_M", "{:.1f}"), ("sec_per_epoch", "{:.1f}"),
            ("train_min", "{:.1f}"), ("encode_ms_per_frame", "{:.2f}"), ("ae_ceiling_mse_e3", "{:.2f}"),
            ("ae_ceiling_moving_mse_e3", "{:.1f}"), ("acc_10", "{:.0f}"), ("acc_23", "{:.0f}"),
            ("goal_mm_23", "{:.1f}"), ("goal_mm_67", "{:.1f}"), ("goal_mm_111", "{:.1f}"),
            ("forecast_latent_nrmse", "{:.2f}"), ("forecast_mse_e3", "{:.2f}"), ("forecast_moving_mse_e3", "{:.1f}"),
            ("cesn_fit_s", "{:.2f}"), ("inversion_ms_per_step", "{:.3f}")]
    md = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(fmt.format(r[c]) for c, fmt in cols) + " |" for r in rows]
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
