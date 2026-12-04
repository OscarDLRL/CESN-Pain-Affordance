"""Fully self-generated episodes: the CESN gets only the context at step 0 (task, z_static of I0, perceived goal XY)
and runs from the first step with its own predictions as feedback (no observation at all). Decoded by the AE.

One GIF per held-out pair: rows SAFE / PAIN, columns real | generated (own task) | generated (other task).
Deployed AE and CESN (seed 42), fitted on train+validation, test = held-out grid positions.

    python -m CLEAVER_OPTIMIZED.analysis.self_generation [--pairs 36 45]
-> CLEAVER_OPTIMIZED/outputs/final/presentation/self_generation_pair<id>.gif (+ .json with latent NRMSE)
"""
import argparse
import json

import h5py
import numpy as np
import torch
from PIL import Image

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data as D
from CLEAVER_OPTIMIZED.analysis.presentation_assets import LABELS, OUT, header, small, u8
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.experiments.genuine_generalisation import AE, fold

STRIDE, FPS, PX = 2, 10, 192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, nargs="*", help="held-out pair ids (default: first two)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    s = cesn.load_latents(AE / "latents.h5")
    fit = {k: (s["train"][k] + s["validation"][k]) if k == "keys" else np.concatenate([s["train"][k], s["validation"][k]])
           for k in s["train"]}
    d, _, xv, err, info = fold(fit, s["test"], cfg.RGB, dev)
    te = d["test"]
    model = cesn.build_c161(dev, cfg.SEED)
    model.fit(d["train"], cfg.RIDGE)
    ae, _ = load_checkpoint(AE / "autoencoder.pt", "cuda")
    ae.eval()
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    zsc = float(info["dynamic_scale"])
    pairs = a.pairs or sorted(set(int(p) for p in te["pair"]))[:2]
    with h5py.File(cfg.RGB, "r") as f:
        for pair in pairs:
            rows, res = {}, {}
            for lab in (0, 1):
                i = int(np.flatnonzero((te["pair"] == pair) & (te["label"] == lab))[0])
                y = te["yn"][i:i + 1]
                T = y.shape[1]
                rgb = f[te["keys"][i]]["rgb"][()]
                ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
                zstat = torch.as_tensor(te["static"][i], device=dev)[None]
                gen = {}
                with torch.no_grad():
                    for hyp in (lab, 1 - lab):
                        c = model.context(torch.tensor([hyp], device=dev), te["static_n"][i:i + 1], xv[i:i + 1])
                        z = model.predict(c, T)[0]  # obs=None: no observation, step 0 included
                        gen[hyp] = z
                        imgs = []
                        for t0 in range(0, T, 32):
                            zz = z[t0:t0 + 32] * zsc + zm
                            with torch.autocast("cuda", dtype=torch.float16):
                                img, _ = ae.decode(ref.expand(len(zz), -1, -1, -1), zz, zstat.expand(len(zz), -1))
                            imgs += [u8(x) for x in img]
                        gen[f"img{hyp}"] = imgs
                res[LABELS[lab]] = dict(trajectory=te["keys"][i], perception_error_mm=float(err[i]),
                                        latent_nrmse_own_task=float((gen[lab] - y[0]).square().mean().sqrt()),
                                        latent_nrmse_other_task=float((gen[1 - lab] - y[0]).square().mean().sqrt()),
                                        contact_step=int(te["contact"][i]) if lab else None)
                rows[lab] = (rgb, gen[f"img{lab}"], gen[f"img{1 - lab}"], T)
            print(pair, json.dumps(res), flush=True)
            T = min(r[3] for r in rows.values())
            frames = []
            for t in range(0, T, STRIDE):
                body = np.concatenate([np.concatenate([small(rows[lab][0][cfg.REFERENCE_FRAME + t], PX),
                                                       small(rows[lab][1][t], PX), small(rows[lab][2][t], PX)], 1)
                                       for lab in (0, 1)], 0)
                titles = ("real (top SAFE, bottom PAIN)", "CESN self-generated, own task", "CESN, other task")
                line = f"pair {pair} | step {t}/{T} | no observation after I0: context = task + z_static(I0) + perceived XY"
                frames.append(header(body, titles, line, (74, 88, 104), PX).convert("P", palette=Image.ADAPTIVE, colors=192))
            p = OUT / f"self_generation_pair{pair}.gif"
            frames[0].save(p, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
            (OUT / f"self_generation_pair{pair}.json").write_text(json.dumps(res, indent=2))
            print("saved", p, flush=True)


if __name__ == "__main__":
    main()
