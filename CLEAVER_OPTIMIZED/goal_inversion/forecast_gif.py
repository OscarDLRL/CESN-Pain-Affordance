"""Inverse then forecast, as a GIF: the CESN receives NO context. It observes the first k % of the real episode
(deployed schedule: camera every K steps, own prediction in between), infers SAFE/PAIN AND the goal XY by
inversion (Adam, 9 starts x 2 labels, no perception), then runs autonomously to the end. Decoded by the AE.

Columns: real | CESN with the inferred context | CESN with the true context (reference).
Rows: SAFE / PAIN of one pair. Architecture A1_static (deployed context), fitted on train.

    python -m CLEAVER_OPTIMIZED.goal_inversion.forecast_gif [--set test] [--pairs 36 37] [--percent 30]
-> outputs/final/goal_inversion/gifs/<set>_pair<id>_k<pct>.gif (+ .json)
"""
import argparse
import json

import h5py
import numpy as np
import torch
from PIL import Image

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data as D
from CLEAVER_OPTIMIZED.analysis.presentation_assets import LABELS, header, small, u8
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.methods import adam

STRIDE, FPS, PX = 2, 10, 192


def take(ep, idx):
    out = {}
    for k, v in ep.items():
        if k == "keys":
            out[k] = [v[i] for i in idx]
        elif torch.is_tensor(v) or (isinstance(v, np.ndarray) and v.ndim and len(v) == len(ep["keys"])):
            out[k] = v[idx] if isinstance(v, np.ndarray) else v[torch.as_tensor(idx, device=v.device)]
        else:
            out[k] = v
    return out


@torch.no_grad()
def decode(ae, ref, zstat, zn, info, dev):
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    z = zn * float(info["dynamic_scale"]) + zm
    imgs = []
    for t0 in range(0, len(z), 32):
        zz = z[t0:t0 + 32]
        with torch.autocast("cuda", dtype=torch.float16):
            img, _ = ae.decode(ref.expand(len(zz), -1, -1, -1), zz, zstat.expand(len(zz), -1))
        imgs += [u8(x) for x in img]
    return imgs


def write_gif(rows, n, k, prefix_txt, titles, caption, path):
    """rows: [(real rgb [T+ref, H, W, 3], generated inferred [T], generated true [T])]; the first n steps are
    observed (camera every k), the rest generated autonomously (red frame)."""
    from PIL import ImageDraw
    frames = []
    for t in range(0, C.T, STRIDE):
        phase = f"OBSERVING real frames (camera every {k})" if t < n else "GENERATING autonomously"
        body = np.concatenate([np.concatenate([small(r[0][cfg.REFERENCE_FRAME + t], PX), small(r[1][t], PX),
                                               small(r[2][t], PX)], 1) for r in rows], 0)
        canvas = header(body, titles, f"step {t}/{C.T} | {phase} | {prefix_txt}",
                        (74, 88, 104) if t < n else (200, 40, 40), PX)
        if t >= n:  # red frame around the generated columns
            top = canvas.height - body.shape[0]
            ImageDraw.Draw(canvas).rectangle([PX, top, 3 * PX - 1, canvas.height - 1], outline=(200, 40, 40), width=3)
        frames.append(canvas)
    cap = Image.new("RGB", (frames[0].width, 18), "white")
    ImageDraw.Draw(cap).text((6, 3), caption, fill=(30, 42, 54))
    frames = [Image.fromarray(np.concatenate([np.asarray(fr), np.asarray(cap)], 0)).convert("P", palette=Image.ADAPTIVE, colors=192)
              for fr in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=["test", "offgrid", "validation"])
    ap.add_argument("--pairs", type=int, nargs="*")
    ap.add_argument("--percent", type=float, default=30)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, _, space = C.load(dev)
    info, _, _ = cesn.normalize(sets, dev)
    model = C.build("A1_static", dev, cfg.SEED)
    model.fit(sets["train"], cfg.RIDGE)
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    ae.eval()
    ep_all = sets[a.set]
    n = int(round(C.T * a.percent / 100))
    path = cfg.RGB if a.set != "offgrid" else cfg.OFFGRID
    out = C.OUT / "gifs"
    out.mkdir(parents=True, exist_ok=True)
    pairs = a.pairs or sorted(set(int(p) for p in ep_all["pair"]))[:2]
    for pair in pairs:
        idx = [int(np.flatnonzero((ep_all["pair"] == pair) & (ep_all["label"] == lab))[0]) for lab in (0, 1)]
        ep = take(ep_all, idx)
        res = adam.invert(model, ep, space, dict(ns=[n]))
        lab_hat, goal_m = res["est"][n]
        with torch.no_grad():
            c_inf = model.context(torch.as_tensor(lab_hat, device=dev), ep["static_n"], space.to_n(goal_m))
            c_true = model.context(torch.as_tensor(ep["label"], device=dev), ep["static_n"], ep["xyn"])
            p_inf = model.predict(c_inf, C.T, ep["yn"][:, :n], C.K)
            p_true = model.predict(c_true, C.T, ep["yn"][:, :n], C.K)
        rows, summary = [], {}
        with h5py.File(path, "r") as f:
            for j in range(2):
                rgb = f[ep["keys"][j]]["rgb"][()]
                ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
                zstat = torch.as_tensor(ep["static"][j], device=dev)[None]
                rows.append((rgb, decode(ae, ref, zstat, p_inf[j], info, dev), decode(ae, ref, zstat, p_true[j], info, dev)))
                true = LABELS[int(ep["label"][j])]
                summary[true] = dict(trajectory=ep["keys"][j], inferred_task=LABELS[int(lab_hat[j])],
                                     goal_error_mm=float(np.linalg.norm(goal_m[j] - ep["xy"][j]) * 1000),
                                     nrmse_generated_inferred=float((p_inf[j, n:] - ep["yn"][j, n:]).square().mean().sqrt()),
                                     nrmse_generated_true=float((p_true[j, n:] - ep["yn"][j, n:]).square().mean().sqrt()),
                                     contact_step=int(ep["contact"][j]) if int(ep["label"][j]) and "contact" in ep else None)
        print(pair, json.dumps(summary), flush=True)
        inf_txt = " | ".join(f"{k}: inferred {v['inferred_task']}, goal err {v['goal_error_mm']:.0f} mm" for k, v in summary.items())
        titles = ("real (top SAFE, bottom PAIN)", "CESN, INFERRED context", "CESN, true context")
        p = out / f"{a.set}_pair{pair}_k{a.percent:g}.gif"
        write_gif(rows, n, C.K, f"k = {a.percent:g}% ({n} steps)", titles, inf_txt, p)
        print("saved", p, flush=True)
        (out / f"{a.set}_pair{pair}_k{a.percent:g}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
