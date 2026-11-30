"""Presentation assets for CESN-Vision (no new results: the deployed AE and CESN, seed 42).

1. ae_mask_<label>.png   how the dual-encoder AE rebuilds a frame: reference I0 | frame t | motion mask |
                         candidate delta | mask x delta | reconstruction = I0 + mask x delta, at a few steps
2. cesn_<label>.gif      what the CESN generates, decoded by the AE, for one held-out grid pair (SAFE and PAIN):
                         real | camera every 5 steps (inference regime) | free run after N_OBS steps, true
                         hypothesis | free run after N_OBS steps, wrong hypothesis
Fit on train+validation, test on the held-out grid positions; context = (hypothesis, z_static, perceived goal XY).

    python -m CLEAVER_OPTIMIZED.analysis.presentation_assets
-> CLEAVER_OPTIMIZED/outputs/final/presentation/
"""
import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data as D
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.experiments.genuine_generalisation import AE, fold

OUT = cfg.OUT / "final" / "presentation"
N_OBS = 23  # the forecast horizon used in the paper
GIF_STRIDE, GIF_FPS, PX = 3, 8, 160
MASK_STEPS = (40, 100, 160)
LABELS = {0: "SAFE", 1: "PAIN"}


def u8(x):
    """[3, H, W] float in [0, 1] -> uint8 [H, W, 3]."""
    return (x.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def small(a, px=PX):
    return np.asarray(Image.fromarray(a).resize((px, px), Image.BILINEAR))


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def header(body, titles, line, colour, w, size=11):
    top = 2 * size + 18
    canvas = Image.new("RGB", (body.shape[1], body.shape[0] + top), "white")
    canvas.paste(Image.fromarray(body), (0, top))
    d = ImageDraw.Draw(canvas)
    for k, t in enumerate(titles):
        d.text((k * w + 6, 4), t, fill=(30, 42, 54), font=font(size))
    d.text((6, size + 10), line, fill=colour, font=font(size))
    return canvas


@torch.no_grad()
def mask_panel(ae, rgb, zstat, label, path):
    ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
    rows = []
    for t in MASK_STEPS:
        fr = D.to_tensor(rgb[cfg.REFERENCE_FRAME + t:cfg.REFERENCE_FRAME + t + 1], "cuda")
        z = ae.encode_dynamic(fr - ref)
        img, out = ae.decode(ref, z, zstat)
        mask = out["motion_mask"][0].expand(3, -1, -1)
        cand = 0.5 + 0.5 * out["candidate_delta"][0]
        gated = 0.5 + 0.5 * out["delta_recon"][0]
        rows.append(np.concatenate([small(u8(x), 192) for x in (ref[0], fr[0], mask, cand, gated, img[0])], 1))
    body = np.concatenate(rows, 0)
    titles = ("reference I0", "frame t", "mask m", "change Δ", "m × Δ", "I0 + m × Δ")
    canvas = header(body, titles, f"{label} grasp, steps {', '.join(map(str, MASK_STEPS))} (rows)", (74, 88, 104), 192, size=17)
    canvas.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    s = cesn.load_latents(AE / "latents.h5")
    fit = {k: (s["train"][k] + s["validation"][k]) if k == "keys" else np.concatenate([s["train"][k], s["validation"][k]])
           for k in s["train"]}
    d, xt, xv, err, info = fold(fit, s["test"], cfg.RGB, dev)
    te = d["test"]
    model = cesn.build_c161(dev, cfg.SEED)
    model.fit(d["train"], cfg.RIDGE)
    ae, _ = load_checkpoint(AE / "autoencoder.pt", "cuda")
    zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
    zs = float(info["dynamic_scale"])
    pair = int(te["pair"][0])
    idx = [int(np.flatnonzero((te["pair"] == pair) & (te["label"] == lab))[0]) for lab in (0, 1)]
    print(f"test pair {pair}: {[te['keys'][i] for i in idx]} | perception error {err[idx].round(1)} mm", flush=True)
    with h5py.File(cfg.RGB, "r") as f:
        for i in idx:
            lab = int(te["label"][i])
            name = LABELS[lab]
            rgb = f[te["keys"][i]]["rgb"][()]
            zstat = torch.as_tensor(te["static"][i], device=dev)[None]
            mask_panel(ae, rgb, zstat, name, OUT / f"ae_mask_{name.lower()}.png")
            y = te["yn"][i:i + 1]
            T = y.shape[1]
            runs = {}
            with torch.no_grad():
                for hyp, key in ((lab, "true"), (1 - lab, "wrong")):
                    c = model.context(torch.tensor([hyp], device=dev), te["static_n"][i:i + 1], xv[i:i + 1])
                    if key == "true":
                        runs["camera every 5"] = model.predict(c, T, y, cfg.OBS_EVERY)[0]
                    runs[f"free, {key}"] = model.predict(c, T, y[:, :N_OBS], cfg.OBS_EVERY)[0]
            nr = {k: float((v - y[0]).square().mean().sqrt()) for k, v in runs.items()}
            print(name, "latent NRMSE", {k: round(v, 3) for k, v in nr.items()}, flush=True)
            ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
            contact = int(te["contact"][i]) if lab else None
            frames = []
            for t in range(0, T, GIF_STRIDE):
                tiles = [small(rgb[cfg.REFERENCE_FRAME + t])]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    for k in ("camera every 5", "free, true", "free, wrong"):
                        img, _ = ae.decode(ref, (runs[k][t] * zs + zm)[None], zstat)
                        tiles.append(small(u8(img[0])))
                status = "observing" if t < N_OBS else "generating"
                line = f"{name} grasp | step {t} | free runs: {status}" + (f" | contact at {contact}" if contact else "")
                hit = contact is not None and t >= contact
                titles = ("real", "camera every 5", f"free, true ({name})", f"free, wrong ({LABELS[1 - lab]})")
                frames.append(header(np.concatenate(tiles, 1), titles, line, (228, 87, 46) if hit else (74, 88, 104), PX)
                              .convert("P", palette=Image.ADAPTIVE, colors=128))
            frames[0].save(OUT / f"cesn_{name.lower()}.gif", save_all=True, append_images=frames[1:],
                           duration=int(1000 / GIF_FPS), loop=0, optimize=True)
            print("saved", name, flush=True)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
