"""Ablation: do we need the static encoder?

A  conventional AE : encoder(frame_t)            -> z -> decoder -> frame_t        (no I0, no static encoder)
B  residual AE     : encoder(frame_t - I0)       -> z -> decoder -> I0 + mask*delta (no static encoder)
C  current V6      : static encoder(I0) + dynamic encoder(frame_t - I0), decoder(z_dyn, z_static)

A and B reuse the exact V6 dynamic encoder / decoder modules (static latent dim 0),
the same V6 objective (train.run_epoch / losses.full_losses), optimiser, epochs,
patience and frame stride as the stage-2 training of C. C is trained with the
unchanged autoencoder/train.py (only the seed differs).

CESN C161 is identical for every model (same reservoir seed). "No static latent"
is implemented by setting z_static to zero, which removes its input exactly
while keeping every random weight unchanged.

Run from the repository root:
    python -m CLEAVER_OPTIMIZED.experiments.ablation_static_encoder train --variant B --seed 42
    python -m CLEAVER_OPTIMIZED.experiments.ablation_static_encoder train --variant C --seed 1
    python -m CLEAVER_OPTIMIZED.experiments.ablation_static_encoder export --run ablB_s42
    python -m CLEAVER_OPTIMIZED.experiments.ablation_static_encoder evaluate
"""
import argparse
import json
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data
from CLEAVER_OPTIMIZED.autoencoder import train as ae_train
from CLEAVER_OPTIMIZED.autoencoder.losses import motion_soft_mask
from CLEAVER_OPTIMIZED.autoencoder.model import (CoordDynamicEncoder256, MotionGatedDynamicDecoder256,
                                                 load_checkpoint)

OUT = cfg.OUT / "ablation_static"
AE_DIR = cfg.OUT / "autoencoder"
SEEDS = (42, 1, 2)


# ============================================================== models A / B
class AblationAE(nn.Module):
    def __init__(self, variant, dynamic_latent_dim=cfg.DYNAMIC_LATENT_DIM, detail_size=cfg.DETAIL_SIZE):
        super().__init__()
        assert variant in ("A", "B")
        self.variant = variant
        self.static_latent_dim = 0
        self.dynamic_latent_dim = dynamic_latent_dim
        # train.run_epoch puts these in eval mode; they hold no parameters.
        self.static_encoder = nn.Identity()
        self.static_aux_decoder = nn.Identity()
        self.dynamic_encoder = CoordDynamicEncoder256(dynamic_latent_dim)
        self.dynamic_decoder = MotionGatedDynamicDecoder256(0, dynamic_latent_dim, detail_size)
        self.motion_centroid_head = nn.Sequential(nn.Linear(dynamic_latent_dim, 64), nn.SiLU(inplace=True),
                                                  nn.Linear(64, 2), nn.Tanh())

    def encode(self, reference, frame_t):
        return self.dynamic_encoder(frame_t if self.variant == "A" else frame_t - reference)

    def decode(self, reference, z):
        dyn = self.dynamic_decoder(z, z.new_zeros(len(z), 0))
        if self.variant == "B":
            recon = torch.clamp(reference + dyn["delta_recon"], 0.0, 1.0)
        else:  # full image, the reference is never an input
            recon = (dyn["candidate_delta"] + 1) / 2
            dyn["delta_recon"] = recon - reference  # only so the shared V6 loss applies unchanged
        return recon, dyn

    def forward(self, reference, frame_t, cached_z_static=None, cached_static_mse=None, z_dynamic=None):
        z = self.encode(reference, frame_t) if z_dynamic is None else z_dynamic
        recon, dyn = self.decode(reference, z)
        mse = cached_static_mse if cached_static_mse is not None else z.new_zeros(len(z)).float()
        return {"z_static": None, "z_dynamic": z, "delta": frame_t - reference, "static_aux_recon": None,
                "cached_static_mse": mse, **dyn, "frame_recon": recon,
                "motion_centroid": self.motion_centroid_head(z), "state": None}


class Wrapped:
    """Uniform encode/decode for A, B, C."""

    def __init__(self, run):
        path = AE_DIR / run / "autoencoder.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.kind = ckpt.get("ablation_variant", "C")
        if self.kind == "C":
            self.model, _ = load_checkpoint(path, "cuda")
        else:
            self.model = AblationAE(self.kind).cuda()
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()

    @torch.no_grad()
    def encode(self, ref, frames):
        """ref [1,3,H,W], frames [T,3,H,W] -> (z_static [128] or None, z [T,128])"""
        m = self.model
        with torch.autocast("cuda", dtype=torch.float16):
            if self.kind == "C":
                return m.encode_static(ref)[0].float(), m.encode_dynamic(frames - ref).float()
            return None, m.encode(ref.expand(len(frames), -1, -1, -1), frames).float()

    @torch.no_grad()
    def decode(self, ref, z, z_static=None):
        ref = ref.expand(len(z), -1, -1, -1)
        if self.kind == "C":
            return self.model.decode(ref, z, z_static.expand(len(z), -1))[0]
        return self.model.decode(ref, z)[0]

    def params(self):
        m = self.model
        count = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
        total = count(m)
        enc = count(m.dynamic_encoder) + (count(m.static_encoder) if self.kind == "C" else 0)
        dec = count(m.dynamic_decoder)
        return dict(params_total=total, params_encoders=enc, params_decoder=dec)


# ============================================================== training
def train_ab(variant, seed, run, a):
    out = AE_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    best = out / "autoencoder.pt"
    if best.exists():
        raise RuntimeError(f"{best} exists")
    tick = time.perf_counter()
    ae_train.seed_everything(seed)
    keys = data.split_keys()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rgb_train = data.to_gpu_cache(data.load_rgb(keys["train"]))
    rgb_val = data.to_gpu_cache(data.load_rgb(keys["validation"]))
    train_frames, val_frames = data.frame_indices(a.stride), data.frame_indices(1)
    model = AblationAE(variant).cuda().to(memory_format=torch.channels_last)

    def empty_cache(n):
        return torch.zeros((n, 0), device="cuda", dtype=torch.float16), torch.zeros(n, device="cuda")

    cache_tr, cache_va = empty_cache(len(rgb_train)), empty_cache(len(rgb_val))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    best_loss, stale, history = float("inf"), 0, []
    for epoch in range(1, a.joint_epochs + 1):
        if stale >= a.patience:
            break
        start = time.perf_counter()
        tm = ae_train.run_epoch(model, rgb_train, train_frames, cache_tr, a.batch_size, opt, scaler, rng)
        vm = ae_train.run_epoch(model, rgb_val, val_frames, cache_va, a.batch_size)
        if not np.isfinite(vm["total"]):
            raise RuntimeError("non-finite validation loss")
        history.append(dict(epoch=epoch, train=tm, validation=vm, seconds=time.perf_counter() - start))
        if vm["total"] < best_loss - 1e-5:
            best_loss, stale = vm["total"], 0
            ae_train.atomic_save(dict(model_state_dict=model.state_dict(), ablation_variant=variant, seed=seed,
                                      epoch=epoch, reference_frame=cfg.REFERENCE_FRAME, split=cfg.SPLIT), best)
        else:
            stale += 1
        print(f"[{run}] EPOCH {epoch:02d} train={tm['total']:.5f} val={vm['total']:.5f} "
              f"sec={history[-1]['seconds']:.1f} patience={stale}/{a.patience}", flush=True)
    ae_train.write_json(out / "history.json", history)
    ae_train.write_json(out / "ablation_train.json", dict(variant=variant, seed=seed, wall_seconds=time.perf_counter() - tick,
                                                          best_val=best_loss, epochs=len(history)))
    print("DONE", run, flush=True)


def train_c(seed, run):
    """Unchanged V6 recipe (autoencoder/train.py), only the seed differs."""
    tick = time.perf_counter()
    cfg.SEED = seed  # train.py reads cfg.SEED at call time
    sys.argv = ["train", "--run", run]
    ae_train.main()
    ae_train.write_json(AE_DIR / run / "ablation_train.json",
                        dict(variant="C", seed=seed, wall_seconds=time.perf_counter() - tick))


# ============================================================== latent export
@torch.no_grad()
def export(run):
    w = Wrapped(run)
    dst = AE_DIR / run / "latents.h5"
    tmp = dst.with_suffix(".tmp")
    start = cfg.REFERENCE_FRAME
    with h5py.File(cfg.RGB, "r") as src, h5py.File(tmp, "w") as out:
        out.attrs["reference_frame"] = start
        out.attrs["sequence_start"] = start
        keys = sorted(k for k in src if k.startswith("trajectory_"))
        for i, key in enumerate(keys):
            g = src[key]
            rgb = g["rgb"][()]
            ref = data.to_tensor(rgb[start:start + 1], "cuda")
            zs, z = w.encode(ref, data.to_tensor(rgb[start:], "cuda"))
            grp = out.create_group(key)
            for name, value in g.attrs.items():
                grp.attrs[name] = value
            grp.attrs["pain_label"] = int(g.attrs["label"])
            # A/B have no static latent: zeros remove the CESN static input exactly.
            grp.create_dataset("z_static", data=np.zeros(cfg.STATIC_LATENT_DIM, np.float32) if zs is None else zs.cpu().numpy())
            grp.create_dataset("z_dynamic", data=z.cpu().numpy())
            grp.create_dataset("target_world", data=g["target_world"][()])
            grp.create_dataset("contact_impulses", data=g["contact_impulses"][start:])
            if (i + 1) % 54 == 0:
                print(f"[{run}] LATENT {i + 1}/{len(keys)}", flush=True)
    tmp.replace(dst)
    print("DONE", dst, flush=True)


# ============================================================== evaluation
FRAMES = [1, 3, 5, 8, 10, 12, 15, 23, 34, 45, 67, 90, 111, 157, 222]


def runs_for(variant):
    if variant == "C":
        return [("v6_ref1" if s == 42 else f"ablC_s{s}", s) for s in SEEDS]
    return [(f"abl{variant}_s{s}", s) for s in SEEDS]


def heldout_split(run, static_mode, device):
    from CLEAVER_OPTIMIZED.cesn import model as cesn
    split = cesn.load_latents(AE_DIR / run / "latents.h5")
    for d in split.values():
        if static_mode == "none":
            d["static"] = np.zeros_like(d["static"])
        elif static_mode == "first_frame":  # A only: its latent of the reference frame
            d["static"] = d["z"][:, 0].copy()
    parts = ["train", "validation"]
    pooled = {k: (sum((split[p][k] for p in parts), []) if k == "keys" else np.concatenate([split[p][k] for p in parts]))
              for k in split["train"]}
    d = {"train": pooled, "test": split["test"]}
    info, lo, hi = cesn.normalize(d, device)
    return d, info, lo, hi


def detection(L, labels, contact, k=cfg.OBS_EVERY, tau=cfg.DETECT_TAU, consecutive=cfg.DETECT_CONSECUTIVE):
    """Online rule of detector.py on observed steps. L: [B, T, 2] prefix losses."""
    obs = np.arange(0, L.shape[1], k)
    score = (L[:, obs, 0] - L[:, obs, 1]) / (L[:, obs, 0] + L[:, obs, 1] + 1e-12)
    rows = []
    for i in range(len(L)):
        run, t_det = 0, None
        for j, s in enumerate(score[i]):
            run = run + 1 if s > tau else 0
            if run >= consecutive:
                t_det = int(obs[j])
                break
        rows.append((labels[i], t_det, contact[i]))
    pain = [r for r in rows if r[0] == 1]
    safe = [r for r in rows if r[0] == 0]
    det = [r for r in pain if r[1] is not None]
    lead = [r[2] - r[1] for r in det]
    return dict(det_pain_pct=100 * len(det) / len(pain),
                det_before_contact_pct=100 * sum(x > 0 for x in lead) / len(pain),
                false_alarm_pct=100 * sum(r[1] is not None for r in safe) / len(safe),
                median_detect_step=float(np.median([r[1] for r in det])) if det else float("nan"),
                median_lead_steps=float(np.median(lead)) if lead else float("nan"))


@torch.no_grad()
def pixel_forecast(w, model, d, info, xyn, k, stride=3, max_traj=None):
    """Decode CESN predictions (true SAFE/PAIN context) and compare with real frames.
    k=None: fully autonomous; k=5: camera observation every 5 steps (deployment)."""
    from CLEAVER_OPTIMIZED.cesn import model as cesn  # noqa: F401
    y = d["yn"]
    c = model.context(torch.as_tensor(d["label"], device=y.device), d["static_n"], xyn)
    p = model.predict(c, y.shape[1], None if k is None else y, k or 1)
    zm = torch.as_tensor(info["dynamic_mean"], device=y.device, dtype=torch.float32)
    z = p * info["dynamic_scale"] + zm
    ts = np.arange(0, y.shape[1], stride)
    if k:
        ts = ts[ts % k != 0]  # only steps that are predicted, not observed
    sums = dict(mae=0.0, moving_mae=0.0, static_mae=0.0, false_change_pct=0.0)
    cnt = dict(mae=0, moving_mae=0, static_mae=0, false_change_pct=0)
    with h5py.File(cfg.RGB, "r") as f:
        for i, key in enumerate(d["keys"][:max_traj]):
            rgb = f[key]["rgb"]
            ref = data.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
            frames = data.to_tensor(rgb[ts + cfg.REFERENCE_FRAME], "cuda")
            zs = None
            if w.kind == "C":
                zs = w.encode(ref, frames[:1])[0][None]
            with torch.autocast("cuda", dtype=torch.float16):
                rec = w.decode(ref, z[i, ts], zs).float()
            err = (rec - frames).abs().mean(1)
            change = (frames - ref).abs().mean(1)
            moving = motion_soft_mask(frames - ref)[:, 0] > 0.5
            static = change < 0.01
            for name, val, n in (("mae", err.sum(), err.numel()), ("moving_mae", err[moving].sum(), moving.sum()),
                                 ("static_mae", err[static].sum(), static.sum()),
                                 ("false_change_pct", 100 * (err[static] > 0.05).float().sum(), static.sum())):
                sums[name] += float(val)
                cnt[name] += int(n)
    return {key: sums[key] / max(cnt[key], 1) for key in sums}


@torch.no_grad()
def encode_latency(w, reps=200):
    with h5py.File(cfg.RGB, "r") as f:
        k = next(x for x in sorted(f) if x.startswith("trajectory_"))
        rgb = f[k]["rgb"][:2]
    ref, fr = data.to_tensor(rgb[:1], "cuda"), data.to_tensor(rgb[1:2], "cuda")
    m = w.model

    def step():
        with torch.autocast("cuda", dtype=torch.float16):
            return m.encode_dynamic(fr - ref) if w.kind == "C" else m.encode(ref, fr)

    def static():
        with torch.autocast("cuda", dtype=torch.float16):
            return m.encode_static(ref)

    out = {}
    for name, fn in (("encode_step_ms", step),) + ((("encode_static_ms", static),) if w.kind == "C" else ()):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t))
        out[name] = float(np.median(ts))
    return out


@torch.no_grad()
def evaluate(a):
    from CLEAVER_OPTIMIZED.analysis import reconstruction
    from CLEAVER_OPTIMIZED.cesn import model as cesn
    from CLEAVER_OPTIMIZED.detector import deployment_perception
    from CLEAVER_OPTIMIZED.experiments.discrete_inference import history, perceived_xy

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    test_keys = data.split_keys()["test"]
    perception = deployment_perception("heldout_grid")
    import pandas as pd
    configs = [c for c in [("A", "none"), ("A", "first_frame"), ("B", "none"), ("C", "static"), ("C", "none")]
               if c[0] in a.variants]
    rows, curves, xy_cache = [], [], {}
    keep_rows, keep_curves = [], []
    if (OUT / "runs.csv").exists():  # keep finished runs of the variants not re-evaluated
        keep_rows = [r for r in pd.read_csv(OUT / "runs.csv").to_dict("records") if r["model"] not in a.variants]
        keep_curves = [r for r in pd.read_csv(OUT / "accuracy_curves.csv").to_dict("records") if r["model"] not in a.variants]

    def save():
        pd.DataFrame(keep_rows + rows).to_csv(OUT / "runs.csv", index=False)
        pd.DataFrame(keep_curves + curves).to_csv(OUT / "accuracy_curves.csv", index=False)
    for variant, static_mode in configs:
        for run, seed in runs_for(variant):
            if not (AE_DIR / run / "latents.h5").exists():
                print("SKIP missing", run, flush=True)
                continue
            tick = time.perf_counter()
            torch.manual_seed(cfg.SEED)
            w = Wrapped(run)
            row = dict(model=variant, cesn_static=static_mode, seed=seed, run=run, **w.params())
            tj = AE_DIR / run / "ablation_train.json"
            if tj.exists():
                row["train_wall_s"] = json.loads(tj.read_text())["wall_seconds"]
            if static_mode in ("none", "first_frame") and variant != "C" or static_mode == "static":
                # AE-only metrics once per AE (independent of CESN conditioning)
                rec = reconstruction.evaluate(w.model, test_keys, cfg.REFERENCE_FRAME, a.recon_stride)
                for key in ("mae", "static_mae", "static_false_change_pct", "settle_mae", "moving_mae"):
                    vals = [r[key] for r in rec if r[key] is not None]
                    row[f"ae_{key}"] = float(np.mean(vals))
                row.update(encode_latency(w))
            d, info, lo, hi = heldout_split(run, static_mode, device)
            model = cesn.build_c161(device)
            t0 = time.perf_counter()
            model.fit(d["train"], cfg.RIDGE)
            torch.cuda.synchronize()
            row["cesn_fit_s"] = time.perf_counter() - t0
            te = d["test"]
            if "xv" not in xy_cache:
                xy_cache["xv"] = perceived_xy(te, perception, lo, hi)[0]
            xv = xy_cache["xv"]
            row.update({f"oracle_{k}": v for k, v in model.oracle(te).items() if k.endswith("nrmse")})
            for k in (1, cfg.OBS_EVERY):
                L = history(model, te, xv, k).cpu().numpy()
                acc = [100 * float(np.mean(L[:, n - 1].argmin(1) == te["label"])) for n in FRAMES]
                ok = [n for j, n in enumerate(FRAMES) if all(x == 100 for x in acc[j:])]
                row[f"k{k}_frames_to_100"] = ok[0] if ok else float("nan")
                row[f"k{k}_mean_acc"] = float(np.mean(acc))
                for n, v in zip(FRAMES, acc):
                    curves.append(dict(model=variant, cesn_static=static_mode, seed=seed, obs_every=k, frames=n, accuracy_pct=v))
                if k == cfg.OBS_EVERY:
                    row.update(detection(L, te["label"], te["contact"]))
            for name, k in (("forecast_auto", None), ("forecast_k5", cfg.OBS_EVERY)):
                pf = pixel_forecast(w, model, te, info, xv, k, max_traj=a.forecast_traj)
                row.update({f"{name}_{key}": v for key, v in pf.items()})
            row["eval_s"] = time.perf_counter() - tick
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            save()
            del w, model
            torch.cuda.empty_cache()
    summarise(keep_rows + rows)


def summarise(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("model", "cesn_static", "seed", "run") and df[c].dtype != object]
    g = df.groupby(["model", "cesn_static"], sort=False)[num]
    mean, std = g.mean(), g.std()
    table = mean.round(5).astype(str) + " ± " + std.round(5).astype(str)
    table.T.to_csv(OUT / "summary_mean_std.csv")
    mean.T.to_csv(OUT / "summary_mean.csv")
    print(table.T.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--variant", choices=["A", "B", "C"], required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--joint-epochs", type=int, default=20)
    t.add_argument("--patience", type=int, default=5)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=8e-4)
    t.add_argument("--stride", type=int, default=2)
    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    v = sub.add_parser("evaluate")
    v.add_argument("--recon-stride", type=int, default=4)
    v.add_argument("--forecast-traj", type=int, default=None)
    v.add_argument("--variants", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    a = ap.parse_args()
    if a.cmd == "train":
        run = f"abl{a.variant}_s{a.seed}"
        if a.variant == "C":
            train_c(a.seed, run)
        else:
            train_ab(a.variant, a.seed, run, a)
        export(run)
    elif a.cmd == "export":
        export(a.run)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
