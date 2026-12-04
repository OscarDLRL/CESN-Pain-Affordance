"""Forecast-training study: does training the readout for autonomous forecasting (instead of pure teacher
forcing) change context inversion and the generated images?

Cleaver, same goal for SAFE and PAIN (deployed dataset and AE v6_ref1). Architecture A1_static (deployed
context [one-hot, z_static, goal]). Fit on TRAIN; hyperparameters of the regimes chosen on VALIDATION only
(k = 30 %, criterion = latent NRMSE of the forecast with the inferred context); report TEST (2 held-out grid
positions, 36 episodes) and OFF-GRID (4 positions, 48 episodes).

Protocol per episode: observe every step of the first k % (real latent as feedback), infer label AND goal XY
(no perception, methods.infer), then run autonomously to step 222. Metrics on the generated part [n, 222):
  task_acc, goal_err_mm                 context inversion
  nrmse_inferred / nrmse_true           latent NRMSE with the inferred / true context
  img_mse_inferred / img_mse_true       decoded image MSE x1000 vs the real frames (every IMG_EVERY steps)
  onestep_nrmse                         teacher-forced one-step NRMSE on the episode (what inversion uses)
Also the AE ceiling: decoded TRUE latents vs real frames, same frames.

    python -m CLEAVER_OPTIMIZED.forecast_training.run --stage select
    python -m CLEAVER_OPTIMIZED.forecast_training.run --stage evaluate [--seeds 42 1 2 3 4]
-> outputs/final/forecast_training/{selection.csv, selected.json, results.csv, summary.csv, ae_ceiling.csv}
"""
import argparse
import collections
import json
import time

import h5py
import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data as D
from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.forecast_training import methods as M
from CLEAVER_OPTIMIZED.goal_inversion import common as C

OUT = cfg.OUT / "final" / "forecast_training"
METHODS = ("tf", "tf_noise", "closed_loop")
PCTS = (10, 20, 30, 50, 70)
SEEDS = (42, 1, 2, 3, 4)
SIGMAS = (0.05, 0.1, 0.2, 0.4, 0.8)
ROUNDS = (1, 2, 3)
SELECT_PCT = 30
IMG_EVERY = 4


def n_of(pct):
    return int(round(C.T * pct / 100))


def build(seed, dev):
    return C.build("A1_static", dev, seed)


def nrmse(p, y, n):
    return float((p[:, n:] - y[:, n:]).double().square().mean().sqrt())


def evaluate_one(model, d, space, n):
    lab, goal_m, _ = M.infer(model, d, space, n)
    p_inf = M.forecast(model, d, lab, space.to_n(goal_m), n)
    p_true = M.forecast(model, d, d["label"], d["xyn"], n)
    err = np.linalg.norm(goal_m - d["xy"], axis=1) * 1000
    return dict(task_acc=100 * float(np.mean(lab == d["label"])), goal_err_mm=float(err.mean()),
                goal_err_median_mm=float(np.median(err)),
                nrmse_inferred=nrmse(p_inf, d["yn"], n), nrmse_true=nrmse(p_true, d["yn"], n)), p_inf, p_true


class Images:
    """Real frames (every IMG_EVERY steps) of a set, and the AE decoder."""

    def __init__(self, ae, d, path, info, dev):
        self.ae, self.dev = ae, dev
        self.ts = np.arange(0, C.T, IMG_EVERY)
        self.zm = torch.as_tensor(info["dynamic_mean"], device=dev, dtype=torch.float32)
        self.zs = float(info["dynamic_scale"])
        with h5py.File(path, "r") as f:
            self.real = np.stack([f[k]["rgb"][cfg.REFERENCE_FRAME + self.ts] for k in d["keys"]])  # [B, n, H, W, 3]
            self.ref = np.stack([f[k]["rgb"][cfg.REFERENCE_FRAME] for k in d["keys"]])
        self.static = torch.as_tensor(d["static"], device=dev)

    @torch.no_grad()
    def mse(self, zn, n):
        """Mean per-frame MSE x1000 over frames t >= n (zn [B, T, 128] normalised)."""
        keep = self.ts >= n
        ts = self.ts[keep]
        out = []
        for i in range(len(zn)):
            ref = D.to_tensor(self.ref[i:i + 1], "cuda")
            z = zn[i, torch.as_tensor(ts, device=self.dev)] * self.zs + self.zm
            with torch.autocast("cuda", dtype=torch.float16):
                img, _ = self.ae.decode(ref.expand(len(z), -1, -1, -1), z, self.static[i:i + 1].expand(len(z), -1))
            real = torch.as_tensor(self.real[i][keep], device=self.dev).float().permute(0, 3, 1, 2) / 255
            out.append(float((img.float().clamp(0, 1) - real).square().mean()))
        return 1000 * float(np.mean(out))


def select(sets, space, dev):
    va, n = sets["validation"], n_of(SELECT_PCT)
    rows, best = [], {}
    grid = dict(tf=[{}], tf_noise=[dict(sigma=s) for s in SIGMAS], closed_loop=[dict(rounds=r) for r in ROUNDS])
    for method, options in grid.items():
        for kw in options:
            t0 = time.perf_counter()
            m = M.fit(build(cfg.SEED, dev), sets["train"], method, **kw)
            r, _, _ = evaluate_one(m, va, space, n)
            rows.append(dict(method=method, sigma=kw.get("sigma", ""), rounds=kw.get("rounds", ""), **r, sec=time.perf_counter() - t0))
            print(rows[-1], flush=True)
            cesn.csv_write(OUT / "selection.csv", rows)
        cand = [r for r in rows if r["method"] == method]
        b = min(cand, key=lambda r: r["nrmse_inferred"])
        best[method] = {k: b[k] for k in ("sigma", "rounds") if b[k] != ""}
    (OUT / "selected.json").write_text(json.dumps(best, indent=2))
    print("SELECTED", best, flush=True)


def evaluate(sets, space, dev, seeds):
    chosen = json.loads((OUT / "selected.json").read_text())
    info, _, _ = cesn.normalize(sets, dev)
    ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
    ae.eval()
    imgs = {name: Images(ae, sets[name], path, info, dev) for name, path in (("test", cfg.RGB), ("offgrid", cfg.OFFGRID))}
    ceil = [dict(set=name, pct=p, img_mse_ae_ceiling=im.mse(sets[name]["yn"], n_of(p))) for name, im in imgs.items() for p in PCTS]
    cesn.csv_write(OUT / "ae_ceiling.csv", ceil)
    print("AE ceiling", ceil, flush=True)
    rows = []
    for seed in seeds:
        for method in METHODS:
            m = M.fit(build(seed, dev), sets["train"], method, seed=seed, **chosen.get(method, {}))
            for name in ("test", "offgrid"):
                d = sets[name]
                tf_pred = m.predict(M.true_context(m, d), C.T, d["yn"], 1)
                onestep = float((tf_pred - d["yn"]).double().square().mean().sqrt())
                for pct in PCTS:
                    t0 = time.perf_counter()
                    n = n_of(pct)
                    r, p_inf, p_true = evaluate_one(m, d, space, n)
                    r.update(img_mse_inferred=imgs[name].mse(p_inf, n), img_mse_true=imgs[name].mse(p_true, n))
                    rows.append(dict(method=method, seed=seed, set=name, pct=pct, n=n, onestep_nrmse=onestep, **r,
                                     sec=time.perf_counter() - t0))
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
                    cesn.csv_write(OUT / "results.csv", rows)
    g = collections.defaultdict(list)
    for r in rows:
        g[r["method"], r["set"], r["pct"]].append(r)
    summ = []
    for (mth, st, p), rr in g.items():
        s = dict(method=mth, set=st, pct=p, seeds=len(rr))
        for k in ("task_acc", "goal_err_mm", "nrmse_inferred", "nrmse_true", "img_mse_inferred", "img_mse_true", "onestep_nrmse"):
            v = [x[k] for x in rr]
            s[k], s[k + "_sd"] = float(np.mean(v)), float(np.std(v))
        summ.append(s)
    cesn.csv_write(OUT / "summary.csv", summ)
    print("DONE", OUT, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "evaluate"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    sets, _, space = C.load(dev)
    if a.stage == "select":
        select(sets, space, dev)
    else:
        evaluate(sets, space, dev, a.seeds)


if __name__ == "__main__":
    main()
