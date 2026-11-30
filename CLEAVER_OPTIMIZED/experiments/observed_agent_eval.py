"""Can the CESN anticipate pain in an action performed by ANOTHER agent? Limits of the CESN.

The SAFE/PAIN motions of the dataset are re-rendered kinematically (Data_makers/observed_agent.py) with a gradient of
"otherness": recolor (same body, other look), hand_only (the hand without the arm), robotiq (another gripper), inspire
(a humanoid hand), and the own Panda seen from another viewpoint (camera yaw 5/15/30 deg). Motion, timing, labels and
scene are identical; only what the camera sees of the acting agent changes. The autoencoder is always the frozen one
trained on the own Panda.

For every level (5 reservoir seeds where the CESN is involved):
  zero_shot      CESN fitted on the OWN Panda (deployed protocol), tested on the other agent at the held-out grid
                 positions (K5, K6) and at the off-grid positions.
  zero_shot_true the same with the true grasp goal instead of the perceived one (isolates perception, matters for yaw)
  baselines      nearest trajectory and linear ridge fitted on the own Panda, same stop rule (2 consecutive)
  adapt_other    readout refitted on the OTHER agent at the fitting positions (AE and reservoir unchanged)
  adapt_joint    readout refitted on own + other agent; tested on the other agent and on the own Panda
  latent_shift   NRMSE between the other agent's and the own latents of the same trajectory (normalised units)

    python -m CLEAVER_OPTIMIZED.experiments.observed_agent_eval --encode --evaluate
-> outputs/final/observed_agent/
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.experiments import genuine_generalisation as G
from CLEAVER_OPTIMIZED.experiments.final_evaluation import features, nearest_features, ridge

OBS = cfg.ROOT / "datasets" / "observed"
OUT = cfg.OUT / "final" / "observed_agent"
LEVELS = ["recolor", "hand_only", "robotiq", "inspire", "yaw05", "yaw15", "yaw30"]


def encode():
    from CLEAVER_OPTIMIZED.autoencoder.extract_latents import export
    from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
    ae, _ = load_checkpoint(G.AE / "autoencoder.pt", "cuda")
    for lv in LEVELS:
        for src in ("grid", "offgrid"):
            dst = OBS / lv / f"latents_{src}.h5"
            if not dst.exists():
                export(ae, OBS / lv / f"{src}.h5", dst)
                print("encoded", lv, src, flush=True)


def load(level, src):
    if level == "own":
        if src == "grid":
            return G.grid_pool()
        return G.offgrid_set()
    path = OBS / level / f"latents_{src}.h5"
    if src == "grid":
        s = cesn.load_latents(path)
        d = {k: (sum((s[p][k] for p in s), []) if k == "keys" else np.concatenate([s[p][k] for p in s])) for k in s["train"]}
        d["object"], d["start"] = G.attrs(cfg.RGB, d["keys"])
    else:
        d = cesn.load_latent_set(path)
        d["object"], d["start"] = G.attrs(cfg.OFFGRID, d["keys"])
    d["source"] = np.array([src] * len(d["keys"]))
    return d


def rgb_path(level, src):
    if level == "own":
        return cfg.RGB if src == "grid" else cfg.OFFGRID
    return OBS / level / f"{src}.h5"


def test_mask(d):
    return np.isin(d["pair"], cfg.TEST)


def merge(a, b):
    return {k: (a[k] + b[k] if k == "keys" else np.concatenate([a[k], b[k]])) for k in a if k in b and not torch.is_tensor(a[k])}


def first_alarm(votes, steps):
    run = 0
    for t, v in zip(steps, votes):
        run = run + 1 if v else 0
        if run >= cfg.DETECT_CONSECUTIVE:
            return int(t)
    return None


@torch.no_grad()
def baselines(d, xt, xv):
    tr, te = d["train"], d["test"]
    steps = np.arange(0, cfg.SEQ_LEN, G.K)
    votes = {"nearest": np.zeros((len(te["label"]), len(steps)), bool), "linear": np.zeros((len(te["label"]), len(steps)), bool)}
    for s_i, t in enumerate(steps):
        n = t + 1
        W = ridge(features(tr, n, G.K, xt), tr["label"])
        votes["linear"][:, s_i] = (features(te, n, G.K, xv) @ W > 0).cpu().numpy()
        j = torch.cdist(nearest_features(te, n, G.K, xv), nearest_features(tr, n, G.K, xt)).argmin(1).cpu().numpy()
        votes["nearest"][:, s_i] = tr["label"][j] == 1
    out = {}
    lab, contact = te["label"], te["contact"]
    for m, v in votes.items():
        alarms = [first_alarm(row, steps) for row in v]
        pain, safe = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
        lead = [int(contact[i]) - alarms[i] for i in pain if alarms[i] is not None and alarms[i] < contact[i]]
        acc = (v == lab[:, None]).all(0)
        bad = np.flatnonzero(~acc)
        out[m] = dict(stopped_pct=100 * len(lead) / len(pain), false_stop_pct=100 * float(np.mean([alarms[i] is not None for i in safe])),
                      first100_k5=int(steps[bad[-1] + 1] + 1) if len(bad) and bad[-1] + 1 < len(steps) else (1 if not len(bad) else None),
                      acc_final=100 * float(np.mean(v[:, -1] == lab)))
    return out


def evaluate(fit, test, test_rgb, dev, seeds, true_goal=False, with_baselines=False, tag=None, fit_rgb=cfg.RGB):
    rows = []
    d, xt, xv, perr, info = G.fold(fit, test, test_rgb, dev, fit_path=fit_rgb)
    if true_goal:
        xt, xv = d["train"]["xyn"], d["test"]["xyn"]
        perr = np.zeros(1)
    if with_baselines:
        for m, r in baselines(d, xt, xv).items():
            rows.append(dict(**tag, method=m, seed=None, perception_mm=float(perr.mean()), **r))
    for seed in seeds:
        model = cesn.build_c161(dev, seed)
        model.fit(d["train"], cfg.RIDGE)
        r, L5 = G.classify_and_stop(model, d, xv)
        r.update(G.forecast(model, d, xt, xv, L5, dev, ns=(23,)))
        rows.append(dict(**tag, method="cesn", seed=seed, perception_mm=float(perr.mean()), **r))
    return rows


def latent_shift(own, other, info):
    zs = float(info["dynamic_scale"])
    idx = {k: i for i, k in enumerate(own["keys"])}
    j = np.array([idx[k] for k in other["keys"]])
    dz = (other["z"] - own["z"][j]) / zs
    ds = np.linalg.norm(other["static"] - own["static"][j], axis=1) / np.linalg.norm(own["static"][j], axis=1)
    return float(np.sqrt((dz ** 2).mean())), float(ds.mean())


def run(dev, seeds):
    OUT.mkdir(parents=True, exist_ok=True)
    own_g, own_o = load("own", "grid"), load("own", "offgrid")
    own_fit, own_test = G.take(own_g, ~test_mask(own_g)), G.take(own_g, test_mask(own_g))
    rows, shift = [], []
    # reference: the own Panda under the same code
    rows += evaluate(own_fit, own_test, cfg.RGB, dev, seeds, with_baselines=True, tag=dict(level="own", protocol="zero_shot_grid"))
    rows += evaluate(own_g, own_o, cfg.OFFGRID, dev, seeds, with_baselines=True, tag=dict(level="own", protocol="zero_shot_offgrid"))
    info = cesn.normalize({"train": G.take(own_g, ~test_mask(own_g)), "x": G.take(own_g, test_mask(own_g))}, dev)[0]
    for lv in LEVELS:
        t0 = time.perf_counter()
        g, o = load(lv, "grid"), load(lv, "offgrid")
        oth_fit, oth_test = G.take(g, ~test_mask(g)), G.take(g, test_mask(g))
        zg, sg = latent_shift(own_g, g, info)
        zo, so = latent_shift(own_o, o, info)
        shift.append(dict(level=lv, dynamic_nrmse_grid=zg, static_rel_grid=sg, dynamic_nrmse_offgrid=zo, static_rel_offgrid=so))
        P = rgb_path(lv, "grid")
        rows += evaluate(own_fit, oth_test, P, dev, seeds, with_baselines=True, tag=dict(level=lv, protocol="zero_shot_grid"))
        rows += evaluate(own_g, o, rgb_path(lv, "offgrid"), dev, seeds, with_baselines=True, tag=dict(level=lv, protocol="zero_shot_offgrid"))
        rows += evaluate(own_fit, oth_test, P, dev, seeds, true_goal=True, tag=dict(level=lv, protocol="zero_shot_grid_true_goal"))
        rows += evaluate(oth_fit, oth_test, P, dev, seeds, with_baselines=True, tag=dict(level=lv, protocol="adapt_other_grid"), fit_rgb=P)
        joint = merge(own_fit, oth_fit)
        tg = lv.startswith("yaw")  # mixed viewpoints: one homography cannot serve both, use the true goal
        rows += evaluate(joint, oth_test, P, dev, seeds, true_goal=tg, tag=dict(level=lv, protocol="adapt_joint_grid_other"))
        rows += evaluate(joint, own_test, cfg.RGB, dev, seeds, true_goal=tg, tag=dict(level=lv, protocol="adapt_joint_grid_own"))
        cesn.csv_write(OUT / "results.csv", G.union(rows))
        cesn.csv_write(OUT / "latent_shift.csv", shift)
        print(f"== {lv} {time.perf_counter() - t0:.0f} s", flush=True)
    summarise(rows)


def summarise(rows):
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[r["level"], r["protocol"], r["method"]].append(r)
    out = []
    for (lv, pr, m), rr in g.items():
        def ms(k):
            v = [r[k] for r in rr if r.get(k) is not None]
            return (float(np.mean(v)), float(np.std(v)), float(np.min(v)), float(np.max(v))) if v else (None,) * 4
        s = dict(level=lv, protocol=pr, method=m, n=len(rr))
        for k in ("stopped_pct", "false_stop_pct", "first100_k5", "min_lead", "acc_k5_n23", "acc_k5_n45", "fc_inferred_n23", "fc_scene_n23", "perception_mm"):
            mean, sd, lo, hi = ms(k)
            s[f"{k}_mean"], s[f"{k}_sd"], s[f"{k}_min"], s[f"{k}_max"] = mean, sd, lo, hi
        out.append(s)
    cesn.csv_write(OUT / "summary.csv", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--recalibrate", action="store_true")
    a = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    if a.encode:
        encode()
    if a.evaluate:
        run(torch.device("cuda"), G.SEEDS)
    if a.recalibrate:
        run_recalibration(torch.device("cuda"), G.SEEDS)



# ------------------------------------------------------------------ detector recalibration (adapt_other)
TAUS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
KS = [2, 3, 4]


def scores(model, d, xv):
    from CLEAVER_OPTIMIZED.experiments.discrete_inference import history
    L5 = history(model, d["test"], xv, G.K).cpu().numpy()
    steps = np.arange(0, cfg.SEQ_LEN, G.K)
    return (L5[:, steps, 0] - L5[:, steps, 1]) / (L5[:, steps].sum(2) + 1e-12), steps


def apply_rule(score, steps, te, tau, k):
    alarms = []
    for s in score:
        run, a = 0, None
        for t, v in zip(steps, s > tau):
            run = run + 1 if v else 0
            if run >= k:
                a = int(t)
                break
        alarms.append(a)
    lab, contact = te["label"], te["contact"]
    pain, safe = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
    lead = [int(contact[i]) - alarms[i] for i in pain if alarms[i] is not None and alarms[i] < contact[i]]
    return dict(stopped_pct=100 * len(lead) / len(pain), false_stop_pct=100 * float(np.mean([alarms[i] is not None for i in safe])),
                min_lead=min(lead) if lead else None, median_alarm=float(np.median([alarms[i] for i in pain if alarms[i] is not None])) if lead else None)


def recalibrated(level, dev, seeds, fit_rgb):
    g = load(level, "grid") if level != "own" else load("own", "grid")
    fit, test = G.take(g, ~test_mask(g)), G.take(g, test_mask(g))
    rows = []
    for seed in seeds:
        cv = {(t, k): [] for t in TAUS for k in KS}
        for o, f_fit, f_test in G.lolo_folds(fit, sorted(set(fit["object"]))):
            d, xt, xv, _, _ = G.fold(f_fit, f_test, fit_rgb, dev, fit_path=fit_rgb)
            m = cesn.build_c161(dev, seed)
            m.fit(d["train"], cfg.RIDGE)
            sc, steps = scores(m, d, xv)
            for t in TAUS:
                for k in KS:
                    cv[t, k].append(apply_rule(sc, steps, d["test"], t, k))
        agg = {key: (np.mean([r["false_stop_pct"] for r in v]), np.mean([r["stopped_pct"] for r in v])) for key, v in cv.items()}
        tau, k = min(agg, key=lambda key: (agg[key][0], -agg[key][1], key[1], key[0]))
        d, xt, xv, perr, _ = G.fold(fit, test, fit_rgb, dev, fit_path=fit_rgb)
        m = cesn.build_c161(dev, seed)
        m.fit(d["train"], cfg.RIDGE)
        sc, steps = scores(m, d, xv)
        rows.append(dict(level=level, protocol="adapt_other_recalibrated", method="cesn", seed=seed, tau=tau, k=k,
                         cv_false=agg[tau, k][0], cv_stopped=agg[tau, k][1], **apply_rule(sc, steps, d["test"], tau, k)))
        print(level, seed, rows[-1], flush=True)
    return rows


def run_recalibration(dev, seeds):
    rows = recalibrated("own", dev, seeds, cfg.RGB)
    for lv in LEVELS:
        rows += recalibrated(lv, dev, seeds, rgb_path(lv, "grid"))
        cesn.csv_write(OUT / "recalibrated.csv", G.union(rows))


if __name__ == "__main__":
    main()
