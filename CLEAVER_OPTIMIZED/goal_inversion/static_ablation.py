"""Does z_static in the CESN context help, and why?

Same AE (V6), same z_dynamic, same reservoir weights per seed; only what enters the static rows of the context
changes, in fitting AND test (each variant is its own fitted model):

  real       z_static of the episode's own reference image (deployed)
  shared     z_static of the SAFE reference of the pair, for both SAFE and PAIN: identical within a pair, so it
             cannot carry the label (the first frame already contains the first action); scene info kept
  shuffled   z_static of a train episode at ANOTHER knife position (fixed random assignment): same
             distribution and magnitude, no information about this scene
  zero       no static input (z_static = 0; equivalent to architecture A2 plus the static rows kept at zero)

Per variant and reservoir seed: SAFE/PAIN with the perceived goal (deployed pipeline: accuracy per prefix,
first prefix with 100 %, stop rule), forecast NRMSE with the true context, and goal inversion by the 5 mm grid
(goal error per prefix). Fit on train, report validation / test / off-grid. Nothing is chosen here.

    python -m CLEAVER_OPTIMIZED.goal_inversion.static_ablation
-> outputs/final/goal_inversion/static_ablation/{runs.csv, summary.csv}
"""
import argparse
import collections

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.methods import grid, references

OUT = C.OUT / "static_ablation"
VARIANTS = ("real", "shared", "shuffled", "zero")
SEEDS = [42, 1, 2, 3, 4]
ACC_NS = (1, 5, 10, 15, 23, 45)
GOAL_NS = (23, 45, 111, 222)


def static_variants(sets, dev):
    """{variant: {set: static_n tensor}} using the normalisation of the real train z_static."""
    s = cesn.load_latents(C.AE / "latents_sharedref.h5")
    shared = dict(train=s["train"]["static"], validation=s["validation"]["static"], test=s["test"]["static"],
                  offgrid=cesn.load_latent_set(C.AE / "latents_offgrid_sharedref.h5")["static"])
    tr = sets["train"]["static"].astype(np.float64)
    sm = tr.mean(0)
    ps = max(float(np.linalg.norm(tr - sm, ord=2) / np.sqrt(len(tr))), 1e-6)
    norm = lambda x: torch.as_tensor((x - sm) / ps, dtype=torch.float32, device=dev)  # noqa: E731
    rng = np.random.default_rng(0)
    out = collections.defaultdict(dict)
    key = lambda x: tuple(np.round(x * 1000).astype(int))  # noqa: E731
    pool = [key(x) for x in sets["train"]["xy"]]
    for name, d in sets.items():
        donor = np.array([rng.choice([j for j in range(len(pool)) if pool[j] != key(x)]) for x in d["xy"]])
        out["real"][name] = d["static_n"]
        out["shared"][name] = norm(shared[name])
        out["shuffled"][name] = sets["train"]["static_n"][torch.as_tensor(donor, device=dev)]
        out["zero"][name] = torch.zeros_like(d["static_n"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    sets, perceived, space = C.load(dev)
    real = {k: v["static_n"] for k, v in sets.items()}
    variants = static_variants(sets, dev)
    rows = []
    for variant in VARIANTS:
        for name, d in sets.items():
            d["static_n"] = variants[variant][name]
        for seed in a.seeds:
            model = C.build("A1_static", dev, seed)
            model.fit(sets["train"], cfg.RIDGE)
            for name in C.EVAL_SETS:
                ep = sets[name]
                row = dict(variant=variant, seed=seed, set=name, **model.oracle(ep))
                ctx = dict(ns=list(range(1, C.T + 1)), perceived=perceived[name]["xyn"])
                ref = references.perceived_goal(model, ep, space, ctx)
                for n in ACC_NS:
                    row[f"acc_n{n}"] = 100 * float(np.mean(ref["est"][n][0] == ep["label"]))
                row.update(C.stop_metrics(ref["prof"], ep))
                g = grid.invert(model, ep, space, dict(ns=list(GOAL_NS)))
                for n in GOAL_NS:
                    row[f"goal_err_mm_n{n}"] = float(np.linalg.norm(g["est"][n][1] - ep["xy"], axis=1).mean() * 1000)
                    row[f"goalinv_acc_n{n}"] = 100 * float(np.mean(g["est"][n][0] == ep["label"]))
                rows.append(row)
                print(variant, seed, name, {k: round(row[k], 3) if isinstance(row[k], float) else row[k] for k in
                      ("autonomous_nrmse", "acc_n10", "acc_n15", "first100_k5", "false_stop_pct", "median_alarm",
                       "goal_err_mm_n23", "goal_err_mm_n222")}, flush=True)
            cesn.csv_write(OUT / "runs.csv", rows)
    for name, d in sets.items():
        d["static_n"] = real[name]
    summary = []
    keys = [k for k in rows[0] if k not in ("variant", "seed", "set")]
    cesn.csv_write(OUT / "summary.csv", _summary(rows, keys))
    print("DONE", OUT, flush=True)


def _summary(rows, keys):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["variant"], r["set"]].append(r)
    out = []
    for (variant, name), rr in g.items():
        s = dict(variant=variant, set=name, seeds=len(rr))
        for k in keys:
            v = [r[k] for r in rr if r.get(k) is not None]
            s[k] = float(np.mean(v)) if v else None
            s[k + "_sd"] = float(np.std(v)) if v else None
        out.append(s)
    return out


if __name__ == "__main__":
    main()
