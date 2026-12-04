"""Joint grid inversion (outcome + goal, 5 mm grid, no perception) at given observation intervals k, per
reservoir seed. Same model (A1_static fitted on train) and grid as run.py; only the observation interval
changes: k = 1 reads every frame of the prefix, k = 5 every fifth frame (own prediction in between). For k = 5
the deployed stop rule is also evaluated on the label profile.

Restartable: a seed whose outputs exist is skipped.

    python -m CLEAVER_OPTIMIZED.goal_inversion.grid_k [--k 1 5] [--seeds 42 1 2 3 4]
-> outputs/final/goal_inversion/A1_static/grid_k<k>/seed<s>/{summary.csv, per_episode.csv[, stop.csv]}
   outputs/final/goal_inversion/A1_static/grid_k<k>/{summary.csv, summary_mean.csv[, stop.csv, stop_mean.csv]}
"""
import argparse
import collections
import csv

import numpy as np
import torch

from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.methods import grid
from CLEAVER_OPTIMIZED import config as cfg

NS = (1, 5, 10, 15, 23, 34, 45, 56, 67, 89, 111, 155, 222)
SEEDS = (42, 1, 2, 3, 4)
BASE = C.OUT / "A1_static"


def seed_dir(k, seed):
    return BASE / f"grid_k{k}" / f"seed{seed}"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def mean_rows(rows, keys, group):
    g = collections.defaultdict(list)
    for r in rows:
        g[tuple(r[x] for x in group)].append(r)
    out = []
    for key, rr in g.items():
        row = dict(zip(group, key), seeds=len(rr))
        for k in keys:
            v = [float(r[k]) for r in rr if r.get(k) not in ("", None, "None")]
            row[k], row[k + "_sd"] = (float(np.mean(v)), float(np.std(v))) if v else ("", "")
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, _, space = C.load(dev)
    for seed in a.seeds:
        todo = [k for k in a.k if not (seed_dir(k, seed) / "summary.csv").exists()]
        if not todo:
            print(f"seed {seed}: done, skipped", flush=True)
            continue
        model = C.build("A1_static", dev, seed)
        model.fit(sets["train"], cfg.RIDGE)
        for k in todo:
            C.K = k  # read by C.rollout at call time
            summ, per, stop = [], [], []
            for name in ("test", "offgrid"):
                ep = sets[name]
                with torch.no_grad():
                    res = grid.invert(model, ep, space, dict(ns=NS))
                for n, (lab, goal_m) in res["est"].items():
                    row, err = C.summarise(ep, space, n, lab, goal_m)
                    summ.append(dict(k=k, set=name, seed=seed, **row))
                    for i, key in enumerate(ep["keys"]):
                        per.append(dict(k=k, set=name, seed=seed, n=n, key=key, label=int(ep["label"][i]),
                                        label_hat=int(lab[i]), goal_x=float(goal_m[i, 0]),
                                        goal_y=float(goal_m[i, 1]), err_mm=float(err[i])))
                if k == 5:
                    stop.append(dict(k=k, set=name, seed=seed, **C.stop_metrics(res["prof"], ep)))
                show = {r["n"]: (round(r["acc"], 1), round(r["goal_err_mm"], 1)) for r in summ if r["set"] == name
                        and r["n"] in (10, 23, 67, 222)}
                print(f"seed {seed} k={k} {name}: (acc %, goal err mm) {show}", flush=True)
            d = seed_dir(k, seed)
            d.mkdir(parents=True, exist_ok=True)
            cesn.csv_write(d / "per_episode.csv", per)
            if stop:
                cesn.csv_write(d / "stop.csv", stop)
            cesn.csv_write(d / "summary.csv", summ)  # written last: marks the seed as done
    for k in a.k:
        dirs = [seed_dir(k, s) for s in a.seeds if (seed_dir(k, s) / "summary.csv").exists()]
        summ = [r for d in dirs for r in read(d / "summary.csv")]
        cesn.csv_write(BASE / f"grid_k{k}" / "summary.csv", summ)
        cesn.csv_write(BASE / f"grid_k{k}" / "summary_mean.csv",
                       mean_rows(summ, ("acc", "goal_err_mm", "goal_err_median_mm"), ("set", "n")))
        if k == 5:
            stop = [r for d in dirs for r in read(d / "stop.csv")]
            cesn.csv_write(BASE / f"grid_k{k}" / "stop.csv", stop)
            cesn.csv_write(BASE / f"grid_k{k}" / "stop_mean.csv",
                           mean_rows(stop, ("first100_k5", "stopped_pct", "false_stop_pct", "median_alarm",
                                            "median_lead", "min_lead"), ("set",)))
        print(f"k={k}: merged {len(dirs)} seeds", flush=True)


if __name__ == "__main__":
    main()
