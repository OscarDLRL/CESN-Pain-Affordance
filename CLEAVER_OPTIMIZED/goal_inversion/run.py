"""Goal inversion study: 2 architectures x inversion methods x {validation, test, off-grid}.

    python -m CLEAVER_OPTIMIZED.goal_inversion.run                       # everything, seed 42
    python -m CLEAVER_OPTIMIZED.goal_inversion.run --arch A2_goal_only --method grid adam --seeds 42 1 2

-> outputs/final/goal_inversion/<arch>/<method>/{summary.csv, per_episode.csv, stop.csv, forecast.csv}
   outputs/final/goal_inversion/<arch>/forward.csv              forward quality with the true context
   outputs/final/goal_inversion/<arch>/map_prior/lambda_selection.csv
   outputs/final/goal_inversion/summary_all.csv                 one row per (arch, method, set, seed, n)
"""
import argparse
import importlib

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.methods import METHODS

FORECAST_NS = (23, 45)


def method_fn(name):
    if name in ("true_goal", "perceived_goal"):
        return getattr(importlib.import_module("CLEAVER_OPTIMIZED.goal_inversion.methods.references"), name)
    return importlib.import_module(f"CLEAVER_OPTIMIZED.goal_inversion.methods.{name}").invert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=list(C.ARCHS), choices=C.ARCHS)
    ap.add_argument("--method", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--sets", nargs="+", default=list(C.EVAL_SETS), choices=C.EVAL_SETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[cfg.SEED])
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, perceived, space = C.load(dev)
    print("search box (m)", (space.lo_m - C.MARGIN).round(3), (space.hi_m + C.MARGIN).round(3), flush=True)
    for name in a.sets:
        print(f"{name}: {len(sets[name]['keys'])} episodes, perception error {perceived[name]['err_mm'].mean():.1f} mm", flush=True)
    everything = []
    for arch in a.arch:
        forward_rows = []
        rows = {m: dict(summary=[], per_episode=[], stop=[], forecast=[]) for m in a.method}
        for seed in a.seeds:
            model = C.build(arch, dev, seed)
            model.fit(sets["train"], cfg.RIDGE)
            for name in ("train",) + tuple(a.sets):
                forward_rows.append(dict(seed=seed, set=name, **model.oracle(sets[name])))
            print(arch, seed, "forward", forward_rows[-len(a.sets) - 1:], flush=True)
            lam = None
            for method in a.method:
                fn = method_fn(method)
                for name in a.sets:
                    ep = sets[name]
                    ctx = dict(ns=C.NS, perceived=perceived[name]["xyn"])
                    if method == "map_prior":
                        from CLEAVER_OPTIMIZED.goal_inversion.methods import map_prior
                        if lam is None:  # chosen on validation only
                            vctx = dict(ns=C.NS, perceived=perceived["validation"]["xyn"])
                            lam, table = map_prior.select(model, sets["validation"], space, vctx)
                            d = C.OUT / arch / "map_prior"
                            d.mkdir(parents=True, exist_ok=True)
                            cesn.csv_write(d / f"lambda_selection_seed{seed}.csv", table)
                            print(arch, seed, "map_prior lambda", lam, flush=True)
                        ctx["lam"] = lam
                    res = fn(model, ep, space, ctx)
                    base = dict(arch=arch, method=method, set=name, seed=seed)
                    for n, (lab, goal_m) in res["est"].items():
                        row, err = C.summarise(ep, space, n, lab, goal_m, res["seconds"], res["rollouts_per_episode"])
                        row = {**base, **row}
                        rows[method]["summary"].append(row)
                        everything.append(row)
                        for i, k in enumerate(ep["keys"]):
                            rows[method]["per_episode"].append(dict(**base, n=n, key=k, label=int(ep["label"][i]),
                                                                    label_hat=int(lab[i]), goal_x=float(goal_m[i, 0]),
                                                                    goal_y=float(goal_m[i, 1]), true_x=float(ep["xy"][i, 0]),
                                                                    true_y=float(ep["xy"][i, 1]), err_mm=float(err[i])))
                    if res.get("prof") is not None:
                        rows[method]["stop"].append({**base, **C.stop_metrics(res["prof"], ep)})
                    fc = dict(base)
                    for n in FORECAST_NS:
                        lab, goal_m = res["est"][n]
                        fc[f"nrmse_after_n{n}"] = C.forecast(model, ep, space, lab, goal_m, n)
                    rows[method]["forecast"].append(fc)
                    show = {n: (round(r["acc"], 1), round(r["goal_err_mm"], 1)) for n, r in
                            ((r["n"], r) for r in rows[method]["summary"][-len(C.NS):]) if n in (5, 23, 45, 111)}
                    print(f"{arch} seed{seed} {method:20s} {name:10s} (acc %, goal err mm) {show} "
                          f"{res['seconds']:.1f}s", flush=True)
                d = C.OUT / arch / method
                d.mkdir(parents=True, exist_ok=True)
                for kind, rr in rows[method].items():
                    cesn.csv_write(d / f"{kind}.csv", rr)
        cesn.csv_write(C.OUT / arch / "forward.csv", forward_rows)
        cesn.csv_write(C.OUT / "summary_all.csv", everything)
    print("DONE", C.OUT, flush=True)


if __name__ == "__main__":
    main()
