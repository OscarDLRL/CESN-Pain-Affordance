"""Forecast table of the workshop paper with the INFERRED context (outcome and goal by the 5 mm grid, no
perception), every frame of the prefix observed (k = 1), same baselines as
experiments/workshop_controls.forecast (eb6c4bf).

Protocol of the goal-inversion study: A1_static fitted on train, reservoir seeds 42, 1, 2, 3, 4. The inferred
(label, goal) per episode and prefix are read from <arch>/grid_k1/seed<s>/per_episode.csv (grid_k.py).

    python -m CLEAVER_OPTIMIZED.goal_inversion.forecast_baselines
-> outputs/final/goal_inversion/A1_static/grid_k1/{forecast_baselines_seeds.csv, forecast_baselines.csv (mean, sd)}
"""
import csv

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C

NS = (23, 45, 67, 111)
SRC = C.OUT / "A1_static" / "grid_k1"
KF = 1  # forecast reads every frame of the prefix


SEEDS = (42, 1, 2, 3, 4)


def inferred(name, n, keys, seed):
    est = {}
    with open(SRC / f"seed{seed}" / "per_episode.csv") as f:
        for r in csv.DictReader(f):
            if r["set"] == name and int(r["n"]) == n:
                est[r["key"]] = (int(r["label_hat"]), float(r["goal_x"]), float(r["goal_y"]))
    lab = np.array([est[k][0] for k in keys])
    goal = np.array([[est[k][1], est[k][2]] for k in keys])
    return lab, goal


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, _, space = C.load(dev)
    tr = sets["train"]
    y_tr = tr["yn"].cpu().numpy()
    rows = []
    for seed in SEEDS:
        model = C.build("A1_static", dev, seed)
        model.fit(sets["train"], cfg.RIDGE)
        rows += run_seed(model, seed, sets, space, tr, y_tr, dev)
    cesn.csv_write(SRC / "forecast_baselines_seeds.csv", rows)
    from CLEAVER_OPTIMIZED.goal_inversion.grid_k import mean_rows
    cesn.csv_write(SRC / "forecast_baselines.csv",
                   mean_rows(rows, ("nrmse_future", "nrmse_next_45"), ("set", "n", "method")))


def run_seed(model, seed, sets, space, tr, y_tr, dev):
    rows = []
    for name in ("test", "offgrid"):
        te = sets[name]
        y = te["yn"].cpu().numpy()
        for n in NS:
            hyp, goal_m = inferred(name, n, te["keys"], seed)
            gn = space.to_n(goal_m)
            gn = torch.as_tensor(gn, device=dev, dtype=torch.float32) if not torch.is_tensor(gn) else gn.float()
            out = {}
            for mname, labels, g in (("cesn_inferred", hyp, gn), ("cesn_wrong_outcome", 1 - hyp, gn),
                                     ("cesn_true_context", te["label"], te["xyn"])):
                c = model.context(torch.as_tensor(labels, device=dev), te["static_n"], g)
                out[mname] = model.predict(c, cfg.SEQ_LEN, te["yn"][:, :n], KF).cpu().numpy()
            out["outcome_mean"] = np.stack([y_tr[tr["label"] == h].mean(0) for h in hyp])
            nn = []
            for i in range(len(hyp)):
                cand = np.flatnonzero(tr["label"] == hyp[i])
                a = torch.cat([tr["static_n"][cand] / 128 ** .5, tr["xyn"][cand] / 2 ** .5], 1)
                b = torch.cat([te["static_n"][i:i + 1] / 128 ** .5, gn[i:i + 1] / 2 ** .5], 1)
                nn.append(y_tr[cand[int(torch.cdist(b, a).argmin())]])
            out["most_similar_scene"] = np.stack(nn)
            last = n - 1
            out["hold_last"] = np.repeat(y[:, last:last + 1], cfg.SEQ_LEN, 1)
            for mname, p in out.items():
                e = (p[:, n:] - y[:, n:]) ** 2
                rows.append(dict(seed=seed, set=name, n=n, method=mname, nrmse_future=float(np.sqrt(e.mean())),
                                 nrmse_next_45=float(np.sqrt(e[:, :45].mean()))))
        print(f"seed {seed} {name} done", flush=True)
    return rows


if __name__ == "__main__":
    main()
