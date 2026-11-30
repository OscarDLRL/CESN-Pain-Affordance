"""How many camera frames does the inversion need before its answer is right and stays right?

Deployed CESN (C161, camera every K = 5 control steps, 20 Hz control), five reservoir seeds, held-out grid and
off-grid protocols (fit exactly as in genuine_generalisation). For every test episode:
    frames_to_stable  smallest m such that the SAFE/PAIN decision is correct at camera frame m and at every
                      later camera frame (frame m = control step 5 (m - 1), i.e. n = 5 (m - 1) + 1 observed steps)
    seconds           time of that frame at 20 Hz
    pct_to_contact    that step as % of the steps before contact (PAIN episodes; SAFE has no contact)
    alarm_frame       camera frame of the deployed stop (tau, two consecutive), PAIN episodes
Summary per seed and protocol: median / 90th percentile / max of frames_to_stable ("max" = frames after which
every test episode is answered correctly).

    python -m CLEAVER_OPTIMIZED.experiments.frames_needed
-> CLEAVER_OPTIMIZED/outputs/final/frames_needed/{episodes.csv, summary.json}
"""
import json

import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.experiments.discrete_inference import history
from CLEAVER_OPTIMIZED.experiments.genuine_generalisation import first_alarm, fold, grid_pool, offgrid_set, protocols

OUT = cfg.OUT / "final" / "frames_needed"
K = cfg.OBS_EVERY
SEEDS = (42, 1, 2, 3, 4)
HZ = 20.0


def stable_frame(correct):
    """correct [M] bool over camera frames -> first 1-based frame from which all are True (None if never)."""
    bad = np.flatnonzero(~correct)
    if len(bad) == 0:
        return 1
    return int(bad[-1] + 2) if bad[-1] + 1 < len(correct) else None


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    grid, off = grid_pool(), offgrid_set()
    rows, summ = [], {}
    for seed in SEEDS:
        for name, fit, test, path in protocols(grid, off):
            d, xt, xv, perr, info = fold(fit, test, path, dev)
            model = cesn.build_c161(dev, seed)
            model.fit(d["train"], cfg.RIDGE)
            te = d["test"]
            L = history(model, te, xv, K).cpu().numpy()          # [B, T, 2] cumulative losses
            steps = np.arange(0, L.shape[1], K)                    # camera frames
            dec = L[:, steps].argmin(2)                            # [B, M]
            score = (L[:, steps, 0] - L[:, steps, 1]) / (L[:, steps].sum(2) + 1e-12)
            fr = []
            for i in range(len(te["keys"])):
                lab = int(te["label"][i])
                m = stable_frame(dec[i] == lab)
                a = first_alarm(score[i] > cfg.DETECT_TAU, steps)
                step = None if m is None else K * (m - 1)
                contact = int(te["contact"][i]) if lab else None
                rows.append(dict(seed=seed, protocol=name, trajectory=te["keys"][i], label=lab, frames_to_stable=m,
                                 step=step, seconds=None if step is None else step / HZ,
                                 pct_to_contact=None if (step is None or contact is None) else 100 * step / contact,
                                 contact=contact, alarm_frame=None if a is None else a // K + 1))
                fr.append(m)
            ok = [x for x in fr if x is not None]
            pain = [r for r in rows if r["seed"] == seed and r["protocol"] == name and r["label"] == 1]
            summ[f"{name}|seed{seed}"] = dict(
                episodes=len(fr), never_stable=sum(x is None for x in fr),
                frames_median=float(np.median(ok)), frames_p90=float(np.percentile(ok, 90)), frames_max=int(max(ok)),
                pct_to_contact_median=float(np.median([r["pct_to_contact"] for r in pain if r["pct_to_contact"] is not None])),
                pct_to_contact_max=float(max(r["pct_to_contact"] for r in pain if r["pct_to_contact"] is not None)),
                alarm_frame_median=float(np.median([r["alarm_frame"] for r in pain if r["alarm_frame"]])))
            print(name, seed, summ[f"{name}|seed{seed}"], flush=True)
    for name in ("heldout_grid", "offgrid"):
        v = [s for k, s in summ.items() if k.startswith(name)]
        summ[f"{name}|over_seeds"] = {k: [float(np.mean([s[k] for s in v])), float(np.min([s[k] for s in v])), float(np.max([s[k] for s in v]))]
                                     for k in v[0] if k != "episodes"} | dict(format="[mean, min, max] over seeds")
    cesn.csv_write(OUT / "episodes.csv", rows)
    cesn.atomic_json(OUT / "summary.json", summ)
    print(json.dumps({k: v for k, v in summ.items() if "over_seeds" in k}, indent=1), flush=True)


if __name__ == "__main__":
    main()
