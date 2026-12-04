"""Test the CESN yourself on any trajectory: it receives NO context (no SAFE/PAIN, no goal). It reads the first
part of the real episode, infers the outcome (SAFE/PAIN) and the grasp goal XY jointly (5 mm grid, the method of
the workshop paper), then generates the rest of the episode on its own.

Examples (run from the repository root):
    python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --list                        # what can I test?
    python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --trajectory 74               # trajectory_074 (test)
    python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --trajectory 74 --percent 10  # read only 10 %
    python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --pair 40 --gif               # SAFE + PAIN of pair 40
    python -m CLEAVER_OPTIMIZED.goal_inversion.test_trajectory --set offgrid --trajectory 4 --gif

Options: --set {test, offgrid, validation, train}  --trajectory N [N ...]  --pair P [P ...]
         --percent (share of the episode observed, default 30)  or  --steps n
         --k (camera every k steps while observing, default 1)  --seed (reservoir seed, default 42)  --gif
-> printed report, outputs/final/goal_inversion/my_tests/<set>_<trajectory>_p<pct>_k<k>.json (+ .gif)
"""
import argparse
import json

import h5py
import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED import data as D
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C
from CLEAVER_OPTIMIZED.goal_inversion.methods import grid

LABELS = ("SAFE", "PAIN")
TIMELINE = (5, 10, 20, 30, 50, 70)  # % of the episode, reported for every trajectory
OUT = C.OUT / "my_tests"


def number(key):
    return int(key.rsplit("_", 1)[-1])


def list_sets(sets):
    for name in ("test", "offgrid", "validation", "train"):
        ep = sets[name]
        nums = [number(k) for k in ep["keys"]]
        print(f"\n{name}: {len(nums)} trajectories ({len(set(map(int, ep['pair'])))} SAFE/PAIN pairs)"
              + ("   <- used to FIT the CESN (not a fair test)" if name == "train" else ""))
        for pair in sorted(set(int(p) for p in ep["pair"])):
            idx = np.flatnonzero(ep["pair"] == pair)
            desc = ", ".join(f"{nums[i]} {LABELS[int(ep['label'][i])]}" for i in idx)
            x, y = ep["xy"][idx[0]] * 1000
            print(f"  pair {pair:3d}: trajectory {desc}   goal ({x:.0f}, {y:.0f}) mm")


def select(ep, trajectories, pairs):
    nums = np.array([number(k) for k in ep["keys"]])
    idx = []
    for t in trajectories or []:
        hit = np.flatnonzero(nums == t)
        if not len(hit):
            raise SystemExit(f"trajectory {t} is not in this set; see --list")
        idx.append(int(hit[0]))
    for p in pairs or []:
        hit = np.flatnonzero(ep["pair"] == p)
        if not len(hit):
            raise SystemExit(f"pair {p} is not in this set; see --list")
        idx += [int(i) for i in hit]
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="test", choices=["test", "offgrid", "validation", "train"])
    ap.add_argument("--trajectory", type=int, nargs="+", help="number in the file name, e.g. 74 = trajectory_074")
    ap.add_argument("--pair", type=int, nargs="+", help="both trajectories (SAFE and PAIN) of a pair")
    ap.add_argument("--percent", type=float, default=30, help="share of the episode observed (default 30)")
    ap.add_argument("--steps", type=int, help="observed steps (overrides --percent)")
    ap.add_argument("--k", type=int, default=1, help="camera every k steps while observing (default 1)")
    ap.add_argument("--seed", type=int, default=cfg.SEED, help="reservoir seed (default 42)")
    ap.add_argument("--gif", action="store_true", help="also write a GIF: real | inferred context | true context")
    ap.add_argument("--list", action="store_true", help="list the trajectories you can test and exit")
    a = ap.parse_args()

    dev = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sets, _, space = C.load(dev)
    if a.list:
        list_sets(sets)
        return
    if not (a.trajectory or a.pair):
        raise SystemExit("choose --trajectory N or --pair P (see --list)")
    n = a.steps or int(round(C.T * a.percent / 100))
    if not 1 <= n < C.T:
        raise SystemExit(f"observed steps must be in 1 ... {C.T - 1}")
    pct = 100 * n / C.T

    ep_all = sets[a.set]
    idx = select(ep_all, a.trajectory, a.pair)
    from CLEAVER_OPTIMIZED.goal_inversion.forecast_gif import decode, take, write_gif
    ep = take(ep_all, idx)

    model = C.build("A1_static", dev, a.seed)
    model.fit(sets["train"], cfg.RIDGE)
    C.K = a.k  # observation interval of the inversion rollouts
    ns = sorted({n} | {int(round(C.T * p / 100)) for p in TIMELINE})
    with torch.no_grad():
        est = grid.invert(model, ep, space, dict(ns=ns))["est"]
        lab_hat, goal_m = est[n]
        c_inf = model.context(torch.as_tensor(lab_hat, device=dev), ep["static_n"], space.to_n(goal_m))
        c_true = model.context(torch.as_tensor(ep["label"], device=dev), ep["static_n"], ep["xyn"])
        p_inf = model.predict(c_inf, C.T, ep["yn"][:, :n], a.k)
        p_true = model.predict(c_true, C.T, ep["yn"][:, :n], a.k)

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"\nset {a.set} | observed {n} of {C.T} steps ({pct:.0f} %), camera every {a.k} | reservoir seed {a.seed}")
    report = []
    for j, key in enumerate(ep["keys"]):
        true_lab, inf_lab = int(ep["label"][j]), int(lab_hat[j])
        err = float(np.linalg.norm(goal_m[j] - ep["xy"][j]) * 1000)
        r = dict(set=a.set, trajectory=key, pair=int(ep["pair"][j]), observed_steps=n, observed_percent=pct,
                 k=a.k, seed=a.seed, true_outcome=LABELS[true_lab], inferred_outcome=LABELS[inf_lab],
                 outcome_correct=true_lab == inf_lab,
                 true_goal_mm=[float(v) for v in ep["xy"][j] * 1000], inferred_goal_mm=[float(v) for v in goal_m[j] * 1000],
                 goal_error_mm=err,
                 forecast_nrmse_inferred=float((p_inf[j, n:] - ep["yn"][j, n:]).square().mean().sqrt()),
                 forecast_nrmse_true_context=float((p_true[j, n:] - ep["yn"][j, n:]).square().mean().sqrt()),
                 timeline=[dict(percent=p, steps=m, outcome=LABELS[int(est[m][0][j])],
                                goal_error_mm=float(np.linalg.norm(est[m][1][j] - ep["xy"][j]) * 1000))
                           for p, m in ((round(100 * m / C.T), m) for m in ns)])
        report.append(r)
        print(f"\n{key} (pair {r['pair']})")
        print(f"  outcome : true {r['true_outcome']}, inferred {r['inferred_outcome']}"
              f"  -> {'correct' if r['outcome_correct'] else 'WRONG'}")
        print(f"  goal    : true ({r['true_goal_mm'][0]:.0f}, {r['true_goal_mm'][1]:.0f}) mm, inferred "
              f"({r['inferred_goal_mm'][0]:.0f}, {r['inferred_goal_mm'][1]:.0f}) mm  -> error {err:.1f} mm")
        print(f"  forecast of the remaining {C.T - n} steps (latent NRMSE, lower is better): "
              f"inferred context {r['forecast_nrmse_inferred']:.2f}, true context {r['forecast_nrmse_true_context']:.2f}")
        print("  while reading more of the episode:  " + "  ".join(
            f"{t['percent']}%: {t['outcome']} {t['goal_error_mm']:.0f}mm" for t in r["timeline"]))
        stem = f"{a.set}_{key}_p{pct:.0f}_k{a.k}"
        (OUT / f"{stem}.json").write_text(json.dumps(r, indent=2))

    if a.gif:
        info, _, _ = cesn.normalize(sets, dev)
        from CLEAVER_OPTIMIZED.autoencoder.model import load_checkpoint
        ae, _ = load_checkpoint(C.AE / "autoencoder.pt", "cuda")
        ae.eval()
        path = cfg.OFFGRID if a.set == "offgrid" else cfg.RGB
        titles = ("real", "CESN, INFERRED context", "CESN, true context")
        with h5py.File(path, "r") as f:
            for j, key in enumerate(ep["keys"]):
                rgb = f[key]["rgb"][()]
                ref = D.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
                zstat = torch.as_tensor(ep["static"][j], device=dev)[None]
                row = (rgb, decode(ae, ref, zstat, p_inf[j], info, dev), decode(ae, ref, zstat, p_true[j], info, dev))
                r = report[j]
                caption = (f"{key}: true {r['true_outcome']}, inferred {r['inferred_outcome']}, "
                           f"goal err {r['goal_error_mm']:.0f} mm")
                gif = OUT / f"{a.set}_{key}_p{pct:.0f}_k{a.k}.gif"
                write_gif([row], n, a.k, f"observed {pct:.0f}% ({n} steps)", titles, caption, gif)
                print("saved", gif, flush=True)
    print(f"\nreports: {OUT}/")


if __name__ == "__main__":
    main()
