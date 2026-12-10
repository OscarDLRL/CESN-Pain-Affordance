"""Continuous-action visuomotor data (Data_makers/cleaver_continuous.py), run with CESN_DATASET=continuous.

Every trajectory is defined by a 4-D context theta = [s, reach, goal_x, goal_y]:
  s      approach blend in [0, 1]: 0 = side approach (SAFE), 1 = over the edge (fingers touch the blade band)
  reach  duration of the reach in simulator steps (70 ... 125)
  goal   grasp point on the cleaver handle (m)
PAIN is not an input: it is whether the simulator recorded finger contact with the edge (attribute "pain");
it is predicted as s_hat > tau.

Splits (by cleaver position, attribute "split"; actions by attribute "action_set"):
  train       training positions, lattice actions s in {0, .25, .5, .75, 1} x reach {70, 97, 125}
  novel       training positions, NEW action values s in {.125, .375, .625, .875} x reach {84, 111}
  validation  validation position, all actions (model selection)
  test        held-out positions, all actions
  offgrid     4 off-grid positions, all actions

The episode is downsampled to 1 of every STRIDE frames (frames REFERENCE_FRAME, +5, ...): T = 50 steps (4 Hz at
20 Hz control). Normalisation from train only: z with one global scale (as the vision CESN), q per dimension, the
action and goal to [-1, 1] over the training range.
"""
import math
import os

import h5py
import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg

assert cfg.CONTINUOUS, "run with CESN_DATASET=continuous"
NZ, NS_STATIC, NQ = cfg.DYNAMIC_LATENT_DIM, cfg.STATIC_LATENT_DIM, 9
STRIDE = int(os.environ.get("CESN_STRIDE", "5"))
T = (cfg.SEQ_LEN - 1) // STRIDE + 1
AE_RUN = os.environ.get("CESN_AE_RUN", "cont_128_l64")
AE = cfg.OUT / "autoencoder" / AE_RUN
OUT = cfg.OUT / "final" / f"continuous_{AE_RUN}_s{STRIDE}"
S_RANGE = (0.0, 1.0)
REACH_RANGE = (70.0, 125.0)
SET_NAMES = ("train", "validation", "test", "novel", "offgrid")


def raw_frames(rgb):
    return rgb[cfg.REFERENCE_FRAME::STRIDE]


def to_step(frame):
    """Recorded frame index -> first kept step at or after it."""
    return math.ceil((frame - cfg.REFERENCE_FRAME) / STRIDE)


def _set_of(attrs):
    sp, act = str(attrs["split"]), str(attrs["action_set"])
    if sp == "train":
        return "train" if act == "lattice" else "novel"
    return sp


def read(path=None):
    path = path or AE / "latents.h5"
    rows = {k: [] for k in SET_NAMES}
    with h5py.File(path, "r") as f:
        assert int(f.attrs["sequence_start"]) == cfg.REFERENCE_FRAME
        for key in sorted(k for k in f if k.startswith("traj_")):
            g = f[key]
            a = g.attrs
            z = np.asarray(g["z_dynamic"], np.float32)[::STRIDE]
            q = np.asarray(g["qpos"], np.float32)[::STRIDE]
            assert z.shape == (T, NZ) and q.shape == (T, NQ), key
            c = int(a["edge_contact"])
            assert (c >= 0) == bool(a["pain"]), key
            rows[_set_of(a)].append(dict(
                key=key, s=float(a["s"]), reach=float(a["reach"]), pain=int(a["pain"]),
                lift=int(bool(a["lift_success"])), contact=to_step(c) if c >= 0 else -1,
                object_id=int(a["object_id"]), start_id=int(a["start_id"]), action_set=str(a["action_set"]),
                static=np.asarray(g["z_static"], np.float32), z=z, q=q,
                xy=np.asarray(g["target_world"], np.float32)[:2]))
    out = {}
    for name, rr in rows.items():
        d = {k: [r[k] for r in rr] for k in rr[0]}
        out[name] = {k: (v if k in ("key", "action_set") else np.stack(v) if k in ("static", "z", "q", "xy")
                         else np.array(v)) for k, v in d.items()}
        out[name]["keys"] = out[name].pop("key")
    return out


class Box:
    """Context theta = [s, reach, goal_x, goal_y] in physical units <-> normalised [-1, 1] over the training range.
    The search box is the training range (+- MARGIN_ACTION for the action, +- MARGIN_GOAL m for the goal)."""
    MARGIN_ACTION, MARGIN_GOAL = 0.1, 0.02

    def __init__(self, xy_lo, xy_hi, dev):
        self.lo_m = np.r_[S_RANGE[0], REACH_RANGE[0], xy_lo].astype(np.float64)
        self.hi_m = np.r_[S_RANGE[1], REACH_RANGE[1], xy_hi].astype(np.float64)
        self.dev = dev
        lo, hi = self.to_n(self.lo_m), self.to_n(self.hi_m)
        span_m = self.hi_m - self.lo_m
        marg = np.r_[self.MARGIN_ACTION * span_m[:2], self.MARGIN_GOAL, self.MARGIN_GOAL]
        self.box_lo, self.box_hi = self.to_n(self.lo_m - marg), self.to_n(self.hi_m + marg)
        assert torch.allclose(lo, -torch.ones_like(lo)) and torch.allclose(hi, torch.ones_like(hi))

    def to_n(self, m):
        m = torch.as_tensor(np.asarray(m, np.float64), dtype=torch.float32, device=self.dev)
        lo = torch.as_tensor(self.lo_m, dtype=torch.float32, device=self.dev)
        hi = torch.as_tensor(self.hi_m, dtype=torch.float32, device=self.dev)
        return 2 * (m - lo) / (hi - lo) - 1

    def to_m(self, n):
        n = n.detach().cpu().numpy() if torch.is_tensor(n) else np.asarray(n)
        return (n.astype(np.float64) + 1) / 2 * (self.hi_m - self.lo_m) + self.lo_m

    def physical(self, n):
        """Normalised theta -> physical, with s clipped to [0, 1] and reach to its range."""
        m = self.to_m(n)
        m[..., 0] = m[..., 0].clip(*S_RANGE)
        m[..., 1] = m[..., 1].clip(*REACH_RANGE)
        return m


def load(dev):
    """Sets with keys, s, reach, pain, contact (step, -1 none), static, z, q, xy and on dev: static_n, zn, qn,
    theta_n [B, 4] (= [action (2), goal (2)] normalised), label (= theta_n[:, :2], the action part of the context)."""
    sets = read()
    tr = sets["train"]
    s = tr["static"].astype(np.float64)
    sm = s.mean(0)
    ps = max(float(np.linalg.norm(s - sm, ord=2) / np.sqrt(len(s))), 1e-6)
    zm = tr["z"].astype(np.float64).mean((0, 1))
    zs = max(float((tr["z"] - zm).std()), 1e-6)
    q = tr["q"].reshape(-1, NQ).astype(np.float64)
    qm, qs = q.mean(0), q.std(0) + 1e-6
    box = Box(tr["xy"].min(0), tr["xy"].max(0), dev)

    def t(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    for d in sets.values():
        d["static_n"] = t((d["static"] - sm) / ps)
        d["zn"] = t((d["z"] - zm) / zs)
        d["qn"] = t((d["q"] - qm) / qs)
        d["theta_n"] = box.to_n(np.c_[d["s"], d["reach"], d["xy"]])
        d["label"] = d["theta_n"][:, :2]
        d["xyn"] = d["theta_n"][:, 2:]
    # PAIN threshold on s, from the training lattice only: the cut between consecutive training s values that
    # minimises the training errors (a few episodes at s = 0.75 do not touch the edge: borderline grasps)
    sv = np.unique(tr["s"])
    cuts = (sv[:-1] + sv[1:]) / 2
    errs = [int(((tr["s"] > c).astype(int) != tr["pain"]).sum()) for c in cuts]
    tau = float(cuts[int(np.argmin(errs))])
    tau_train_errors = int(min(errs))
    info = dict(static_mean=sm.tolist(), static_scale=ps, dynamic_mean=zm.tolist(), dynamic_scale=zs,
                q_mean=qm.tolist(), q_scale=qs.tolist(), stride=STRIDE, steps=T, ae_run=AE_RUN, pain_tau=tau, pain_tau_train_errors=tau_train_errors,
                box_lo_m=box.lo_m.tolist(), box_hi_m=box.hi_m.tolist(),
                sizes={k: len(v["keys"]) for k, v in sets.items()})
    return sets, info, box


def q_physical(qn, info):
    qm = torch.as_tensor(info["q_mean"], dtype=qn.dtype, device=qn.device)
    qs = torch.as_tensor(info["q_scale"], dtype=qn.dtype, device=qn.device)
    return qn * qs + qm


def subset(d, idx):
    """Rows idx of a set (numpy and torch fields)."""
    idx = np.asarray(idx)
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v[torch.as_tensor(idx, device=v.device)]
        elif isinstance(v, list):
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v[idx]
    return out
