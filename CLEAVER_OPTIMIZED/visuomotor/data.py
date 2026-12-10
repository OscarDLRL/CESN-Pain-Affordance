"""Visuomotor data: dynamic visual latent z_d(t) (128) + robot configuration q(t) for every trajectory.

q(t) = the 9 joints of the Franka Panda as recorded (qpos): 7 arm joint angles (rad) + 2 finger joints (m; they
move together, |difference| < 0.03 mm in the whole dataset), read from the simulator file and cut exactly like the
images (frames REFERENCE_FRAME ... 222), so q[t] and z_d[t]
describe the same instant.

Normalisation (train statistics only): z_d with one global scale (as in the vision CESN), q per dimension (the
fingers are in metres, the arm joints in radians). Each modality then has ~unit variance per dimension and the
inversion loss averages the per-modality mean squared errors, so neither modality dominates by its size.

The autoencoder is chosen with CESN_AE_RUN (default: the paper's v6_ref1).

Temporal downsampling: CESN_STRIDE=k keeps 1 of every k steps (frames REFERENCE_FRAME, +k, +2k, ...), so an
episode has T = ceil(222 / k) steps (k=4: 56 steps, 5 Hz). The latents are per-frame encodings, so the same
latent file is subsampled; normalisation statistics come from the full-rate training data (practically equal).
Contact indices are converted to the first kept step at or after the contact. Default k=1 (unchanged behaviour).
"""
import math
import os

import h5py
import numpy as np
import torch

from CLEAVER_OPTIMIZED import config as cfg
from CLEAVER_OPTIMIZED.cesn import model as cesn
from CLEAVER_OPTIMIZED.goal_inversion import common as C

NZ = cfg.DYNAMIC_LATENT_DIM
NQ = 9
Q_NAMES = [f"joint_{i + 1}" for i in range(7)] + ["finger_1", "finger_2"]
SOURCES = {"train": cfg.RGB, "validation": cfg.RGB, "test": cfg.RGB, "offgrid": cfg.OFFGRID}
STRIDE = int(os.environ.get("CESN_STRIDE", "1"))
T = (cfg.SEQ_LEN - 1) // STRIDE + 1  # steps per episode after downsampling (222 at stride 1, 56 at stride 4)


def steps(n_raw):
    """Number of kept steps within the first n_raw full-rate steps (same observed time at any stride)."""
    return (int(n_raw) - 1) // STRIDE + 1


def raw_frames(rgb):
    """The image frames of the kept steps: rgb[REFERENCE_FRAME::STRIDE] (any array indexed by recorded frame)."""
    return rgb[cfg.REFERENCE_FRAME::STRIDE]


def read_q(keys, path):
    out = np.empty((len(keys), cfg.SEQ_LEN, NQ), np.float32)
    with h5py.File(path, "r") as f:
        for i, k in enumerate(keys):
            out[i] = f[k]["qpos"][cfg.REFERENCE_FRAME:]
    return out


def load(dev):
    """{'train', 'validation', 'test', 'offgrid'}: keys, label, pair, static, z, xy, contact, q and the normalised
    static_n, zn (= yn of the vision CESN), qn, xyn on dev; plus stats and the goal Space."""
    sets = cesn.load_latents(C.AE / "latents.h5")
    sets["offgrid"] = cesn.load_latent_set(C.AE / "latents_offgrid.h5")
    info, lo, hi = cesn.normalize(sets, dev)
    for name, d in sets.items():
        d["q"] = read_q(d["keys"], SOURCES[name])
        d["zn"] = d["yn"]
    q = sets["train"]["q"].reshape(-1, NQ).astype(np.float64)
    qm, qs = q.mean(0), q.std(0) + 1e-6
    for d in sets.values():
        d["qn"] = torch.as_tensor((d["q"] - qm) / qs, dtype=torch.float32, device=dev)
    if STRIDE > 1:
        for d in sets.values():
            for k in ("z", "yn", "zn", "q", "qn"):
                d[k] = d[k][:, ::STRIDE]
            d["contact"] = np.array([math.ceil(c / STRIDE) for c in d["contact"]])
        assert sets["train"]["zn"].shape[1] == T
    info.update(q_mean=qm.tolist(), q_scale=qs.tolist(), ae_run=C.AE_RUN, stride=STRIDE, steps=T)
    return sets, info, C.Space(lo, hi)


def q_physical(qn, info):
    """Normalised q -> radians (arm joints) and metres (fingers)."""
    qm = torch.as_tensor(info["q_mean"], dtype=qn.dtype, device=qn.device)
    qs = torch.as_tensor(info["q_scale"], dtype=qn.dtype, device=qn.device)
    return qn * qs + qm
