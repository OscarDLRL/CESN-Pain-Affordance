"""Visuomotor CESN and GRU/LSTM baselines with a continuous action in the context.

    c = [action (2) = [s, reach] normalised, z_static (64), goal (2)]

The visuomotor CESN (visuomotor/model.py) and the RNN baselines (visuomotor/rnn.py) are reused unchanged: their
context slot for the outcome one-hot has 2 entries, which now hold the continuous action. Everything else
(reservoir, feedback of both modalities, training regimes, ridge readout) is the same code.
"""
import torch

from CLEAVER_OPTIMIZED.visuomotor import model as vm
from CLEAVER_OPTIMIZED.visuomotor import rnn


def context(action_n, static_n, goal_n):
    return torch.cat([action_n.float(), static_n, goal_n], -1)


def theta_context(theta_n, static_n):
    """theta_n [B, 4] = [action (2), goal (2)] -> context."""
    return context(theta_n[:, :2], static_n, theta_n[:, 2:])


class CESN(vm.VisuomotorCESN):
    context = staticmethod(context)


class RNN(rnn.RNNBaseline):
    context = staticmethod(context)


prefix_loss = vm.prefix_loss


class CESNMD(CESN):
    """Visuomotor CESN with an improved modality-dropout training (all readouts still fitted by ridge).

    drop_weight  the passes with one modality withheld enter the ridge solve drop_weight times (more weight on
                 cross-modal generation relative to teacher forcing)
    rounds       DAgger refits (features regenerated with the current readout every round)
    per_condition one readout per observed-modality set {vision+joints, vision only, joints only}; at use time the
                 readout matching the sensors that are present is chosen (known at deployment). Each condition's
                 readout is fitted on passes of that condition only (whole episode observed + observed prefixes of
                 10/30/50/70 % followed by free generation), starting from the shared readout, for `rounds` refits.
    """
    CONDITIONS = (("z", "q"), ("z",), ("q",))

    def fit(self, d, ridge=10.0, training="md_closed_loop", rounds=1, drop_weight=1, per_condition=False, **kw):
        self.readouts = None
        self.config.update(ridge=ridge, training=training, rounds=rounds, drop_weight=drop_weight,
                           per_condition=per_condition)
        c = self.context(torch.as_tensor(d["label"], device=self.dev), d["static_n"], d["xyn"])
        T = d["zn"].shape[1]
        both = ("z", "q")
        tf = [(both, T)]
        loops = [(both, int(round(f * T))) for f in vm.PREFIX_FRACS]
        drop = [((m,), T) for m in both] * int(drop_weight)
        self.readout = None
        self._solve(d, c, tf, ridge)
        for _ in range(rounds):
            self._solve(d, c, tf + loops + drop, ridge)
        if not per_condition:
            return self
        shared = self.readout
        readouts = {both: shared}
        for cond in self.CONDITIONS[1:]:
            self.readout = shared
            blocks = [(cond, T)] + [(cond, int(round(f * T))) for f in vm.PREFIX_FRACS]
            for _ in range(max(rounds, 1)):
                self._solve(d, c, blocks, ridge)
            readouts[cond] = self.readout
        self.readout = shared
        self.readouts = readouts
        return self

    def run(self, c, T, obs=None, n=0, every=1, collect=False):
        if getattr(self, "readouts", None):
            key = tuple(m for m in ("z", "q") if obs and m in obs and n > 0) or ("z", "q")
            self.readout = self.readouts[key]
            try:
                return super().run(c, T, obs, n, every, collect)
            finally:
                self.readout = self.readouts[("z", "q")]
        return super().run(c, T, obs, n, every, collect)
