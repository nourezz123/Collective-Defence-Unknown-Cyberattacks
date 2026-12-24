"""Threshold poisoning (attack flows slipped into a member's benign calibration data) and its check."""
import numpy as np
from .models import scores, conformal_tau
import config as C


def poison_calibration(Xcal, Xattack, frac, seed=0):
    rng = np.random.default_rng(seed)
    X = Xcal.copy(); k = int(round(frac * len(X)))
    if k:
        X[rng.choice(len(X), k, replace=False)] = Xattack[rng.choice(len(Xattack), k)]
    return X


def thresholds(model, Xcal, alpha=C.ALPHA, keep=None):
    sc = scores(model, Xcal)
    if keep is not None:
        sc = {k: v[keep(sc)] for k, v in sc.items()}
    return conformal_tau(sc["s1"], alpha / 2), conformal_tau(sc["s2"], alpha / 2)


def checked_thresholds(model, Xcal, Xtrusted, ratio_max=1.5, alpha=C.ALPHA):
    """Defence: the calibration window is frozen and checked before use. Its thresholds are compared with those of a
    trusted, earlier benign window; if either moved up by more than `ratio_max` times, the window is rejected and the
    trusted thresholds are used instead (cost: the trusted window is older, so false alarms may drift)."""
    t1c, t2c = thresholds(model, Xcal, alpha)
    t1t, t2t = thresholds(model, Xtrusted, alpha)
    ratio = max(t1c / max(t1t, 1e-9), t2c / max(t2t, 1e-9))
    rejected = bool(ratio > ratio_max)
    return (t1t, t2t, float(ratio), True) if rejected else (t1c, t2c, float(ratio), False)
