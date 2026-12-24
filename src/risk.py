"""0-100 risk score and a verdict: known (with its family) / suspicious-unknown / benign."""
import numpy as np
import config as C
from .models import scores


def risk_score(pb, s2, cal_s2, w):
    A = np.searchsorted(cal_s2, s2) / max(len(cal_s2), 1)          # share of benign calibration flows scoring lower
    return 100 * (w * (1 - pb) + (1 - w) * A)


def verdict(det, X):
    sc = scores(det.model, X)
    known = (sc["pred"] != 0) & (sc["s1"] > det.t1)
    unk = ~known & ((sc["s2"] > det.t2) | (sc["s1"] > det.t1))
    lab = np.where(known, [C.CLASSES[i] for i in sc["pred"]], np.where(unk, "suspicious-unknown", "benign"))
    return lab, sc


def tune_w(det, X_attack_val, X_benign_val, grid=np.linspace(0.2, 0.8, 7)):
    """Pick w that detects most KNOWN attack flows at a 1% false-alarm rate on validation data (hidden family excluded).
    Two safeguards, because known attacks are easy for Layer 1 and many weights then tie: among weights within half a
    point of the best, the one closest to 0.5 wins, and w is kept in [0.2, 0.8] so the anomaly layer always counts.
    A new attack cannot be in the validation data, and it is exactly the case where Layer 2 must still raise the score."""
    sa, sb = scores(det.model, X_attack_val), scores(det.model, X_benign_val)
    res = []
    for w in grid:
        ra, rb = risk_score(sa["pb"], sa["s2"], det.cal_s2, w), risk_score(sb["pb"], sb["s2"], det.cal_s2, w)
        thr = np.quantile(rb, 1 - C.ALPHA)
        res.append((float((ra > thr).mean()), float(w)))
    top = max(r for r, _ in res)
    ok = [w for r, w in res if r >= top - 0.005]
    w = min(ok, key=lambda v: abs(v - 0.5))
    return w, top
