"""Host behaviour over time: what did the source host do in the past 1 and 5 minutes?
Windows look backwards only (flows strictly before the current one), so no future information leaks in."""
import numpy as np
import pandas as pd
import config as C

try:
    from numba import njit
except Exception:                                   # slow but correct fallback
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

STATS = ["nflows", "ndst", "nports", "fail", "cv"]


@njit(cache=True)
def _window_feats(t, dst, port, fail, W, nd, npt):
    n = len(t)
    out = np.zeros((n, 5), np.float32)
    dcnt = np.zeros(nd, np.int32)
    pcnt = np.zeros(npt, np.int32)
    g = np.zeros(n); cg = np.zeros(n); cg2 = np.zeros(n)
    for j in range(1, n):
        g[j] = t[j] - t[j - 1]
    s = 0.0; s2 = 0.0
    for j in range(n):
        s += g[j]; s2 += g[j] * g[j]; cg[j] = s; cg2[j] = s2
    nd_d = 0; np_d = 0; fsum = 0; lo = 0
    for i in range(n):
        while lo < i and t[lo] <= t[i] - W:
            d = dst[lo]; dcnt[d] -= 1
            if dcnt[d] == 0:
                nd_d -= 1
            p = port[lo]; pcnt[p] -= 1
            if pcnt[p] == 0:
                np_d -= 1
            fsum -= fail[lo]; lo += 1
        m = i - lo
        if m > 0:
            out[i, 0] = m; out[i, 1] = nd_d; out[i, 2] = np_d; out[i, 3] = fsum / m
            c = m - 1
            if c >= 2:
                mean = (cg[i - 1] - cg[lo]) / c
                var = (cg2[i - 1] - cg2[lo]) / c - mean * mean
                if var < 0:
                    var = 0.0
                out[i, 4] = min(np.sqrt(var) / (mean + 1.0), 50.0)
        d = dst[i]
        if dcnt[d] == 0:
            nd_d += 1
        dcnt[d] += 1
        p = port[i]
        if pcnt[p] == 0:
            np_d += 1
        pcnt[p] += 1
        fsum += fail[i]
    return out


def host_features(df: pd.DataFrame, group_cols=("src",), windows=C.WINDOWS, prefix="hs"):
    """Return a DataFrame (same index as df) with 5 statistics per window.
    group_cols=('src',) is per source host; ('src','dst') is per source-destination pair."""
    t_all = df["ts"].to_numpy(np.float64)
    dst_all = df["dst"].to_numpy(np.int64)
    port_all = np.clip(df["Dst Port"].to_numpy(np.float64), 0, 65535).astype(np.int64)
    fail_all = ((df["Total Bwd packets"].to_numpy() == 0) | (df["RST Flag Count"].to_numpy() > 0)).astype(np.int32)
    gid = df.groupby(list(group_cols), sort=False).ngroup().to_numpy()
    order = np.lexsort((t_all, gid))
    gs = gid[order]
    bounds = np.flatnonzero(np.diff(gs)) + 1
    starts = np.r_[0, bounds]; ends = np.r_[bounds, len(gs)]
    res = np.zeros((len(df), 5 * len(windows)), np.float32)
    for a, b in zip(starts, ends):
        idx = order[a:b]
        _, dloc = np.unique(dst_all[idx], return_inverse=True)
        _, ploc = np.unique(port_all[idx], return_inverse=True)
        for k, W in enumerate(windows):
            res[idx, 5 * k:5 * k + 5] = _window_feats(t_all[idx], dloc.astype(np.int64), ploc.astype(np.int64),
                                                      fail_all[idx], float(W), int(dloc.max()) + 1, int(ploc.max()) + 1)
    names = [f"{prefix}_{W}s_{s}" for W in windows for s in STATS]
    return pd.DataFrame(res, columns=names, index=df.index)


def add_host_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-host and per-(source, destination) windows, as in the methodology (gateway check)."""
    parts = [df, host_features(df, ("src",), prefix="hs"), host_features(df, ("src", "dst"), prefix="hp")]
    return pd.concat(parts, axis=1)


def host_feature_columns(df):
    return [c for c in df.columns if c.startswith(("hs_", "hp_"))]
