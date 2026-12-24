"""Two-layer detector: Layer 1 names known families (MLP), Layer 2 flags the unknown (autoencoder trained on
benign traffic). Conformal thresholds give each organisation its own fixed false-alarm rate."""
import copy, math
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import config as C

torch.set_num_threads(C.THREADS)
K = len(C.CLASSES)
_SIGMA_CACHE = {}


def _opacus():
    """Import Opacus. Version 1.6 looks for DTensor where PyTorch 2.6 and later keep it; older versions have the same class one module away."""
    import torch.distributed.tensor as t
    if not hasattr(t, "DTensor"):
        from torch.distributed._tensor import DTensor
        t.DTensor = DTensor
    import opacus
    return opacus



class Scaler:
    """Signed log transform, then standardise with the organisation's OWN benign statistics (never shared)."""
    @staticmethod
    def _l(X):
        return np.sign(X) * np.log1p(np.abs(X))

    def fit(self, X):
        Xl = self._l(X.astype(np.float64))
        self.mu, self.sd = Xl.mean(0), Xl.std(0)
        self.sd = np.where(self.sd < 1e-3, 1.0, self.sd)
        return self

    def transform(self, X):
        return np.clip((self._l(X.astype(np.float64)) - self.mu) / self.sd, -10, 10).astype(np.float32)


class Detector(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, K))
        self.ae = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 8), nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(self, x):
        return self.clf(x), self.ae(x)


def _loss(m, xb, yb, w):
    logits, rec = m(xb)
    ce = F.cross_entropy(logits, yb, weight=w, reduction="none")
    mse = ((rec - xb) ** 2).mean(1)
    return (ce + (yb == 0).float() * mse).mean()


def dp_sigma(eps, n, bs, total_epochs, delta=1e-5):
    """Noise multiplier that reaches (eps, delta) after total_epochs of DP-SGD (Opacus RDP accountant)."""
    key = (eps, n, bs, total_epochs)
    if key not in _SIGMA_CACHE:
        _opacus()
        from opacus.accountants.utils import get_noise_multiplier
        _SIGMA_CACHE[key] = get_noise_multiplier(target_epsilon=eps, target_delta=delta,
                                                 sample_rate=min(1.0, bs / n), epochs=total_epochs)
    return _SIGMA_CACHE[key]


def local_train(model, X, y, epochs=1, lr=None, bs=None, mu=0.0, dp=None, seed=0, label_flip=0.0):
    """Train a copy of `model` on (X, y). dp = dict(eps, clip, total_epochs) switches on DP-SGD (Opacus)."""
    lr = C.LR if lr is None else lr; bs = C.BS if bs is None else bs
    torch.manual_seed(seed)
    m = copy.deepcopy(model); m.train()
    X = torch.as_tensor(X); y = torch.as_tensor(y).clone()
    if label_flip > 0:                                  # malicious member: flip benign <-> attack labels
        g = torch.Generator().manual_seed(seed)
        sel = torch.rand(len(y), generator=g) < label_flip
        y[sel] = torch.where(y[sel] == 0, torch.randint(1, K, (int(sel.sum()),), generator=g), torch.zeros_like(y[sel]))
    cnt = torch.bincount(y, minlength=K).float()
    present = (cnt > 0).sum().clamp(min=1)
    w = torch.where(cnt > 0, (cnt.sum() / (cnt.clamp(min=1) * present)) ** 0.5, torch.ones_like(cnt))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    if dp:
        PrivacyEngine = _opacus().PrivacyEngine
        from torch.utils.data import DataLoader, TensorDataset
        sigma = dp_sigma(dp["eps"], len(X), bs, dp["total_epochs"])
        loader = DataLoader(TensorDataset(X, y), batch_size=bs, shuffle=True)
        m, opt, loader = PrivacyEngine().make_private(module=m, optimizer=opt, data_loader=loader,
                                                      noise_multiplier=sigma, max_grad_norm=dp["clip"], poisson_sampling=True)
        for _ in range(epochs):
            for xb, yb in loader:
                if len(xb) == 0:
                    continue
                opt.zero_grad(); _loss(m, xb, yb, w).backward(); opt.step()
        return m._module
    ref = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            loss = _loss(m, X[idx], y[idx], w)
            if ref is not None:
                loss = loss + mu / 2 * sum(((p - q) ** 2).sum() for p, q in zip(m.parameters(), ref))
            opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def scores(model, X, bs=16384):
    model.eval()
    X = torch.as_tensor(X)
    s1, s2, pb, pred = [], [], [], []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        logits, rec = model(xb)
        p = torch.softmax(logits, 1)
        s1.append(1 - p[:, 0]); pb.append(p[:, 0]); pred.append(p.argmax(1)); s2.append(((rec - xb) ** 2).mean(1))
    cat = lambda l: torch.cat(l).numpy() if l else np.zeros(0)
    return dict(s1=cat(s1), s2=cat(s2), pb=cat(pb), pred=cat(pred))


def conformal_tau(s, alpha):
    """tau = k-th smallest benign calibration score, k = ceil((n+1)(1-alpha)). inf if n is too small."""
    n = len(s); k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.sort(s)[k - 1])


class OrgDetector:
    """A trained model plus this organisation's own thresholds (alpha/2 per layer => total <= alpha)."""
    def __init__(self, model, calib_X, alpha=C.ALPHA, calib_filter=None):
        self.model, self.alpha = model, alpha
        sc = scores(model, calib_X)
        if calib_filter is not None:
            keep = calib_filter(sc)
            sc = {k: v[keep] for k, v in sc.items()}
        self.t1, self.t2 = conformal_tau(sc["s1"], alpha / 2), conformal_tau(sc["s2"], alpha / 2)
        self.cal_s2 = np.sort(sc["s2"])

    def alert(self, X):
        sc = scores(self.model, X)
        return (sc["s1"] > self.t1) | (sc["s2"] > self.t2), sc

    def rate(self, X):
        return float(self.alert(X)[0].mean()) if len(X) else float("nan")

    def rate_layers(self, X):
        sc = scores(self.model, X)
        return float((sc["s1"] > self.t1).mean()), float((sc["s2"] > self.t2).mean())


@dataclass
class OrgState:
    name: str
    network: str
    scaler: Scaler
    Xtr: np.ndarray
    ytr: np.ndarray
    Xcal: np.ndarray
    Xte_ben: np.ndarray
    test_att: dict = field(default_factory=dict)


def build_orgs(parts, feat_cols, hidden=None):
    """Scaled arrays per organisation. `hidden` family is removed from all training data."""
    orgs = {}
    for o, df in parts.items():
        tr = df[df.split == "train"]
        sc = Scaler().fit(tr[tr.family == "benign"][feat_cols].to_numpy(np.float32))
        tr = tr[tr.family != hidden] if hidden else tr
        te = df[df.split == "test"]
        orgs[o] = OrgState(
            o, C.ORG_NETWORK[o], sc,
            sc.transform(tr[feat_cols].to_numpy(np.float32)),
            tr.family.map(C.CIDX).to_numpy(np.int64),
            sc.transform(df[(df.split == "calib")][feat_cols].to_numpy(np.float32)),
            sc.transform(te[te.family == "benign"][feat_cols].to_numpy(np.float32)),
            {f: sc.transform(g[feat_cols].to_numpy(np.float32)) for f, g in te[te.family != "benign"].groupby("family")})
    return orgs


# ---- on-disk cache of the scaled arrays: every worker process memory-maps the same files, so six parallel workers
# ---- do not each hold a copy of the 1 GB of flow tables
_CACHE = C.PROC / "orgcache"


def cache_orgs(parts, feat_cols):
    import pickle, json
    _CACHE.mkdir(parents=True, exist_ok=True)
    orgs = build_orgs(parts, feat_cols)
    for o, x in orgs.items():
        np.save(_CACHE / f"{o}_Xtr.npy", x.Xtr); np.save(_CACHE / f"{o}_ytr.npy", x.ytr)
        np.save(_CACHE / f"{o}_Xcal.npy", x.Xcal); np.save(_CACHE / f"{o}_Xte_ben.npy", x.Xte_ben)
        for f, a in x.test_att.items():
            np.save(_CACHE / f"{o}_att_{f}.npy", a)
        pickle.dump(x.scaler, open(_CACHE / f"{o}_scaler.pkl", "wb"))
    stamp = (C.PARTS / "hitpool.parquet").stat().st_mtime
    json.dump(dict(cols=list(feat_cols), stamp=stamp), open(_CACHE / "meta.json", "w"))
    return orgs


def get_orgs(hidden=None, parts=None, feat_cols=None):
    """Scaled organisations from the cache (built on first use). A hidden family is dropped from the training rows."""
    import pickle, json
    meta = _CACHE / "meta.json"
    stamp = (C.PARTS / "hitpool.parquet").stat().st_mtime
    if not meta.exists() or json.load(open(meta))["stamp"] != stamp:
        if parts is None or feat_cols is None:
            raise RuntimeError("org cache missing or stale: run notebook 01 (or scripts/run_full.py prepare) first")
        cache_orgs(parts, feat_cols)
    orgs = {}
    for o in C.ORGS:
        ytr = np.load(_CACHE / f"{o}_ytr.npy")
        Xtr = np.load(_CACHE / f"{o}_Xtr.npy", mmap_mode="r")
        if hidden:
            keep = np.flatnonzero(ytr != C.CIDX[hidden]); Xtr, ytr = np.ascontiguousarray(Xtr[keep]), ytr[keep]
        att = {p.stem.split("_att_")[1]: np.load(p, mmap_mode="r") for p in _CACHE.glob(f"{o}_att_*.npy")}
        orgs[o] = OrgState(o, C.ORG_NETWORK[o], pickle.load(open(_CACHE / f"{o}_scaler.pkl", "rb")), Xtr, ytr,
                           np.load(_CACHE / f"{o}_Xcal.npy", mmap_mode="r"), np.load(_CACHE / f"{o}_Xte_ben.npy", mmap_mode="r"), att)
    return orgs


def macro_f1(y_true, y_pred):
    """Macro-F1 over the classes that exist in this organisation's test data. (Averaging also over classes that are
    only ever *predicted* would count every false alarm into an absent class as an extra zero.)"""
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, labels=sorted(set(np.asarray(y_true).tolist())), average="macro", zero_division=0))


def finalize(global_model, org, extra=None, epochs=1, lr=5e-4, seed=0, dp=None):
    """Each member fine-tunes the shared model for one epoch on its own data, then sets its own thresholds."""
    X, y = org.Xtr, org.ytr
    if extra is not None:
        X, y = np.concatenate([X, extra[0]]), np.concatenate([y, extra[1]])
    m = local_train(global_model, X, y, epochs=epochs, lr=lr, seed=seed, dp=dp) if epochs else copy.deepcopy(global_model)
    return OrgDetector(m, org.Xcal)
