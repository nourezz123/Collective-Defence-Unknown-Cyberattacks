"""Federated training with signed updates and robust aggregation."""
import copy
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidSignature
import config as C
from .models import local_train


# ---------- signatures (authenticity) ----------
def update_bytes(vec: torch.Tensor, org: str, rnd: int) -> bytes:
    return org.encode() + int(rnd).to_bytes(4, "big") + vec.detach().cpu().numpy().astype("<f4").tobytes()


def make_keys(names):
    return {n: Ed25519PrivateKey.generate() for n in names}


class Coordinator:
    """Checks a digital signature over (update, member id, round) and refuses replayed rounds."""
    def __init__(self, keys):
        self.pub = {n: k.public_key() for n, k in keys.items()}
        self.last = {}
        self.rejected = {"forged": 0, "altered": 0, "replayed": 0}

    def accept(self, org, rnd, vec, sig, claim=None):
        if rnd <= self.last.get(org, -1):
            self.rejected["replayed"] += 1; return False
        try:
            self.pub[org].verify(sig, update_bytes(vec, org, rnd))
        except InvalidSignature:
            self.rejected["forged"] += 1; return False
        self.last[org] = rnd
        return True


# ---------- aggregation ----------
def aggregate(D, w, method="fedavg", f=1):
    """D: (n_members, n_params) updates. methods: fedavg | clip | median | multikrum | clip+median | clip+multikrum"""
    clip = method.startswith("clip")
    base = method.split("+")[1] if "+" in method else ("fedavg" if method == "clip" else method)
    if clip:
        nr = D.norm(dim=1)
        D = D * torch.clamp(nr.median() / (nr + 1e-12), max=1.0).unsqueeze(1)
    if base == "fedavg":
        return (D * w[:, None]).sum(0) / w.sum()
    if base == "median":
        s = D.sort(0).values; n = len(D)
        return (s[(n - 1) // 2] + s[n // 2]) / 2
    if base == "multikrum":
        n = len(D); dist = torch.cdist(D, D) ** 2; k = max(n - f - 2, 1)
        sc = torch.stack([torch.cat([dist[i, :i], dist[i, i + 1:]]).sort().values[:k].sum() for i in range(n)])
        return D[sc.argsort()[:max(n - f, 1)]].mean(0)
    raise ValueError(method)


def tamper(delta, mode):
    """Malicious member: reversed or scaled update (label flipping happens in local_train)."""
    return {"reverse": -delta, "scale": delta * 20.0}.get(mode, delta)


def federated_rounds(model, orgs, rounds, local_epochs=1, method="fedavg", mu=0.0, dp=None, malicious=None,
                     extra=None, rnd0=0, keys=None, coord=None, seed=0, lr=None, callback=None):
    """Run `rounds` of federated training. extra={org:(X,y)} adds labelled flows to one member (the first victim).
    malicious=dict(org=..., mode='reverse'|'scale'|'flip')."""
    model = copy.deepcopy(model)
    keys = keys or make_keys(list(orgs)); coord = coord or Coordinator(keys)
    log = []
    for r in range(rounds):
        g = p2v(model.parameters()).detach().clone()
        D, W = [], []
        for o, org in orgs.items():
            X, y = org.Xtr, org.ytr
            if extra and o in extra:
                X, y = np.concatenate([X, extra[o][0]]), np.concatenate([y, extra[o][1]])
            bad = malicious if (malicious and malicious["org"] == o) else None
            loc = local_train(model, X, y, epochs=local_epochs, lr=lr, mu=mu, dp=dp,
                              seed=seed + 100 * (rnd0 + r) + C.ORGS.index(o),
                              label_flip=0.5 if bad and bad["mode"] == "flip" else 0.0)
            delta = p2v(loc.parameters()).detach() - g
            if bad:
                delta = tamper(delta, bad["mode"])
            sig = keys[o].sign(update_bytes(delta, o, rnd0 + r))
            if coord.accept(o, rnd0 + r, delta, sig):
                D.append(delta); W.append(float(len(X)))
        agg = aggregate(torch.stack(D), torch.tensor(W), method) if D else torch.zeros_like(g)
        v2p(g + agg, model.parameters())
        log.append(dict(round=rnd0 + r, accepted=len(D)))
        if callback:
            callback(model, r)
    return model, log
