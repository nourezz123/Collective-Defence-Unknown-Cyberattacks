"""Curious coordinator: rebuild a member's flows from its shared update (gradient matching, Zhu et al. 2019),
then repeat the attack against DP-SGD updates. Layer-1 MLP only; the attacker is assumed to know the labels."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def _params(model):
    return [p.detach().clone() for p in model.clf.parameters()]


def _mlp(p, x):
    h = F.relu(x @ p[0].T + p[1])
    h = F.relu(h @ p[2].T + p[3])
    return h @ p[4].T + p[5]


def observed_update(p0, x, y, lr, steps, dp=None):
    """What the coordinator sees after `steps` local SGD steps. dp=dict(clip, sigma) adds per-sample clipping + Gaussian noise."""
    p = [t.clone() for t in p0]
    for _ in range(steps):
        if dp is None:
            q = [t.clone().requires_grad_(True) for t in p]
            g = torch.autograd.grad(F.cross_entropy(_mlp(q, x), y), q)
        else:
            per = []
            for i in range(len(x)):
                q = [t.clone().requires_grad_(True) for t in p]
                gi = torch.autograd.grad(F.cross_entropy(_mlp(q, x[i:i + 1]), y[i:i + 1]), q)
                nrm = torch.sqrt(sum((a ** 2).sum() for a in gi))
                per.append([a * min(1.0, dp["clip"] / float(nrm + 1e-12)) for a in gi])
            g = [torch.stack([per[i][j] for i in range(len(x))]).mean(0)
                 + torch.randn_like(p[j]) * dp["sigma"] * dp["clip"] / len(x) for j in range(len(p))]
        p = [a - lr * b for a, b in zip(p, g)]
    return [a - b for a, b in zip(p, p0)]


def _unrolled(p0, x, y, lr, steps):
    p = [t.clone().requires_grad_(True) for t in p0]
    cur = p
    for _ in range(steps):
        g = torch.autograd.grad(F.cross_entropy(_mlp(cur, x), y), cur, create_graph=True)
        cur = [a - lr * b for a, b in zip(cur, g)]
    return [a - b for a, b in zip(cur, p0)]


def reconstruct(model, X, y, X_pool, steps=1, lr=0.05, dp=None, iters=300, seed=0):
    """Return mean absolute error of the rebuilt flows, and of a random-benign-flow guess (the baseline)."""
    torch.manual_seed(seed)
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    p0 = _params(model)
    target = observed_update(p0, X, y, lr, steps, dp)
    xr = torch.randn_like(X).requires_grad_(True)
    opt = torch.optim.Adam([xr], lr=0.1)
    for _ in range(iters):
        opt.zero_grad()
        upd = _unrolled(p0, xr, y, lr, steps)
        sum(((u - t) ** 2).sum() for u, t in zip(upd, target)).backward()
        opt.step()
    xr = xr.detach()
    r, c = linear_sum_assignment(torch.cdist(xr, X).numpy())
    err = float((xr[r] - X[c]).abs().mean())
    pool = torch.as_tensor(X_pool)
    gen = torch.Generator().manual_seed(seed)
    guess = np.mean([float((pool[torch.randint(len(pool), (len(X),), generator=gen)] - X).abs().mean()) for _ in range(20)])
    return dict(err_rec=err, err_guess=float(guess), ratio=err / guess, rebuilt=xr[r].numpy(), real=X[c].numpy())


def leak_from_gradient(model, X, y, X_pool, lr=0.05, dp=None, seed=0):
    """The direct attack on one shared gradient step. For a unit of the first layer, dW = delta * x and db = delta, so dW / db is
    the input flow itself when one flow dominates that unit. No optimisation is needed, which makes it much stronger than
    gradient matching on small batches. Every candidate (one per unit, plus their best mix) is scored against its nearest real flow;
    the guess gets the SAME number of tries, drawn from real benign flows."""
    torch.manual_seed(seed)
    X, y, pool = torch.as_tensor(X), torch.as_tensor(y), torch.as_tensor(X_pool)
    upd = observed_update(_params(model), X, y, lr, 1, dp); W, b = upd[0], upd[1]
    k = b.abs() > 1e-12
    cand = torch.cat([W[k] / b[k][:, None], ((W * b[:, None]).sum(0) / (b ** 2).sum().clamp(min=1e-30))[None]])
    mae = lambda c: torch.cdist(c, X, p=1) / X.shape[1]
    d = mae(cand); i, j = divmod(int(d.argmin()), len(X))
    guess = mae(pool[torch.randint(len(pool), (len(cand),))])
    return dict(err=float(d.min()), guess=float(guess.min()), rebuilt=cand[i].numpy(), mix=cand[-1].numpy(), real=X[j].numpy())
