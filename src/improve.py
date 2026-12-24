"""Experiment 8: can the weak points of experiments 1-7 be fixed? Every fix lives here, so the code of experiments 1-7 is unchanged.

  spread_report   the victim reports flows taken over the whole incident, not its first burst
  Detector2       the attack that was reported gets its own alarm threshold (total false-alarm budget unchanged)
  Detector3       the shared model and, with 10% of the Layer 1 budget, the member's own model raise the alarm; the own model names known attacks
  OwnModel        a larger own model with rank-based inputs, against XGBoost on known attacks
  Guard           two tests on every update: size, and damage to the other members' normal traffic
  dp_train        the same DP-SGD guarantee, with a clipping limit and batch size that keep the signal of rare attacks
"""
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p
import config as C
from .models import Detector, OrgDetector, K, local_train, dp_sigma, scores, conformal_tau, macro_f1
from .federated import aggregate, tamper, make_keys, update_bytes, Coordinator

NOISE_OLD = dict(eps=3, clip=1.0, bs=512, lr=2e-3)       # the setting of experiments 5 and 7
NOISE_NEW = dict(eps=3, clip=32.0, bs=8192, lr=2e-2, last=3)     # same epsilon and delta; the last three shared models are averaged
ROUND1 = (5, 6, 7)                                       # first confirmation: lr 3e-2, no averaging, a third "direction" test, harm limit 0.5
ROUND2 = (8, 9, 10)                                      # second confirmation: Detector2 only, names from the small own model (6 of 7 targets met)
FRESH = (11, 12, 13)                                     # last confirmation: not used to choose any fix


# ------------------------------------------------------------------ report and threshold
def spread_report(pool, org, cols, hidden, n=200):
    """n confirmed flows spaced evenly over the victim's incident, repeated to about 10% of its data as in experiment 3."""
    p = pool[(pool.network == org.network) & (pool.family == hidden)].sort_values("ts")
    p = p.iloc[np.unique(np.linspace(0, len(p) - 1, min(n, len(p))).astype(int))]
    X = org.scaler.transform(p[cols].to_numpy(np.float32))
    rep = int(min(C.HIT_MAXREP, max(1, C.HIT_FRAC * len(org.Xtr) / len(p))))
    return np.tile(X, (rep, 1)), np.full(len(p) * rep, C.CIDX[hidden])


class Detector2(OrgDetector):
    """A member's detector after a report: 20% of the Layer 1 false-alarm budget goes to a threshold for the reported attack only."""
    def __init__(self, model, cal, reported, alpha=C.ALPHA, share=0.2):
        super().__init__(model, cal, alpha)
        self.j = C.CIDX[reported]
        self.t1 = conformal_tau(scores(model, cal)["s1"], alpha / 2 * (1 - share))
        self.tj = conformal_tau(self.odds(cal), alpha / 2 * share)

    @torch.no_grad()
    def odds(self, X):
        self.model.eval()
        out = [self.model.clf(torch.as_tensor(np.asarray(X[i:i + 16384]))) for i in range(0, len(X), 16384)]
        return torch.cat([l[:, self.j] - l[:, 0] for l in out]).numpy()

    def alert(self, X):
        a, s = super().alert(X)
        return a | (self.odds(X) > self.tj), s


class Detector3(OrgDetector):
    """The final detector of a member. Alarm budget (1% in total): 0.5% for Layer 2 of the shared model, and of the other 0.5% (Layer 1)
    20% for the reported attack, 10% for the member's own model, the rest for the shared model. The own model names the attack."""
    def __init__(self, model, own, cal, reported=None, alpha=C.ALPHA, share=0.2, own_share=0.1, own_cal=None):
        super().__init__(model, cal, alpha); self.own, self.j = own, None if reported is None else C.CIDX[reported]
        used = own_share + (share if reported else 0.0); self.t1 = conformal_tau(scores(model, cal)["s1"], alpha / 2 * (1 - used))
        self.to = conformal_tau(1 - (own.prob(cal) if own_cal is None else own_cal)[:, 0], alpha / 2 * own_share)
        self.tj = conformal_tau(Detector2.odds(self, cal), alpha / 2 * share) if reported else np.inf

    def alert(self, X, own_prob=None):
        a, s = super().alert(X); p = self.own.prob(X) if own_prob is None else own_prob
        a = a | (1 - p[:, 0] > self.to)
        if self.j is not None:
            a = a | (Detector2.odds(self, X) > self.tj)
        return a, dict(s, name=np.where(a, p.argmax(1), 0))


# ------------------------------------------------------------------ privacy noise
def _class_weights(y):
    cnt = torch.bincount(y, minlength=K).float(); present = (cnt > 0).sum().clamp(min=1)
    return torch.where(cnt > 0, (cnt.sum() / (cnt.clamp(min=1) * present)) ** 0.5, torch.ones_like(cnt))


def clipped_sum(m, xb, yb, w, clip):
    """Sum over the batch of per-sample gradients, each clipped to `clip`. For a linear layer the gradient of sample i is the outer
    product of its input a_i and its output gradient d_i, so its squared norm is |d_i|^2 (|a_i|^2 + 1) and no loop is needed."""
    A, O, lin = [], [], [x for x in m.modules() if isinstance(x, nn.Linear)]

    def hook(layer, inp, out):
        A.append(inp[0].detach()); O.append(out)
    hs = [l.register_forward_hook(hook) for l in lin]
    logits, rec = m(xb)
    for h in hs:
        h.remove()
    loss = (F.cross_entropy(logits, yb, weight=w, reduction="none") + (yb == 0).float() * ((rec - xb) ** 2).mean(1)).sum()
    D = torch.autograd.grad(loss, O)
    nrm = torch.sqrt(sum((d ** 2).sum(1) * ((a ** 2).sum(1) + 1) for a, d in zip(A, D)))
    c = torch.clamp(clip / (nrm + 1e-12), max=1.0); g = {}
    for l, a, d in zip(lin, A, D):
        dc = d * c[:, None]; g[id(l.weight)] = dc.T @ a; g[id(l.bias)] = dc.sum(0)
    return [g[id(p)] for p in m.parameters()], nrm


def dp_train(model, X, y, dp, total_epochs, seed=0):
    """One pass of DP-SGD (Poisson sampling, per-sample clipping, Gaussian noise). Same accountant as Opacus in experiments 5 and 7."""
    torch.manual_seed(seed); m = copy.deepcopy(model); m.train()
    X, y = torch.as_tensor(np.asarray(X)), torch.as_tensor(y); n, bs = len(X), dp["bs"]; w = _class_weights(y)
    sigma = dp_sigma(dp["eps"], n, bs, total_epochs); opt = torch.optim.Adam(m.parameters(), lr=dp["lr"])
    for _ in range(max(1, round(n / bs))):
        ix = torch.nonzero(torch.rand(n) < bs / n)[:, 0]
        if len(ix) == 0:
            continue
        g, _ = clipped_sum(m, X[ix], y[ix], w, dp["clip"])
        for p, gi in zip(m.parameters(), g):
            p.grad = (gi + torch.randn_like(gi) * sigma * dp["clip"]) / bs
        opt.step()
    return m


# ------------------------------------------------------------------ malicious member
class Guard:
    """Two tests on every signed update; a member that fails one is left out for the rest of the training.
    1 size: more than `limit` times the median update.
    2 normal traffic: with the update applied, EVERY other member sees its own normal flows called attacks (mean cross-entropy > `harm`).
    Needs at least three members. A reversed update is caught here in the first round; one that starts later is not covered.
    (A third test, the direction of the autoencoder part, never caught a bad member first and dropped honest ones, so it was removed.)"""
    def __init__(self, model, orgs, limit=5.0, harm=0.8, n=4000):
        self.limit, self.harm = limit, harm; self.out, self.tmpl = {}, copy.deepcopy(model)
        self.ben = {o: torch.as_tensor(np.asarray(x.Xcal[np.linspace(0, len(x.Xcal) - 1, n).astype(int)])) for o, x in orgs.items()}

    @torch.no_grad()
    def damage(self, vec, X):
        v2p(vec, self.tmpl.parameters()); self.tmpl.eval()
        return float(F.cross_entropy(self.tmpl.clf(X), torch.zeros(len(X), dtype=torch.long), reduction="none").clamp(max=20).mean())

    def __call__(self, g, D, names):
        nr = torch.stack([d.norm() for d in D]); live = [i for i, o in enumerate(names) if o not in self.out]; med = nr[live].median()
        for i in live:
            if nr[i] > self.limit * med:
                self.out[names[i]] = "size"
        live = [i for i in live if names[i] not in self.out]
        if len(live) > 2:
            harm = {i: min(self.damage(g + D[i] * min(1.0, float(med / nr[i])), self.ben[names[k]]) for k in live if k != i) for i in live}
            for i in live:
                if harm[i] > self.harm:
                    self.out[names[i]] = "normal traffic"
        return [i for i in live if names[i] not in self.out]


def train_group(orgs, d, seed, report=None, bad=None, mode="reverse", guard=False, dp=None, start=None, first=0, last=None, released=None):
    """Federated rounds first..last-1 for one group. report={org:(X,y)} joins the victim's data after the first ROUNDS_PRE rounds.
    bad/mode: a member whose update is reversed, scaled 20x, or trained with half its labels wrong. Every update is signed and checked."""
    total = C.ROUNDS_PRE + C.ROUNDS_POST; last = total if last is None else last
    torch.manual_seed(seed); m = Detector(d) if start is None else copy.deepcopy(start)
    G = Guard(m, orgs) if guard else None; tail = []; keys = make_keys(list(orgs)); coord = Coordinator(keys)
    for r in range(first, last):
        g = p2v(m.parameters()).detach().clone(); D, W, names = [], [], []
        for o, org in orgs.items():
            X, y = org.Xtr, org.ytr
            if report and o in report and r >= C.ROUNDS_PRE:
                X, y = np.concatenate([X, report[o][0]]), np.concatenate([y, report[o][1]])
            sd = seed + 100 * r + C.ORGS.index(o)
            if o == bad and mode == "flip":
                rg = np.random.default_rng(sd); y = np.array(y); s = rg.random(len(y)) < 0.5
                y[s] = np.where(y[s] == 0, rg.integers(1, K, s.sum()), 0)
            loc = dp_train(m, X, y, dp, total, seed=sd) if dp else local_train(m, X, y, epochs=1, seed=sd)
            u = p2v(loc.parameters()).detach() - g
            if o == bad and mode != "flip":
                u = tamper(u, mode)
            if coord.accept(o, r, u, keys[o].sign(update_bytes(u, o, r))):
                D.append(u); W.append(float(len(X))); names.append(o)
        keep = G(g, D, names) if G else list(range(len(D)))
        v2p(g + aggregate(torch.stack([D[i] for i in keep]), torch.tensor([W[i] for i in keep])), m.parameters())
        tail.append(p2v(m.parameters()).detach().clone())
    if released is not None:                                           # the shared model after each round (used by src/evidence.py)
        released += tail
    if dp and dp.get("last", 1) > 1 and last == total:                 # uses only models that were already released, so it costs no privacy
        v2p(torch.stack(tail[-dp["last"]:]).mean(0), m.parameters())
    return m, (dict(G.out) if G else {})


# ------------------------------------------------------------------ the experiment
def fix_job(orgs, cols, hitpool, hidden, seed, hit_n=200):
    """One hidden family and one run: the members of the victim's network before and after the fixes, a bad member, noise, and all of it together."""
    from .experiments import VICTIM, hit_flows, _known_test
    from .privacy import leak_from_gradient
    v = VICTIM[hidden]; d = len(cols); near = {o: x for o, x in orgs.items() if x.network == orgs[v].network}
    others = [o for o in near if o != v and hidden in near[o].test_att]; bad = [o for o in near if o != v][seed % 2]
    burst = hit_flows(hitpool, orgs, cols, hidden, v, hit_n); spread = {v: spread_report(hitpool, orgs[v], cols, hidden, hit_n)}
    rows = []
    torch.manual_seed(seed)
    own = {o: local_train(Detector(d), near[o].Xtr, near[o].ytr, epochs=C.ROUNDS_PRE + C.ROUNDS_POST, seed=seed) for o in others}

    big = {o: OwnModel(near[o].Xtr, near[o].ytr, seed) for o in others}; data = {}
    for o in others:                                                   # the own model never changes, so its output is computed once
        org = near[o]; Xt, yt = _known_test(org, o, hidden); data[o] = dict(cal=org.Xcal, ben=org.Xte_ben, hid=org.test_att[hidden], known=Xt, yt=yt)
        data[o].update({"p_" + k: big[o].prob(data[o][k]) for k in ("cal", "ben", "hid", "known")})

    def test(arm, model, final=False, reported=False, attack="none", check=False, noise="none", dropped=None, skip=None):
        for o in others:
            if o == skip:
                continue
            z = data[o]; m = own[o] if model is None else model
            det = Detector3(m, big[o], z["cal"], hidden if reported else None, own_cal=z["p_cal"]) if final else OrgDetector(m, z["cal"])
            alert = lambda k: det.alert(z[k], z["p_" + k])[0] if final else det.alert(z[k])[0]
            alarm = alert("known"); name = lambda pred: macro_f1(z["yt"], np.where(alarm, pred, 0))
            rows.append(dict(hidden=hidden, seed=seed, org=o, bad=bad, arm=arm, attack=attack, check=check, noise=noise, detection=float(alert("hid").mean()),
                             false_alarm=float(alert("ben").mean()), f1_model_names=name(scores(m, z["known"])["pred"]), f1_own_names=name(z["p_known"].argmax(1)),
                             dropped=" ".join(f"{a}:{b}" for a, b in (dropped or {}).items())))
        print(hidden, seed, arm, attack, check, noise, [round(100 * r["detection"]) for r in rows[-2:]], [round(r["f1_own_names"], 2) for r in rows[-2:]], dropped or "", flush=True)

    test("alone", None)
    g0, _ = train_group(near, d, seed, last=C.ROUNDS_PRE)
    post = lambda rep: train_group(near, d, seed, rep, start=g0, first=C.ROUNDS_PRE)[0]
    test("shared, before the fixes", post(burst)); test("shared, no report", post(None), True); test("shared, fixed", post(spread), True, True)
    m, out = train_group(near, d, seed, spread, guard=True); test("shared, fixed", m, True, True, check=True, dropped=out)
    same = None                                                        # once the bad member is out in round 1, the rest of the training does not depend on its attack
    for mode in ("reverse", "scale", "flip"):
        m, _ = train_group(near, d, seed, spread, bad, mode, False); test("shared, fixed", m, True, True, mode, False, skip=bad)
        first_round = train_group(near, d, seed, spread, bad, mode, True, last=1)[1]
        if same is None or set(first_round) != {bad}:
            m, out = train_group(near, d, seed, spread, bad, mode, True)
            same = m if set(first_round) == {bad} and set(out) == {bad} else same
        else:
            m, out = same, first_round
        test("shared, fixed", m, True, True, mode, True, dropped=out, skip=bad)
    for name, dp in (("old", NOISE_OLD), ("new", NOISE_NEW)):
        m, _ = train_group(near, d, seed, spread, dp=dp); test("shared, fixed", m, True, True, noise=name)
    m, out = train_group(near, d, seed, spread, bad, "reverse", True, NOISE_NEW); test("everything on", m, True, True, "reverse", True, "new", out, bad)

    leak = []; org = near[v]; pool = np.asarray(org.Xtr[org.ytr == 0][:2000]); rng = np.random.default_rng(seed)      # the direct spy attack on the new noise
    dp = dict(clip=NOISE_NEW["clip"], sigma=dp_sigma(NOISE_NEW["eps"], len(org.Xtr), NOISE_NEW["bs"], C.ROUNDS_PRE + C.ROUNDS_POST))
    for n, reps in ((1, 40), (4, 20), (16, 12), (64, 6)):
        for i in range(reps):
            ix = np.sort(rng.choice(len(org.Xtr), n, replace=False))
            for name, q in (("none", None), ("new", dp)):
                r = leak_from_gradient(g0, np.asarray(org.Xtr[ix]), org.ytr[ix], pool, dp=q, seed=i)
                leak.append(dict(hidden=hidden, seed=seed, noise=name, flows=n, err=r["err"], guess=r["guess"]))
    return pd.DataFrame(rows), pd.DataFrame(leak)


# ------------------------------------------------------------------ the detector on known attacks
class OwnModel:
    """The member's own model for known attacks. It is never shared, so it can be larger and can use statistics of the member's data: next to every
    scaled measurement it gets its rank within the member's own training data, which copes with very skewed measurements the way decision trees do.
    98 + 98 inputs, 256-128-10, 30 passes, decaying learning rate, input dropout 0.1. Same recipe for all six organisations."""
    def __init__(self, X, y, seed, epochs=30, drop=0.1):
        from sklearn.preprocessing import QuantileTransformer
        X0, y = np.asarray(X), torch.as_tensor(y); w = _class_weights(y)
        self.rank = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=60_000, random_state=seed).fit(X0)
        X = self.inputs(X0); torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, K))
        opt = torch.optim.AdamW(self.net.parameters(), lr=C.LR, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(X) - 1) // C.BS + 1))
        for _ in range(epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), C.BS):
                j = perm[i:i + C.BS]; loss = F.cross_entropy(self.net(F.dropout(X[j], drop)), y[j], weight=w, reduction="none").mean()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()

    def inputs(self, X):
        X = np.asarray(X); return torch.as_tensor(np.concatenate([X, np.clip(self.rank.transform(X), -4, 4).astype(np.float32)], 1))

    @torch.no_grad()
    def prob(self, X):
        return torch.cat([torch.softmax(self.net(self.inputs(X[i:i + 16384])), 1) for i in range(0, len(X), 16384)]).numpy()


def known_job(orgs, cols, seed):
    """Experiment 1 again on a new run, with the improved own model, against XGBoost trained on ALL rows (experiment 1 gave it 50,000)."""
    from xgboost import XGBClassifier
    from .experiments import _known_test
    rows = []
    for o, org in orgs.items():
        Xt, yt = _known_test(org, o); X, y = np.asarray(org.Xtr), org.ytr; cls = np.unique(y)
        xgb = XGBClassifier(n_estimators=150, max_depth=6, tree_method="hist", n_jobs=C.THREADS, random_state=seed).fit(X, np.searchsorted(cls, y))
        m = OwnModel(X, y, seed); tau = conformal_tau(1 - m.prob(org.Xcal)[:, 0], C.ALPHA)
        rows.append(dict(org=o, seed=seed, ours=macro_f1(yt, m.prob(Xt).argmax(1)), xgboost=macro_f1(yt, cls[xgb.predict(Xt)]),
                         false_alarm=float((1 - m.prob(org.Xte_ben)[:, 0] > tau).mean())))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)
