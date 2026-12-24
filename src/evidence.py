"""Round 4: one detector that adds up evidence, a calibration check that accepts clean data, and a fair control for the spy.

Why (DECISIONS item 38): the detector of round 3 gave every part its own share of the 1% alarm budget. Attacks close to the threshold (fuzzers) paid for
that split. Here every part turns its score into evidence, the evidence is added up, and ONE threshold is set on the sum.

  EvidenceDetector   shared model (last three released versions) + the member's own model, one conformal threshold
  check_calibration  new calibration data is refused when it holds too many flows above the threshold of older, trusted, held-out data
  spy_control        the direct spy attack, next to the same attack on an update that has nothing to do with the flow
  round4_job         one hidden family and one run, everything above
"""
import copy
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p
import config as C
from .models import Detector, OrgDetector, local_train, conformal_tau, dp_sigma, macro_f1, scores
from .improve import NOISE_NEW, OwnModel, spread_report, train_group

TRIAL, FRESH4 = (20, 21, 22), (30, 31, 32)       # trial runs chose the design; the fresh runs only judge it
BLOCK = 100                                      # test flows: even blocks of 100 are for development, odd blocks for the verdict
CHECK = 1.5                                      # refuse calibration data with more than 1.5 times the expected flows above the trusted threshold


@torch.no_grad()
def parts(models, own, X, j=None):
    """Suspicion scores, higher = more suspicious. 1: attack against normal (Layer 1). 2: reconstruction error (Layer 2). j: the reported attack against normal."""
    def one(m, X):
        m.eval(); L, R = [], []
        for i in range(0, len(X), 16384):
            x = torch.as_tensor(np.asarray(X[i:i + 16384])); l, r = m(x); L.append(l); R.append(((r - x) ** 2).mean(1))
        l = torch.cat(L); return (torch.logsumexp(l[:, 1:], 1) - l[:, 0]).numpy(), torch.cat(R).numpy(), None if j is None else (l[:, j] - l[:, 0]).numpy()
    out = {}
    if models:
        q = [one(m, X) for m in models]; out["shared 1"], out["shared 2"] = (np.mean([a[k] for a in q], 0) for k in (0, 1))
        if j is not None:
            out["reported"] = np.mean([a[2] for a in q], 0)
    if own is not None:
        out["own 1"], out["own 2"] = one(own, X)[:2]
    return out


WEIGHT = {"shared 1": 1, "shared 2": 1, "own 1": 1, "own 2": 1, "reported": 2}


class EvidenceDetector:
    """Half of the calibration flows says how rare a score is (its p-value), the other half sets the threshold on the summed evidence -w log p."""
    def __init__(self, cal, alpha=C.ALPHA, seed=0):
        n = len(next(iter(cal.values()))); g = np.random.default_rng(seed).permutation(n); a, b = g[:n // 2], g[n // 2:]
        self.ref = {k: np.sort(v[a]) for k, v in cal.items()}; self.tau = conformal_tau(self.score({k: v[b] for k, v in cal.items()}), alpha)

    def score(self, q):
        p = lambda k: (1 + len(self.ref[k]) - np.searchsorted(self.ref[k], q[k], "left")) / (len(self.ref[k]) + 1)
        return np.sum([-WEIGHT[k] * np.log(p(k)) for k in self.ref], 0)

    def alert(self, q):
        return self.score(q) > self.tau


def check_calibration(trusted, new, alpha=C.ALPHA, limit=CHECK):
    """Returns (detector to use, refused?). `trusted`: scores of older normal flows that no model was trained on."""
    old = EvidenceDetector(trusted, alpha); refused = bool(old.alert(new).mean() > limit * alpha)
    return (old if refused else EvidenceDetector(new, alpha)), refused


def spy_control(model, org, seed, dp, reps=((1, 1000), (4, 300), (16, 80), (64, 30))):
    """Direct attack on one noisy training step. `control` attacks an update made from OTHER flows: whatever it wins is luck, not a leak."""
    from .privacy import _params, observed_update
    pool = torch.as_tensor(np.asarray(org.Xtr[org.ytr == 0][:2000])); rng = np.random.default_rng(1000 + seed); p0 = _params(model); rows = []
    pick = lambda n: np.sort(rng.choice(len(org.Xtr), n, replace=False)); torch.manual_seed(seed)
    for n, k in reps:
        for _ in range(k):
            ix, ot = pick(n), pick(n); X = torch.as_tensor(np.asarray(org.Xtr[ix])); mae = lambda c: float(torch.cdist(c, X, p=1).min() / X.shape[1]); r = dict(flows=n)
            for name, use in (("spy", ix), ("control", ot)):
                u = observed_update(p0, torch.as_tensor(np.asarray(org.Xtr[use])), torch.as_tensor(org.ytr[use]), .05, 1, dp); W, b = u[0], u[1]; q = b.abs() > 1e-12
                c = torch.cat([W[q] / b[q][:, None], ((W * b[:, None]).sum(0) / (b ** 2).sum().clamp(min=1e-30))[None]]); r[name] = mae(c)
            r["guess"] = mae(pool[torch.randint(len(pool), (65,))]); rows.append(r)
    return pd.DataFrame(rows)


def round4_job(orgs, cols, hitpool, hidden, seed, hit_n=200):
    """The members of the victim's network that were not hit: alone, sharing, with a report, with a bad member, with noise, and all of it together."""
    from .experiments import VICTIM, _known_test
    v = VICTIM[hidden]; d = len(cols); j = C.CIDX[hidden]; near = {o: x for o, x in orgs.items() if x.network == orgs[v].network}
    others = [o for o in near if o != v and hidden in near[o].test_att]; bad = [o for o in near if o != v][seed % 2]; report = {v: spread_report(hitpool, orgs[v], cols, hidden, hit_n)}
    rows, cal = [], []; epochs = C.ROUNDS_PRE + C.ROUNDS_POST; own, big, data = {}, {}, {}
    for o in others:
        x = near[o]; own[o] = local_train(Detector(d), x.Xtr, x.ytr, epochs=epochs, seed=seed); big[o] = OwnModel(x.Xtr, x.ytr, seed, epochs=1 if C.FAST else 30); Xt, yt = _known_test(x, o, hidden)
        data[o] = dict(cal=np.asarray(x.Xcal), ben=np.asarray(x.Xte_ben), hid=np.asarray(x.test_att[hidden]), known=Xt, yt=yt, names=big[o].prob(Xt).argmax(1))

    def test(arm, models, reported=False, attack="none", noise="none", dropped=None, skip=None, evidence=True):
        for o in others:
            if o == skip:
                continue
            z = data[o]
            if evidence:
                S = {k: parts(models, own[o], z[k], j if reported else None) for k in ("cal", "ben", "hid", "known")}; det = EvidenceDetector(S["cal"]); al = {k: det.alert(S[k]) for k in ("ben", "hid", "known")}
            else:
                det = OrgDetector(own[o], z["cal"]); al = {k: det.alert(z[k])[0] for k in ("ben", "hid", "known")}
            odd = lambda a: a[(np.arange(len(a)) // BLOCK) % 2 == 1]; even = lambda a: a[(np.arange(len(a)) // BLOCK) % 2 == 0]; name = np.where(al["known"], z["names"], 0)
            rows.append(dict(hidden=hidden, seed=seed, org=o, bad=bad, arm=arm, attack=attack, noise=noise, detection=float(odd(al["hid"]).mean()), detection_dev=float(even(al["hid"]).mean()), false_alarm=float(odd(al["ben"]).mean()),
                             false_alarm_dev=float(even(al["ben"]).mean()), known_f1=macro_f1(odd(z["yt"]), odd(name)), known_f1_dev=macro_f1(even(z["yt"]), even(name)), dropped=" ".join(f"{a}:{b}" for a, b in (dropped or {}).items())))
        print(hidden, seed, arm, attack, noise, [round(100 * r["detection_dev"]) for r in rows[-2:]], dropped or "", flush=True)

    def group(rep=None, bad=None, mode="reverse", guard=False, dp=None, start=None, last=None):
        """The last three shared models. All of them were sent to the members anyway, so using three costs no extra privacy."""
        vec = []; _, out = train_group(near, d, seed, rep, bad, mode, guard, dp, start=start, first=C.ROUNDS_PRE if start is not None else 0, last=last, released=vec); ms = []
        for w in vec[-3:]:
            m = Detector(d); v2p(w.clone(), m.parameters()); ms.append(m)
        return ms, out

    test("alone", None, evidence=False); test("alone, same detector", None)
    g0 = train_group(near, d, seed, last=C.ROUNDS_PRE)[0]
    test("shared, no report", group(start=g0)[0]); shared, _ = group(report, start=g0); test("shared", shared, True)
    ms, out = group(report, guard=True); test("shared, tests on", ms, True, dropped=out); same = None
    for mode in ("reverse", "scale", "flip"):
        first = group(report, bad, mode, True, last=1)[1]
        if same is None or set(first) != {bad}:
            ms, out = group(report, bad, mode, True); same = ms if set(first) == {bad} and set(out) == {bad} else same
        else:
            ms, out = same, first
        test("shared, tests on", ms, True, mode, dropped=out, skip=bad)
    test("shared", group(report, dp=NOISE_NEW)[0], True, noise="on")
    ms, out = group(report, bad, "reverse", True, NOISE_NEW); test("everything on", ms, True, "reverse", "on", out, bad)

    for o in others:                                                   # calibration check on the final shared system: older half trusted, newer half clean or poisoned
        x = near[o]; t = pd.read_parquet(C.PARTS / f"org_{o}.parquet", columns=["ts", "split", "family"]); tc = t[t.split == "calib"].ts.to_numpy(); tb = t[(t.split == "test") & (t.family == "benign")].ts.to_numpy()
        i = np.argsort(tc); h = len(i) // 2; S = {k: parts(shared, own[o], data[o][k], j) for k in ("cal", "ben", "hid")}; old, new = ({k: q[ix] for k, q in S["cal"].items()} for ix in (i[:h], i[h:])); late = tb >= tc[i[h]]
        hp = hitpool[(hitpool.network == x.network) & (hitpool.family == hidden)].sort_values("ts"); atk = parts(shared, own[o], x.scaler.transform(hp[cols].to_numpy(np.float32)), j)
        for p in (0, .005, .01, .02, .05):
            rg = np.random.default_rng(seed); w = {k: q.copy() for k, q in new.items()}; k = round(p * (len(i) - h)); to, fr = rg.choice(len(i) - h, k, replace=False), rg.choice(len(hp), k)
            for q in w:
                w[q][to] = atk[q][fr]
            det, refused = check_calibration(old, w)
            for name, dd, rf in (("no defence", EvidenceDetector(w), False), ("check", det, refused)):
                a = dd.alert(S["hid"]); n = np.arange(len(a)) // BLOCK % 2 == 1; f = dd.alert(S["ben"])[late]
                cal.append(dict(hidden=hidden, seed=seed, org=o, poison=p, defence=name, detection=float(a[n].mean()), detection_dev=float(a[~n].mean()), false_alarm=float(f.mean()), refused=rf))
    org = near[v]; spy = spy_control(g0, org, seed, dict(clip=NOISE_NEW["clip"], sigma=dp_sigma(NOISE_NEW["eps"], len(org.Xtr), NOISE_NEW["bs"], epochs)), **({"reps": ((1, 20), (4, 5))} if C.FAST else {}))
    return pd.DataFrame(rows), pd.DataFrame(cal), spy.assign(hidden=hidden, seed=seed)
