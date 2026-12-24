"""Experiment runners 1-7 from the proposal. Every experiment is a function of (hidden family, seed) that returns tables,
so scripts/run_full.py can run many of them in parallel and the notebooks only collect and judge the shards."""
import json, time
import numpy as np
import pandas as pd
import torch
import config as C
from .models import (Detector, OrgDetector, OrgState, build_orgs, get_orgs, finalize, local_train, scores,
                     conformal_tau, dp_sigma, macro_f1)
from .federated import federated_rounds, make_keys, Coordinator, update_bytes, aggregate
from .privacy import reconstruct
from .attacks import poison_calibration, thresholds, checked_thresholds
from .risk import risk_score, verdict, tune_w

VICTIM = {"dos": "D", "scan": "A", "password": "A", "exploits": "D", "fuzzers": "E", "generic": "F"}   # first victim used when one is needed
BAD = {"dos": "F", "scan": "F", "password": "F", "exploits": "F", "fuzzers": "F", "generic": "E"}      # the one malicious member (never the victim)
EPOCHS_LOCAL = 2 if C.FAST else 8


# ------------------------------------------------------------------ helpers
def feature_sets(parts=None):
    flow = json.load(open(C.PROC / "features.json"))["flow"]
    if parts is not None:
        host = [c for c in next(iter(parts.values())).columns if c.startswith(("hs_", "hp_"))]
        host = [c for c in host if any(p[c].nunique() > 1 for p in parts.values())]
    else:
        from .models import _CACHE
        host = [c for c in json.load(open(_CACHE / "meta.json"))["cols"] if c not in flow]
    return dict(flow=flow, host=host, all=flow + host)


def load_hit():
    return pd.read_parquet(C.PARTS / "hitpool.parquet")


def select_cols(orgs, all_cols, sub):
    """Same organisations restricted to a subset of the feature columns (flow-only variant of experiment 2)."""
    idx = [all_cols.index(c) for c in sub]
    return {o: OrgState(o, x.network, x.scaler, np.ascontiguousarray(x.Xtr[:, idx]), x.ytr, np.ascontiguousarray(x.Xcal[:, idx]),
                        np.ascontiguousarray(x.Xte_ben[:, idx]), {f: np.ascontiguousarray(a[:, idx]) for f, a in x.test_att.items()})
            for o, x in orgs.items()}


def _owned(o, fams, hidden=None):
    return [f for f in fams if f != hidden and (f in C.ORG_FAMILIES[o] or f == "other")]


def _known_test(org, o, hidden=None):
    fams = _owned(o, org.test_att, hidden)
    if not fams:
        return None, None
    X = np.concatenate([np.asarray(org.Xte_ben)] + [np.asarray(org.test_att[f]) for f in fams])
    y = np.concatenate([np.zeros(len(org.Xte_ben), int)] + [np.full(len(org.test_att[f]), C.CIDX[f]) for f in fams])
    return X, y


def ci95(vals):
    """Two-sided 95% t interval half-width over seeds (0 when fewer than two seeds)."""
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if len(v) < 2:
        return 0.0
    from scipy import stats
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


# ------------------------------------------------------------------ experiment 1
def exp1_known(orgs, cols, seed=0):
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier
    rows, rec = [], []
    for o, org in orgs.items():
        m = local_train(Detector(len(cols)), org.Xtr, org.ytr, epochs=EPOCHS_LOCAL, seed=seed)
        det = OrgDetector(m, org.Xcal)
        Xt, yt = _known_test(org, o)
        rows.append(dict(org=o, seed=seed, model="two-layer (ours)", macro_f1=macro_f1(yt, scores(m, Xt)["pred"]),
                         false_alarm=det.rate(org.Xte_ben)))
        for f in _owned(o, org.test_att):
            rec.append(dict(org=o, seed=seed, family=f, recall_at_1pct=det.rate(org.test_att[f])))
        sub = np.random.default_rng(seed).choice(len(org.Xtr), min(len(org.Xtr), 50_000), replace=False)
        Xs, ys = np.asarray(org.Xtr[np.sort(sub)]), org.ytr[np.sort(sub)]
        cls = np.unique(ys); to_i = {c: i for i, c in enumerate(cls)}
        xgb = XGBClassifier(n_estimators=30 if C.FAST else 150, max_depth=6, tree_method="hist", n_jobs=C.THREADS, random_state=seed)
        xgb.fit(Xs, np.vectorize(to_i.get)(ys)); px = cls[xgb.predict(Xt)]
        lr = LogisticRegression(max_iter=300).fit(Xs, ys); pl = lr.predict(Xt)
        for name, p in (("XGBoost", px), ("Logistic Regression", pl)):
            rows.append(dict(org=o, seed=seed, model=name, macro_f1=macro_f1(yt, p), false_alarm=float((p[yt == 0] != 0).mean())))
    return pd.DataFrame(rows), pd.DataFrame(rec)


# ------------------------------------------------------------------ experiment 2
def exp2_unseen(orgs_hidden, cols_all, fs, hidden, seed=0):
    """orgs_hidden = get_orgs(hidden): the family is gone from all six training sets."""
    from sklearn.ensemble import IsolationForest
    rows = []
    for variant, sub in (("flow only", fs["flow"]), ("flow + host", fs["all"])):
        orgs = orgs_hidden if variant == "flow + host" else select_cols(orgs_hidden, cols_all, sub)
        for o, org in orgs.items():
            if hidden not in org.test_att:
                continue
            m = local_train(Detector(len(sub)), org.Xtr, org.ytr, epochs=EPOCHS_LOCAL, seed=seed)
            det = OrgDetector(m, org.Xcal); l1, l2 = det.rate_layers(org.test_att[hidden])
            rows.append(dict(hidden=hidden, org=o, seed=seed, variant=variant, rate=det.rate(org.test_att[hidden]), layer1=l1, layer2=l2,
                             false_alarm=det.rate(org.Xte_ben)))
            if variant == "flow only":
                ben = np.asarray(org.Xtr[org.ytr == 0][:50_000])
                iso = IsolationForest(n_estimators=100, random_state=seed, n_jobs=C.THREADS).fit(ben)
                tau = conformal_tau(-iso.score_samples(org.Xcal), C.ALPHA)
                rows.append(dict(hidden=hidden, org=o, seed=seed, variant="isolation forest",
                                 rate=float((-iso.score_samples(org.test_att[hidden]) > tau).mean()), layer1=np.nan, layer2=np.nan,
                                 false_alarm=float((-iso.score_samples(org.Xte_ben) > tau).mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ federation sanity check (stage 4)
def federation_check(orgs, cols, seed=0):
    R = C.ROUNDS_PRE + C.ROUNDS_POST; rows = []

    def f1_of(m, o):
        X, y = _known_test(orgs[o], o)
        return macro_f1(y, scores(getattr(m, "model", m), X)["pred"])
    for o, x in orgs.items():
        rows.append(dict(method="local only", org=o, seed=seed,
                         macro_f1=f1_of(local_train(Detector(len(cols)), x.Xtr, x.ytr, epochs=R * C.LOCAL_EPOCHS, seed=seed), o)))
    for name, mu in (("FedAvg", 0.0), ("FedProx", 0.01)):
        g, _ = federated_rounds(Detector(len(cols)), orgs, R, C.LOCAL_EPOCHS, mu=mu, seed=seed)
        for o, x in orgs.items():
            rows.append(dict(method=name, org=o, seed=seed, macro_f1=f1_of(finalize(g, x, seed=seed), o)))
    Xp = np.concatenate([np.asarray(x.Xtr) for x in orgs.values()]); yp = np.concatenate([x.ytr for x in orgs.values()])
    pm = local_train(Detector(len(cols)), Xp, yp, epochs=R * C.LOCAL_EPOCHS, seed=seed)
    for o, x in orgs.items():       # pooled model is fine-tuned on each member's own data, like the federated one
        rows.append(dict(method="pooled (upper limit)", org=o, seed=seed, macro_f1=f1_of(finalize(pm, x, seed=seed), o)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ immunity protocol (experiments 3-7)
def _eval(gm, orgs, hidden, extra=None, seed=0, keep=False):
    out, dets = {}, {}
    for o, org in orgs.items():
        det = finalize(gm, org, extra=extra.get(o) if extra else None, epochs=C.FINETUNE, seed=seed)
        r = dict(fpr=det.rate(org.Xte_ben))
        if hidden in org.test_att:
            r["rate"] = det.rate(org.test_att[hidden]); r["l1"], r["l2"] = det.rate_layers(org.test_att[hidden])
        Xt, yt = _known_test(org, o, hidden)
        if Xt is not None:
            r["known_f1"] = macro_f1(yt, scores(det.model, Xt)["pred"])
        out[o] = r; dets[o] = det
    return (out, dets) if keep else out


def _quick(gm, orgs, hidden):
    """Detection of the hidden family by the shared model with freshly calibrated thresholds (no local fine-tuning).
    Cheap, so it is taken after every round for the 'rounds needed' curve."""
    return {o: OrgDetector(gm, org.Xcal).rate(org.test_att[hidden]) for o, org in orgs.items() if hidden in org.test_att}


def pretrain(orgs, cols, seed=0, method="fedavg", dp=None, malicious=None, keys=None):
    torch.manual_seed(seed)
    dpc = None if dp is None else dict(eps=dp["eps"], clip=dp.get("clip", 1.0), total_epochs=(C.ROUNDS_PRE + C.ROUNDS_POST) * C.LOCAL_EPOCHS)
    keys = keys or make_keys(list(orgs))
    g0, _ = federated_rounds(Detector(len(cols)), orgs, C.ROUNDS_PRE, C.LOCAL_EPOCHS, method, 0.0, dpc, malicious, keys=keys, seed=seed)
    return g0, keys, dpc


def hit_flows(hitpool, orgs, cols, hidden, victim, hit_n):
    hp = hitpool[(hitpool.network == C.ORG_NETWORK[victim]) & (hitpool.family == hidden)].sort_values("ts").head(hit_n)
    if len(hp) == 0:
        return None
    X = orgs[victim].scaler.transform(hp[cols].to_numpy(np.float32))
    # the analyst-confirmed flows are few next to the victim's own data, so they are repeated until they make up
    # about HIT_FRAC of its training set (default 10%, capped by HIT_MAXREP copies); the SAME flows are repeated, no new traffic is invented
    rep = int(min(C.HIT_MAXREP, max(1, C.HIT_FRAC * len(orgs[victim].Xtr) / len(hp))))
    return {victim: (np.tile(X, (rep, 1)), np.full(len(hp) * rep, C.CIDX[hidden]))}


def base_state(orgs, cols, hidden, seed, method="fedavg", dp=None, malicious=None, local_only=False, control=True):
    """Everything in the protocol that does not depend on who the victim is or how many flows it sends:
    pre-training, the 'before' measurement, the control rounds and (optionally) the local-only baseline."""
    t0 = time.time()
    g0, keys, dpc = pretrain(orgs, cols, seed, method, dp, malicious)
    ctrl_curve = []
    before = _eval(g0, orgs, hidden, None, seed); curve0 = _quick(g0, orgs, hidden)
    if control:      # same extra rounds, no victim flows: separates shared knowledge from extra training
        gc, _ = federated_rounds(g0, orgs, C.ROUNDS_POST, C.LOCAL_EPOCHS, method, 0.0, dpc, malicious, rnd0=C.ROUNDS_PRE, keys=keys, seed=seed,
                                 callback=lambda m, r: ctrl_curve.append(_quick(m, orgs, hidden)))
        ctrl = _eval(gc, orgs, hidden, None, seed)
    else:            # experiment 6 judges G against 'before' only; the control is not run (rate_control = rate_before)
        ctrl, ctrl_curve = before, [curve0] * C.ROUNDS_POST
    b = dict(g0=g0, keys=keys, dpc=dpc, method=method, malicious=malicious, curve0=curve0, ctrl_curve=ctrl_curve,
             before=before, ctrl=ctrl, local={})
    if local_only:      # each member trains alone for the same number of epochs (no sharing at all)
        R = (C.ROUNDS_PRE + C.ROUNDS_POST) * C.LOCAL_EPOCHS
        for o, org in orgs.items():
            if hidden in org.test_att:
                m = local_train(Detector(len(cols)), org.Xtr, org.ytr, epochs=R, seed=seed)
                b["local"][o] = OrgDetector(m, org.Xcal).rate(org.test_att[hidden])
    b["secs"] = time.time() - t0
    return b


def immunity_run(base, orgs, cols, hitpool, hidden, victim, hit_n, seed=0, pooled=False, replay=None):
    """Hit -> Update -> After for one victim and one hit size, against the cached Hide/Before/control state."""
    t0 = time.time()
    extra = hit_flows(hitpool, orgs, cols, hidden, victim, hit_n)
    if extra is None:
        return []
    curve = []
    g1, _ = federated_rounds(base["g0"], orgs, C.ROUNDS_POST, C.LOCAL_EPOCHS, base["method"], 0.0, base["dpc"], base["malicious"], extra=extra,
                             rnd0=C.ROUNDS_PRE, keys=base["keys"], seed=seed, callback=lambda m, r: curve.append(_quick(m, orgs, hidden)))
    after, dets = _eval(g1, orgs, hidden, extra, seed, keep=True)
    pool = {}
    if pooled:
        X = np.concatenate([np.asarray(x.Xtr) for x in orgs.values()] + [extra[victim][0]])
        y = np.concatenate([x.ytr for x in orgs.values()] + [extra[victim][1]])
        pm = local_train(Detector(len(cols)), X, y, epochs=(C.ROUNDS_PRE + C.ROUNDS_POST) * C.LOCAL_EPOCHS, seed=seed)
        pool = {o: finalize(pm, x, extra=extra.get(o), epochs=C.FINETUNE, seed=seed).rate(x.test_att[hidden]) for o, x in orgs.items() if hidden in x.test_att}
    if replay is not None:
        replay.update(dets)
    before, ctrl = base["before"], base["ctrl"]
    rows = []
    for o, org in orgs.items():
        if hidden not in org.test_att:
            continue
        r = dict(hidden=hidden, victim=victim, hit_n=hit_n, seed=seed, org=o, network=org.network,
                 same_network=org.network == C.ORG_NETWORK[victim], is_victim=o == victim,
                 rate_before=before[o]["rate"], rate_after=after[o]["rate"], rate_control=ctrl[o]["rate"],
                 rate_local=base["local"].get(o, np.nan), rate_pooled=pool.get(o, np.nan),
                 l1_before=before[o]["l1"], l2_before=before[o]["l2"], l2_after=after[o]["l2"],
                 fpr_before=before[o]["fpr"], fpr_after=after[o]["fpr"],
                 f1_before=before[o].get("known_f1", np.nan), f1_after=after[o].get("known_f1", np.nan),
                 secs=time.time() - t0)
        r["round_0"] = base["curve0"].get(o, np.nan)
        for k in range(len(curve)):
            r[f"hit_r{k + 1}"] = curve[k].get(o, np.nan); r[f"ctrl_r{k + 1}"] = base["ctrl_curve"][k].get(o, np.nan)
        rows.append(r)
    return rows


def exp3_job(orgs, cols, hitpool, hidden, seed, hit_sizes=None, done=(), emit=None):
    """One shard: every suitable victim x every hit size for one hidden family and seed. `emit(rows)` is called after
    each (victim, hit size) so a stopped job can resume. `done` = set of (victim, hit_n) already saved."""
    hit_sizes = hit_sizes or C.HIT_SIZES
    nets = {o.network for o in orgs.values() if hidden in o.test_att}
    victims = [o for o in C.ORGS if C.ORG_NETWORK[o] in nets]
    todo = [(v, n) for v in victims for n in hit_sizes if (v, n) not in done]
    if not todo:
        return []
    base = base_state(orgs, cols, hidden, seed, local_only=(seed == C.SEEDS[0]))
    rows = []
    for v, n in todo:
        new = immunity_run(base, orgs, cols, hitpool, hidden, v, n, seed, pooled=(n == 200))
        rows += new
        if emit:
            emit(new)
    return rows


# ------------------------------------------------------------------ experiment 4
def share_job(orgs, cols, hitpool, hidden, seed, hit_n=200):
    """Who should share with whom? The members of the victim's network, protected three ways with the same training effort
    (10 passes over their own data): each alone, sharing inside their own network, sharing across all six. The hidden family is in
    nobody's training set. `phase`: control = nobody reports the attack, after = the victim's confirmed flows are in its update."""
    v = VICTIM[hidden]; near = {o: x for o, x in orgs.items() if C.ORG_NETWORK[o] == C.ORG_NETWORK[v]}
    extra = hit_flows(hitpool, orgs, cols, hidden, v, hit_n); rows = []

    def test(arm, phase, model_of):
        for o, org in near.items():
            if hidden not in org.test_att:
                continue
            m = model_of(o); det = OrgDetector(m, org.Xcal); Xt, yt = _known_test(org, o, hidden)
            rows.append(dict(hidden=hidden, seed=seed, org=o, is_victim=o == v, arm=arm, phase=phase, detection=det.rate(org.test_att[hidden]),
                             false_alarm=det.rate(org.Xte_ben), known_f1=macro_f1(yt, scores(m, Xt)["pred"])))
    total = (C.ROUNDS_PRE + C.ROUNDS_POST) * C.LOCAL_EPOCHS
    test("alone", "control", lambda o: local_train(Detector(len(cols)), orgs[o].Xtr, orgs[o].ytr, epochs=total, seed=seed))
    for arm, group in (("same network", near), ("all six", orgs)):
        g0, keys, _ = pretrain(group, cols, seed)
        for phase, x in (("control", None), ("after", extra)):
            g, _ = federated_rounds(g0, group, C.ROUNDS_POST, C.LOCAL_EPOCHS, "fedavg", 0.0, None, None, extra=x, rnd0=C.ROUNDS_PRE, keys=keys, seed=seed)
            test(arm, phase, lambda o: g)
        print(hidden, seed, arm, "done", flush=True)
    return pd.DataFrame(rows)


def summarise_G(df, scope="inside"):
    """G = mean over the other members (rate after - rate before), in percentage points. G_net also subtracts the control
    (same extra rounds, no victim flows). Averaged over victims within a seed, then mean and t-interval over seeds."""
    d = df[~df.is_victim]
    d = d[d.same_network] if scope == "inside" else d[~d.same_network]
    if len(d) == 0:
        return pd.DataFrame()
    d = d.assign(g=100 * (d.rate_after - d.rate_before), gc=100 * (d.rate_control - d.rate_before),
                 gl=100 * (d.rate_local - d.rate_before), gp=100 * (d.rate_pooled - d.rate_before))
    per = d.groupby(["hidden", "hit_n", "seed", "victim"]).agg(G=("g", "mean"), G_control=("gc", "mean"), G_local=("gl", "mean"),
                                                                 G_pooled=("gp", "mean")).reset_index()
    per["G_net"] = per.G - per.G_control
    per = per.groupby(["hidden", "hit_n", "seed"]).mean(numeric_only=True).reset_index()
    out = []
    for (h, n), g in per.groupby(["hidden", "hit_n"]):
        out.append(dict(hidden=h, hit_n=n, G=g.G.mean(), G_control=g.G_control.mean(), G_net=g.G_net.mean(), ci95=ci95(g.G_net),
                        G_local=g.G_local.mean(), G_pooled=g.G_pooled.mean(), seeds=len(g)))
    return pd.DataFrame(out)


def rounds_curve(df, scope="inside"):
    """Detection by non-victim members after each federated round, hit vs control (rounds needed)."""
    d = df[~df.is_victim]
    d = d[d.same_network] if scope == "inside" else d[~d.same_network]
    rc = [c for c in d.columns if c.startswith("hit_r")]
    rows = []
    for (h, n), g in d.groupby(["hidden", "hit_n"]):
        rows.append(dict(hidden=h, hit_n=n, round=0, hit=100 * g.round_0.mean(), control=100 * g.round_0.mean()))
        for k in range(1, len(rc) + 1):
            rows.append(dict(hidden=h, hit_n=n, round=k, hit=100 * g[f"hit_r{k}"].mean(), control=100 * g[f"ctrl_r{k}"].mean()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ experiment 5
def exp5_job(orgs, cols, hitpool, hidden, seed, eps_list=(None, 8, 3, 1), hit_n=200):
    victim = VICTIM[hidden]
    util, rec = [], []
    g0, _, _ = pretrain(orgs, cols, seed)                       # model the curious coordinator attacks
    org = orgs[victim]; rng = np.random.default_rng(seed)
    pool = np.asarray(org.Xtr[org.ytr == 0][:2000])
    n_tg = 3 if C.FAST else 8
    batches = [np.sort(rng.choice(len(org.Xtr), 4, replace=False)) for _ in range(n_tg)]
    example = dict(features=cols, hidden=hidden, victim=victim, real=None, rebuilt={}, ratio={})
    total_ep = (C.ROUNDS_PRE + C.ROUNDS_POST) * C.LOCAL_EPOCHS
    import pickle
    for eps in eps_list:
        label = "no privacy" if eps is None else f"eps={eps}"
        ck = C.SHARDS / f"exp5_{hidden}_s{seed}_{label.replace('=', '')}.pkl"          # one file per privacy setting
        if ck.exists():
            c = pickle.load(open(ck, "rb"))
            util += c["util"]; rec += c["rec"]; example["real"] = c["real"]; example["rebuilt"][label] = c["rebuilt"]; example["ratio"][label] = c["ratio"]
            continue
        n_u, n_r = len(util), len(rec)
        t0 = time.time()
        base = base_state(orgs, cols, hidden, seed, dp=None if eps is None else dict(eps=eps))
        d = pd.DataFrame(immunity_run(base, orgs, cols, hitpool, hidden, victim, hit_n, seed))
        for scope in ("inside", "cross"):
            s = summarise_G(d, scope)
            if len(s):
                util.append(dict(hidden=hidden, seed=seed, privacy=label, scope=scope, G=float(s.G.iloc[0]), G_net=float(s.G_net.iloc[0]),
                                 fpr=float(d.fpr_after.mean()), known_f1=float(d.f1_after.mean()), minutes=(time.time() - t0) / 60))
        sig = 0.0 if eps is None else dp_sigma(eps, len(org.Xtr), C.BS, total_ep)
        for steps in (1, 3):
            res = [reconstruct(g0, org.Xtr[b], org.ytr[b], pool, steps=steps, dp=None if eps is None else dict(clip=1.0, sigma=sig),
                               iters=60 if C.FAST else 300, seed=seed + i) for i, b in enumerate(batches)]
            rec.append(dict(hidden=hidden, seed=seed, privacy=label, attack="single gradient" if steps == 1 else "full local round",
                            err_rebuilt=np.mean([r["err_rec"] for r in res]), err_random_guess=np.mean([r["err_guess"] for r in res]),
                            ratio=np.mean([r["ratio"] for r in res])))
            if steps == 1:
                example["real"] = res[0]["real"][0].round(3).tolist()
                example["rebuilt"][label] = res[0]["rebuilt"][0].round(3).tolist()
                example["ratio"][label] = float(np.mean([r["ratio"] for r in res]))
        pickle.dump(dict(util=util[n_u:], rec=rec[n_r:], real=example["real"], rebuilt=example["rebuilt"][label], ratio=example["ratio"][label]),
                    open(ck, "wb"))
    rec = pd.DataFrame(rec); rec["attack_beats_guess"] = rec.ratio < 1
    return pd.DataFrame(util), rec, example


# ------------------------------------------------------------------ experiment 6
def signature_tests(n=6):
    names = C.ORGS[:n]; keys = make_keys(names); coord = Coordinator(keys)
    vec = torch.randn(1000); rows = []
    sig = keys["A"].sign(update_bytes(vec, "A", 0))
    rows.append(("legitimate update", coord.accept("A", 0, vec, sig)))
    rows.append(("replayed update (same round)", coord.accept("A", 0, vec, sig)))
    vec2 = vec.clone(); vec2[0] += 1e-3
    rows.append(("altered update", coord.accept("B", 0, vec2, keys["B"].sign(update_bytes(vec, "B", 0)))))
    rows.append(("forged: signed with another member's key", coord.accept("C", 0, vec, keys["D"].sign(update_bytes(vec, "C", 0)))))
    rows.append(("forged: old round number re-labelled", coord.accept("A", 5, vec, sig)))
    return pd.DataFrame(rows, columns=["test", "accepted"])


def exp6_job(orgs, cols, hitpool, hidden, seed, hit_n=200,
             modes=("flip", "reverse", "scale"), methods=("fedavg", "clip", "median", "multikrum", "clip+multikrum")):
    victim, bad = VICTIM[hidden], BAD[hidden]; rows = []
    for mode in (None,) + tuple(modes):
        for method in methods:
            import pickle
            ck = C.SHARDS / f"exp6_{hidden}_s{seed}_{mode or 'none'}_{method}.pkl"      # one file per setting: a crash keeps the finished ones
            if ck.exists():
                rows.append(pickle.load(open(ck, "rb"))); continue
            mal = None if mode is None else dict(org=bad, mode=mode)
            t0 = time.time()
            base = base_state(orgs, cols, hidden, seed, method=method, malicious=mal, control=False)
            d = pd.DataFrame(immunity_run(base, orgs, cols, hitpool, hidden, victim, hit_n, seed))
            honest = d[d.org != bad]; oth = honest[~honest.is_victim]
            row = dict(hidden=hidden, seed=seed, attack=mode or "none", aggregation=method,
                       G_honest=100 * (oth.rate_after - oth.rate_before).mean(),
                       known_f1=honest.f1_after.mean(), false_alarm=honest.fpr_after.mean(), minutes=(time.time() - t0) / 60)
            pickle.dump(row, open(ck, "wb")); rows.append(row)
    t = pd.DataFrame(rows)
    ref = t[(t.attack == "none") & (t.aggregation == "fedavg")].iloc[0]
    t["share_of_clean_G"] = t.G_honest / ref.G_honest if ref.G_honest else np.nan
    t["share_of_clean_f1"] = t.known_f1 / ref.known_f1
    return t


def exp6_threshold_job(orgs, cols, hitpool, hidden, seed, fracs=(0, .005, .01, .02, .05)):
    org_name = VICTIM[hidden]; org = orgs[org_name]
    g0, _, _ = pretrain(orgs, cols, seed)
    model = finalize(g0, org, epochs=C.FINETUNE, seed=seed).model
    hp = hitpool[(hitpool.network == org.network) & (hitpool.family == hidden)].sort_values("ts")
    Xatk = org.scaler.transform(hp[cols].to_numpy(np.float32)); Xte = org.test_att[hidden]
    trusted = np.asarray(org.Xtr[org.ytr == 0][-max(200, int(.3 * (org.ytr == 0).sum())):])
    rows = []
    for fr in fracs:
        Xc = poison_calibration(np.asarray(org.Xcal), Xatk, fr, seed)
        chk = checked_thresholds(model, Xc, trusted)
        for name, (t1, t2) in (("no defence", thresholds(model, Xc)), ("checked window", chk[:2])):
            sc, sb = scores(model, Xte), scores(model, org.Xte_ben)
            rows.append(dict(hidden=hidden, seed=seed, poison_share=fr, defence=name, tau1=t1, tau2=t2,
                             detection=float(((sc["s1"] > t1) | (sc["s2"] > t2)).mean()),
                             false_alarm=float(((sb["s1"] > t1) | (sb["s2"] > t2)).mean()),
                             threshold_ratio=chk[2], window_rejected=chk[3]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ experiment 7 (+ replay data for the dashboard)
def _org_w(det, org, o, hidden):
    """Each organisation tunes w on the FIRST 30% (by time) of its test split, known families only; the demo is then
    scored on the remaining 70%. The hidden family is never used for tuning."""
    Xk, yk = _known_test(org, o, hidden)
    if Xk is None or (yk > 0).sum() < 20:
        return 0.5
    cut = lambda a: a[:max(20, int(.3 * len(a)))]
    Xa = np.concatenate([cut(np.asarray(org.test_att[f])) for f in _owned(o, org.test_att, hidden)])
    return tune_w(det, Xa, cut(np.asarray(org.Xte_ben)))[0]


def _exp7_setting(orgs, cols, hitpool, hidden, seed, victim, bad, dp, mal, method, eps, hit_n, replay_n):
    summ, orows, replay = [], [], []
    t0 = time.time()
    base = base_state(orgs, cols, hidden, seed, method=method, dp=dp, malicious=mal, local_only=False)
    dets = {}
    d = pd.DataFrame(immunity_run(base, orgs, cols, hitpool, hidden, victim, hit_n, seed, replay=dets))
    name = dict(hidden=hidden, seed=seed, privacy="none" if dp is None else f"eps={eps}",
                attacker="none" if mal is None else "reverse@" + bad, aggregation=method)
    honest = d[d.org != bad]; oth = honest[~honest.is_victim]
    summ.append(dict(**name, G=100 * (oth.rate_after - oth.rate_before).mean(), G_net=100 * (oth.rate_after - oth.rate_control).mean(),
                     false_alarm=honest.fpr_after.mean(), known_f1=honest.f1_after.mean(), minutes=(time.time() - t0) / 60))
    orows.append(d.assign(**{k: v for k, v in name.items() if k not in d.columns}))
    if seed == C.SEEDS[0]:          # per-flow replay for the dashboard (one seed is enough)
        before_dets = {o: OrgDetector(base["g0"], x.Xcal) for o, x in orgs.items()}
        for o, x in orgs.items():
            if hidden not in x.test_att:
                continue
            rng = np.random.default_rng(100 + C.ORGS.index(o))     # same flows in every setting
            n = len(x.test_att[hidden]); nb = len(x.Xte_ben)
            ia = np.sort(rng.choice(n, min(replay_n, n), replace=False)); ib = np.sort(rng.choice(nb, min(replay_n, nb), replace=False))
            Xr = np.concatenate([np.asarray(x.test_att[hidden])[ia], np.asarray(x.Xte_ben)[ib]])
            truth = [hidden] * len(ia) + ["benign"] * len(ib)
            for phase, det in (("before", before_dets[o]), ("after", dets[o])):
                w = _org_w(det, x, o, hidden)
                lab, sc = verdict(det, Xr)
                risk = risk_score(sc["pb"], sc["s2"], det.cal_s2, w)
                alert, _ = det.alert(Xr)
                replay.append(pd.DataFrame(dict(**name, org=o, phase=phase, flow=np.arange(len(Xr)), truth=truth, alert=alert,
                                                verdict=lab, risk=np.round(risk, 1), w=w)))
    return summ, orows, replay


def exp7_job(orgs, cols, hitpool, hidden, seed, eps=3, hit_n=200, replay_n=150):
    """Eight settings (privacy x attacker x aggregation). Each one is checkpointed to its own file and retried on a
    transient error, so a crash after hours of work does not lose the finished settings."""
    import pickle, gc
    victim, bad = VICTIM[hidden], BAD[hidden]
    summ, orows, replay = [], [], []
    k = 0
    for dp in (None, dict(eps=eps)):
        for mal in (None, dict(org=bad, mode="reverse")):
            for method in ("fedavg", "clip+multikrum"):
                ck = C.SHARDS / f"exp7_{hidden}_s{seed}_cfg{k}.pkl"
                k += 1
                if ck.exists():
                    r = pickle.load(open(ck, "rb"))
                else:
                    for attempt in range(3):
                        try:
                            r = _exp7_setting(orgs, cols, hitpool, hidden, seed, victim, bad, dp, mal, method, eps, hit_n, replay_n)
                            break
                        except (OSError, RuntimeError, MemoryError) as e:
                            print("setting", k - 1, "attempt", attempt + 1, "failed:", repr(e), flush=True)
                            _ = gc.collect(); time.sleep(20)
                            if attempt == 2:
                                raise
                    pickle.dump(r, open(ck, "wb"))
                summ += r[0]; orows += r[1]; replay += r[2]
    s = pd.DataFrame(summ)
    return s, pd.concat(orows, ignore_index=True), (pd.concat(replay, ignore_index=True) if replay else pd.DataFrame())


# ------------------------------------------------------------------ risk score demo and explanations (step 8)
def risk_job(orgs, cols, hitpool, hidden="scan", victim="A", hit_n=200, seed=0, n_each=300):
    org = orgs[victim]
    extra = hit_flows(hitpool, orgs, cols, hidden, victim, hit_n)
    base = base_state(orgs, cols, hidden, seed)
    dets = {}
    immunity_run(base, orgs, cols, hitpool, hidden, victim, hit_n, seed, replay=dets)
    det = dets[victim]
    w = _org_w(det, org, victim, hidden)
    # evaluation flows come from the last 70% of the test split (the first 30% were used to tune w)
    tail = lambda a: np.asarray(a)[int(.3 * len(a)):]
    rng = np.random.default_rng(seed)
    pick = lambda a, k: a[np.sort(rng.choice(len(a), min(k, len(a)), replace=False))]
    parts = [("benign", pick(tail(org.Xte_ben), n_each))]
    if hidden in org.test_att:
        parts.append((hidden, pick(tail(org.test_att[hidden]), n_each)))
    for f in _owned(victim, org.test_att, hidden):
        parts.append((f, pick(tail(org.test_att[f]), 100)))
    X = np.concatenate([p[1] for p in parts]); truth = [t for t, a in parts for _ in range(len(a))]
    lab, sc = verdict(det, X)
    out = pd.DataFrame(dict(truth=truth, verdict=lab, risk=risk_score(sc["pb"], sc["s2"], det.cal_s2, w), p_benign=sc["pb"], s2=sc["s2"]))
    return out, w, det, X
