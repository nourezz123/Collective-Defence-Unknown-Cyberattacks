"""Builds demo/index.html: the demo as one self-contained page (no internet needed, double-click to open).

Every number shown in the demo is read here from the results files. Nothing is typed by hand in the page.
Run:  python scripts/build_demo.py      (app/dashboard.py also calls render() each time it starts)"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, DEMO = ROOT / "results", ROOT / "demo"
ORGS = "ABCDEF"
VICTIM = {"password": "A", "scan": "A", "dos": "D", "exploits": "D", "fuzzers": "E", "generic": "F"}     # as in src/experiments.py
V = ["benign", "suspicious-unknown", "dos", "scan", "password", "web", "botnet", "exploits", "fuzzers", "generic", "other"]
PRIV = ["no privacy", "eps=8", "eps=3", "eps=1"]
csv = lambda n: pd.read_csv(RES / n)
pc = lambda v: None if pd.isna(v) else round(100 * float(v), 1)


def setting(df, noise):
    """Every member honest, plain averaging; with or without privacy noise."""
    return df[(df.privacy == ("eps=3" if noise else "none")) & (df.attacker == "none") & (df.aggregation == "fedavg")]


def replay():
    """Keys "0"/"1": privacy noise off/on (on was only run for password and DoS). The squares are run 1; `runs` holds all runs.
    Rates without noise come from experiment 3 (victim above, 200 flows), with noise from experiment 7."""
    R, O, out = pd.concat([csv("replay.csv"), csv("replay_extra.csv")]), csv("exp7_orgs.csv"), {}
    N = csv("exp3_immunity.csv"); N = N[(N.hit_n == 200) & (N.victim == N.hidden.map(VICTIM))]
    for h, victim in VICTIM.items():
        fam = {"victim": victim, "flows": int(O.hit_n.iloc[0]), "set": {}}
        for key in "01":
            r, x, one = setting(R[R.hidden == h], int(key)), setting(O[O.hidden == h], 1) if int(key) else N[N.hidden == h], {"orgs": {}, "runs": []}
            if r.empty:
                continue
            for g, q in r.groupby("org"):
                d = {}
                for phase in ("before", "after"):
                    p = q[q.phase == phase].sort_values("flow")
                    a, b = p[p.truth != "benign"], p[p.truth == "benign"]
                    d[phase] = dict(v=[V.index(v) for v in a.verdict], r=a.risk.round(0).astype(int).tolist(), false=int(b.alert.sum()), benign=len(b))
                    assert ((a.verdict != "benign") == a.alert).all()
                one["orgs"][g] = d
            oth = x[~x.is_victim.astype(bool)]
            m = lambda q: dict(before=pc(q.rate_before.mean()), control=pc(q.rate_control.mean()), after=pc(q.rate_after.mean()))
            one["runs"] = [m(q) for _, q in oth.groupby("seed")]
            one["avg"] = m(oth)
            fam["set"][key] = one
        out[h] = fam
    return out


def risk():
    s, info = csv("risk_samples.csv"), json.load(open(RES / "risk_w.json"))
    w, rng, flows = info["w"], np.random.default_rng(0), []
    for t in ("benign", "password", "dos"):
        q = s[s.truth == t]
        q = q.iloc[np.sort(rng.choice(len(q), min(100, len(q)), replace=False))]
        for r in q.itertuples():
            l1 = 100 * w * (1 - r.p_benign)
            flows.append(dict(t=t, v=r.verdict, r=round(r.risk, 1), l1=round(l1, 1), l2=round(max(r.risk - l1, 0), 1),
                              why=[[r.top1, round(r.err_1, 1)], [r.top2, round(r.err_2, 1)], [r.top3, round(r.err_3, 1)]]))
    return dict(org=info["victim"], w=w, flows=flows, median={t: round(float(s[s.truth == t].risk.median())) for t in ("benign", "password", "dos")})


def spy():
    """The direct attack (scripts/spy_attack.py): one real flow, and what the coordinator reads from an update made from it."""
    x, d, u = json.load(open(RES / "shards" / "spy_password_s0_example.json")), csv("exp5_direct_attack.csv"), csv("exp5_utility.csv")
    g = u[(u.hidden == "password") & (u.scope == "inside")].groupby("privacy").G_net.mean(); d = d.set_index(["privacy", "flows"])
    return dict(features=x["features"], real=np.round(x["real"], 2).tolist(), rebuilt={p: np.round(x["rebuilt"][p], 2).tolist() for p in PRIV},
                attack={p: [dict(n=int(n), err=round(float(r.err), 4), guess=round(float(r.guess), 4), wins=round(100 * float(r.beats_guess))) for n, r in d.loc[p].iterrows()] for p in PRIV},
                gain={p: round(float(g[p]), 1) for p in PRIV})


def tamper():
    t = csv("exp6_threshold.csv"); m = t.groupby(["hidden", "defence", "poison_share"])[["detection", "false_alarm"]].mean()
    shares = sorted(t.poison_share.unique())
    cal = {h: {k: dict(det=[pc(m.detection[h, d, s]) for s in shares], fa=[round(100 * m.false_alarm[h, d, s], 2) for s in shares])
               for k, d in (("off", "no defence"), ("on", "checked window"))} for h in ("dos", "password", "scan")}
    clean = t[(t.defence == "checked window") & (t.poison_share == 0)].window_rejected                  # clean data that the check rejects
    return dict(shares=[round(100 * s, 1) for s in shares], cal=cal, clean=[int(clean.sum()), len(clean)], sig=csv("signature_tests.csv").to_dict("records"))


def results():
    raw = csv("exp2_unseen.csv"); e2 = raw.groupby(["hidden", "variant"]).rate.mean().unstack(); mean = raw.groupby("variant").rate.mean()
    s = str(csv("scorecard.csv").set_index("experiment").measured[3]).split("per family: ")[1]
    im = {k: int(v) for k, v in (p.split(" ") for p in s.split(", "))}
    g = csv("exp4_sharing_groups.csv"); g = g[~g.is_victim]; g = g[(g.arm == "alone") | (g.phase == "after")]                    # experiment 4
    k = g.groupby(["hidden", "seed", "arm"]).detection.mean().groupby(["hidden", "arm"]).mean().unstack(); f1 = g.groupby("arm").known_f1.mean()
    share = dict(rows=[dict(h=h, alone=pc(r["alone"]), near=pc(r["same network"])) for h, r in k.sort_values("same network", ascending=False).iterrows()],
                 mean={n: pc(k[a].mean()) for n, a in (("alone", "alone"), ("all", "all six"), ("near", "same network"))}, f1={n: round(float(f1[a]), 2) for n, a in (("alone", "alone"), ("near", "same network"))})
    x = csv("exp8_fixes.csv"); avg = lambda q: q.groupby(["hidden", "seed"]).detection.mean().groupby("seed").mean().mean(); key = ["hidden", "seed", "org"]      # experiment 8
    pick = lambda arm: x[(x.arm == arm) & (x.attack == "none") & ~x.check & (x.noise == "none")]; fam = lambda q: q.groupby(["hidden", "seed"]).detection.mean().groupby("hidden").mean()
    ev, al, fx = x[x.arm == "everything on"], pick("alone"), pick("shared, fixed"); n1 = lambda q: float(q.groupby(["hidden", "seed"]).f1_own_names.mean().groupby("seed").mean().mean())
    fixed = dict(rows=[dict(h=h, alone=pc(fam(al)[h]), near=pc(v)) for h, v in fam(fx).sort_values(ascending=False).items()], alone=pc(avg(al)), fixed=pc(avg(fx)), all=pc(avg(ev)),
                 all_alone=pc(avg(al.set_index(key).loc[ev.set_index(key).index].reset_index())), names=[round(n1(fx), 2), round(n1(al), 2)], met=int((csv("exp8_table.csv").result == "MET").sum()))
    e1 = csv("exp1_summary.csv"); e1 = e1[e1.model == "two-layer (ours)"]
    return dict(host=[dict(h=h, flow=pc(r["flow only"]), host=pc(r["flow + host"])) for h, r in e2.sort_values("flow + host", ascending=False).iterrows()],
                mean=dict(flow=pc(mean["flow only"]), host=pc(mean["flow + host"])), immunity=im, share=share, fixed=fixed,
                fa=[round(100 * float(f(e1.groupby("org").false_alarm.mean())), 2) for f in (min, max)],
                score=csv("scorecard.csv")[["experiment", "question", "result"]].to_dict("records"))


def data():
    return dict(verdicts=V, replay=replay(), risk=risk(), spy=spy(), tamper=tamper(), results=results())


def render():
    js = json.dumps(data(), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return (DEMO / "template.html").read_text(encoding="utf8").replace("/*DATA*/null", js)


if __name__ == "__main__":
    (DEMO / "index.html").write_text(render(), encoding="utf8")
    print("written", DEMO / "index.html")
