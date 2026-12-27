"""Builds the final report from the saved results. Nothing is trained and no result number is typed by hand.

  python scripts/build_report.py            report/report_template.html + results/ -> report/report.html and AID_413_Project_Report.pdf
  python scripts/build_report.py --html     only the HTML page (no browser needed)

In the template, {{name|.1f}} is replaced by the value `name` from numbers() in that format, and {{chart_...}} by a drawing.
The PDF is printed by Microsoft Edge or Google Chrome."""
import os, re, shutil, subprocess, sys, tempfile, warnings
from html import escape
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
import config as C
from src import report as R
from src.experiments import ci95, rounds_curve, summarise_G

OUT = ROOT / "report"; PDF = ROOT / "AID_413_Project_Report.pdf"
BLUE, RED, AMBER, GREY = "#2f6db5", "#d0202e", "#b5770a", "#9a9da6"          # our system, attack or no defence, a second option, baseline
INK, DIM, LINE = "#101114", "#5a5d66", "#dcdee4"
FAMS = ["password", "dos", "exploits", "generic", "scan", "fuzzers"]
NAME = dict(password="Password guessing", dos="Denial of service", exploits="Exploits", generic="Generic", scan="Scanning", fuzzers="Fuzzers")
load = lambda n: pd.read_csv(C.RES / f"{n}.csv")


# ------------------------------------------------------------------ drawing
minus = lambda s: re.sub(r"(?<![\w-])-(?=\d)", "\u2212", str(s))          # a real minus sign in front of numbers


def text(x, y, s, anchor="middle", size=11, fill=INK, weight=400, extra=""):
    s = minus(s)
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{weight}" {extra}>{escape(str(s))}</text>'


def svg(w, h, body, label):
    return f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">{"".join(body)}</svg>'


def legend(x, y, items):
    out = []
    for name, col in items:
        out += [f'<rect x="{x}" y="{y - 8}" width="10" height="10" rx="2" fill="{col}"/>', text(x + 15, y + 1, name, "start")]
        x += 15 + 6.1 * len(name) + 20
    return out


def column(x, base, w, h, col):
    if h < 1:
        return f'<rect x="{x:.1f}" y="{base - 1:.1f}" width="{w}" height="1" fill="{col}"/>'
    r = min(4, h / 2, w / 2)
    return f'<path d="M{x:.1f} {base:.1f}v{-(h - r):.1f}q0 {-r} {r} {-r}h{w - 2 * r}q{r} 0 {r} {r}v{h - r:.1f}z" fill="{col}"/>'


def columns(cats, series, label, top=100, step=25, unit="%", fmt="{:.0f}", w=700, h=215, bar=20, ref=None, show=None):
    """Grouped columns. series = [(name, colour, values)]; show = which series carry their value (default: all)."""
    L, Rr, T, B = 38, 8, 36, 24; base = h - B; ph = base - T; pw = w - L - Rr; y = lambda v: base - ph * v / top; b = []
    for t in np.arange(0, top + 1e-9, step):
        b += [f'<path d="M{L} {y(t):.1f}H{w - Rr}" stroke="{"#9b9ea8" if t == 0 else LINE}" stroke-width="1"/>', text(L - 6, y(t) + 4, (f"{t:g}" if top > 1 else f"{t:.2f}") + (unit if t == top else ""), "end", 10, DIM)]
    slot = pw / len(cats); gw = len(series) * bar + (len(series) - 1) * 2
    for i, c in enumerate(cats):
        x0 = L + slot * i + (slot - gw) / 2
        for k, (_, col, vals) in enumerate(series):
            x = x0 + k * (bar + 2); b.append(column(x, base, bar, max(0, base - y(vals[i])), col))
            if show is None or k in show:
                b.append(text(x + bar / 2, y(max(vals[i], 0)) - 4, fmt.format(vals[i]), size=9.5))
        b.append(text(L + slot * (i + .5), base + 16, c))
    if ref:
        b += [f'<path d="M{L} {y(ref[0]):.1f}H{w - Rr}" stroke="{DIM}" stroke-width="1.5" stroke-dasharray="6 4"/>', text(w - Rr, y(ref[0]) - 5, ref[1], "end", 10, DIM)]
    return svg(w, h, b + legend(L, 11, [(n, c) for n, c, _ in series]), label)


def rows(items, label, lo, hi, step, w=700, left=290, unit=" points"):
    """Horizontal dots with a range. items = [(name, mean, low, high, colour)]"""
    rh, T = 25, 8; h = T + rh * len(items) + 24; x = lambda v: left + (w - left - 48) * (v - lo) / (hi - lo); b = []
    for t in np.arange(lo, hi + 1e-9, step):
        b += [f'<path d="M{x(t):.1f} {T}V{h - 22}" stroke="{"#54565e" if t == 0 else LINE}" stroke-width="1"/>', text(x(t), h - 7, f"{t:+g}" if t else "0", size=10, fill=DIM)]
    for i, (n, m, a, z, col) in enumerate(items):
        y = T + rh * (i + .5)
        b += [text(left - 14, y + 4, n, "end"), f'<path d="M{x(a):.1f} {y}H{x(z):.1f}" stroke="{col}" stroke-width="2" stroke-linecap="round"/>',
              f'<circle cx="{x(m):.1f}" cy="{y}" r="5.5" fill="{col}" stroke="#fff" stroke-width="2"/>', text(w - 2, y + 4, f"{m:+.1f}", "end", 11, INK, 600)]
    return svg(w, h, b, label)


def panels(data, xt, label, colours, top=100, step=50, xlabel="", ylab="", w=700, h=190, log=None, names=None, ends=True):
    """Small multiples of lines. data = {panel: {series: values}}. log = (low, high) powers of ten for a log axis."""
    n = len(data); gap, L = 26, 44; pw = (w - L - 6 - gap * (n - 1)) / n; T, B = 48, 36; base = h - B; ph = base - T; b = []
    if log:
        y = lambda v: base - ph * (np.log10(max(v, 10 ** log[0])) - log[0]) / (log[1] - log[0]); ticks = [10.0 ** k for k in range(log[0], log[1] + 1)]
    else:
        y = lambda v: base - ph * v / top; ticks = list(np.arange(0, top + 1e-9, step))
    for i, (title, ser) in enumerate(data.items()):
        x0 = L + i * (pw + gap); x = lambda k: x0 + 8 + (pw - 34) * k / (len(xt) - 1)
        b.append(text(x0, 36, title, "start", 11.5, INK, 600))
        for t in ticks:
            b.append(f'<path d="M{x0:.1f} {y(t):.1f}H{x0 + pw:.1f}" stroke="{"#9b9ea8" if t == ticks[0] else LINE}" stroke-width="1"/>')
            if i == 0:
                b.append(text(x0 - 6, y(t) + 4, f"{t:.5f}".rstrip("0").rstrip(".") + (ylab if t == ticks[-1] else "") if t < 1 and t else f"{t:g}{ylab if t == ticks[-1] else ''}", "end", 10, DIM))
        for k, t in enumerate(xt):
            b.append(text(x(k), base + 14, t, size=10, fill=DIM))
        b.append(text(x0 + pw / 2, base + 29, xlabel, size=10, fill=DIM))
        for s, v in ser.items():
            b.append(f'<polyline points="{" ".join(f"{x(k):.1f},{y(q):.1f}" for k, q in enumerate(v))}" fill="none" stroke="{colours[s]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            b += [f'<circle cx="{x(k):.1f}" cy="{y(q):.1f}" r="4" fill="{colours[s]}" stroke="#fff" stroke-width="1.5"/>' for k, q in enumerate(v)]
            if ends:
                b.append(text(x(len(xt) - 1) + 8, y(v[-1]) + 4, f"{v[-1]:.0f}", "start", 10.5, INK, 600))
    return svg(w, h, b + legend(L, 11, [((names or {}).get(s, s), c) for s, c in colours.items()]), label)


# ------------------------------------------------------------------ numbers
def numbers():
    """Every value and drawing the template may use, all computed from results/."""
    N = {}
    # data
    a = load("audit").set_index("network"); N["aud"] = {n: a.loc[n].fillna(0).to_dict() for n in a.index}
    N["raw"], N["clean"] = int(a.rows_raw.sum()), int(a.rows_clean.sum())
    for n in a.index:
        N[f"share_{n}"] = 100 * (1 - a.n_benign[n] / a.rows_clean[n])
    m = load("partition_manifest"); t = m[m.split == "test"].pivot_table(index="org", columns="family", values="flows").fillna(0)
    N["small_a"], N["small_c"] = int(t.loc["A", "other"]), int(t.loc["C", "other"])

    # experiment 1
    j = R.judge_exp1(load("exp1_summary")); gap1 = j["gap to XGBoost (points)"]
    N.update(first_ok=int(j.success.sum()), first_gap=gap1.max(), first_worst=gap1.idxmax())
    last = R.collect_exp8("last"); res, leak, known = last; fin = R.judge_final(res, known); k = known.groupby("org")[["ours", "xgboost", "false_alarm"]].mean()
    N.update(e1_ok=fin["close"], e1_gap=fin["gap"].max(), e1_org=fin["gap"].idxmax(), e1_fa_lo=100 * k.false_alarm.min(), e1_fa_hi=100 * k.false_alarm.max(), e1_ours=k.ours.mean(), e1_xgb=k.xgboost.mean())
    N["chart_e1"] = columns([f"Organisation {o}" for o in k.index], [("Improved detector", BLUE, list(k.ours)), ("XGBoost", GREY, list(k.xgboost))], "Macro-F1 on known attacks, improved detector against XGBoost, per organisation",
                            top=1, step=.25, unit="", fmt="{:.2f}", h=190, bar=24)
    f = load("federation_check").groupby("method").macro_f1.mean(); N.update(f_alone=f["local only"], f_avg=f["FedAvg"], f_prox=f["FedProx"], f_pool=f["pooled (upper limit)"])

    # experiment 2
    e = load("exp2_unseen"); g = 100 * e.groupby(["hidden", "variant"]).rate.mean().unstack(); o = 100 * e.groupby("variant")[["rate", "false_alarm"]].mean()
    N.update(e2=g.T.to_dict(), e2_flow=o.rate["flow only"], e2_host=o.rate["flow + host"], e2_iso=o.rate["isolation forest"], e2_fa=o.false_alarm["flow + host"], e2_n=int(R.judge_exp2(e)["success family"].sum()))
    N["chart_e2"] = columns([NAME[h] for h in FAMS], [("Flow and host behaviour", BLUE, list(g.loc[FAMS, "flow + host"])), ("Flow only", GREY, list(g.loc[FAMS, "flow only"])), ("Isolation Forest, flow only", AMBER, list(g.loc[FAMS, "isolation forest"]))],
                            "Share of a hidden attack family detected with and without host behaviour", h=200, bar=22)

    # experiment 3: final system, then the original test
    fam = lambda arm, **q: res[(res.arm == arm) & (res.attack == q.get("attack", "none")) & (res.check == q.get("check", False)) & (res.noise == q.get("noise", "none"))].groupby(["hidden", "seed"]).detection.mean()
    alone, old, norep, fixed = (100 * fam(x) for x in ("alone", "shared, before the fixes", "shared, no report", "shared, fixed")); by = lambda s: s.groupby("hidden").mean()
    run = lambda s: s.groupby("seed").mean(); fa = 100 * res[res.attack.eq("none") & ~res.check & res.noise.eq("none")].groupby("arm").false_alarm.mean()
    N.update(alone=alone.mean(), shared=fixed.mean(), gain=fin["joining"].mean(), gain_lo=fin["joining"].min(), gain_hi=fin["joining"].max(), gain_ci=ci95(fin["joining"]), norep=norep.mean(), oldshare=old.mean(),
             oldgain=(run(old) - run(alone)).mean(), oldgain_lo=(run(old) - run(alone)).min(), fa_shared=fa["shared, fixed"], fa_alone=fa["alone"], fa_worst=100 * res[(res.arm == "shared, fixed") & (res.attack == "none") & (res.noise == "none")].false_alarm.max(),
             e3a=by(alone).to_dict(), e3s=by(fixed).to_dict())
    N["chart_e3"] = columns([NAME[h] for h in FAMS], [("Sharing inside one network", BLUE, list(by(fixed)[FAMS])), ("Training alone", GREY, list(by(alone)[FAMS]))], "Share of a hidden attack detected when sharing and when training alone", h=205, bar=24)
    e3 = load("exp3_immunity"); s = summarise_G(e3, "inside"); N["e3_table"] = minus("".join(
        f"<tr><td><b>{NAME[h]}</b></td>" + "".join(f"<td>{q.G_net:+.1f} <span class=ci>± {q.ci95:.0f}</span></td>" for q in s[s.hidden == h].sort_values("hit_n").itertuples()) + "</tr>" for h in FAMS))
    best = s.groupby("hidden").G_net.max(); N.update(old3_ok=int((best >= 20).sum()), pw50=s[(s.hidden == "password") & (s.hit_n == 50)].G_net.iloc[0], pw1000=s[(s.hidden == "password") & (s.hit_n == 1000)].G_net.iloc[0])
    c = rounds_curve(e3); c = c[(c.hidden == "password") & (c.hit_n == 200)].set_index("round").hit; N.update(r0=c[0], r1=c[1])
    v = 100 * e3[e3.is_victim].drop_duplicates(["hidden", "victim", "seed"]).groupby("hidden").l2_before.mean(); N.update(l2_lo=v.min(), l2_hi=v.max(), l2_lo_f=NAME[v.idxmin()].lower(), l2_hi_f=v.idxmax())
    x = summarise_G(e3[e3.hidden.isin(C.CROSS_NETWORK)], "cross"); N.update(cross_n=len(x), cross_zero=int((x.G_net - x.ci95 <= 0).sum()))

    # experiment 4
    q = R.judge_exp4(load("exp4_sharing_groups")); fm, ov, L = q["families"], q["overall"], ("alone", "all six, after the report", "same network, after the report")
    N.update(e4_gain=q["new_gain"], e4_min=q["new_min"], e4_fa=q["new_fa"], e4_all=q["gain"].mean(), e4_ci=q["ci"], e4_better=q["better"], e4_cases=q["cases"], e4_report=ov.detected[L[2]] - ov.detected["same network"],
             e4a=ov.detected[L[0]], e4six=ov.detected[L[1]], e4s=ov.detected[L[2]], e4f1a=ov.known_f1[L[0]], e4f1six=ov.known_f1[L[1]], e4f1s=ov.known_f1[L[2]], e4scan_a=fm.loc["scan", L[0]], e4scan_s=fm.loc["scan", L[2]])
    N["chart_e4"] = columns([NAME[h] for h in FAMS], [("Same network", BLUE, list(fm.loc[FAMS, L[2]])), ("All six organisations", AMBER, list(fm.loc[FAMS, L[1]])), ("Alone", GREY, list(fm.loc[FAMS, L[0]]))], "Share of a hidden attack detected by who shares with whom, mean of five runs", h=205, bar=22)

    # experiment 5
    d = load("exp5_direct_attack").set_index(["privacy", "flows"]); fl = [1, 4, 16, 64, 512]; none = d.loc["no privacy"]
    N["chart_e5"] = panels({"No privacy noise": {"spy": list(none.err[fl]), "guess": list(none.guess[fl])}, "With noise, ε = 8": {"spy": list(d.loc["eps=8"].err[fl]), "guess": list(d.loc["eps=8"].guess[fl])}, "With noise, ε = 3": {"spy": list(d.loc["eps=3"].err[fl]), "guess": list(d.loc["eps=3"].guess[fl])}},
                           fl, "Error of the rebuilt flow against the best guess, without and with privacy noise", dict(spy=RED, guess=GREY), xlabel="flows in the update", log=(-5, 0), names=dict(spy="Spy's error", guess="Best of as many random guesses"), h=205, ends=False)
    rc = load("exp5_reconstruction"); rc = rc[rc.privacy == "no privacy"]
    noisy = d.drop("no privacy", level=0); N.update(spy1=none.err[1], guess1=none.guess[1], win64=100 * none.beats_guess[none.index <= 64].min(), win512=100 * none.beats_guess[512], noisy_wins=int(round((noisy.beats_guess * noisy.updates).sum())), noisy_n=int(noisy.updates.sum()), opt_ratio=rc.ratio.mean(), opt_wins=int(rc.attack_beats_guess.sum()), opt_n=len(rc))
    u = load("exp5_utility"); u = u[u.scope == "inside"]; um = u.groupby("privacy")[["G_net", "fpr", "minutes"]].mean(); us = u.groupby(["privacy", "seed"]).G_net.mean().groupby("privacy").agg(["min", "max"])
    N["e5_table"] = minus("".join(f"<tr><td><b>{n}</b></td><td>{um.G_net[p]:+.1f}</td><td>{us['min'][p]:+.1f} to {us['max'][p]:+.1f}</td><td>{100 * um.fpr[p]:.2f}%</td><td>{um.minutes[p]:.0f} min</td></tr>" for n, p in (("No noise", "no privacy"), ("ε = 8", "eps=8"), ("ε = 3", "eps=3"), ("ε = 1", "eps=1"))))
    N.update(u0=um.G_net["no privacy"], u3=um.G_net["eps=3"], slow=um.minutes["eps=3"] / um.minutes["no privacy"])

    # experiment 6
    sg = load("signature_tests"); N.update(forged=int(sg.accepted.sum() - 1), forged_n=len(sg) - 1)
    t = load("exp6_threshold"); P = sorted(t.poison_share.unique()); dt = 100 * t.groupby(["hidden", "defence", "poison_share"]).detection.mean()
    N["chart_e6"] = panels({NAME[h]: {"checked window": [dt[h, "checked window", p] for p in P], "no defence": [dt[h, "no defence", p] for p in P]} for h in ("dos", "password", "scan")}, [f"{100 * p:g}%" for p in P],
                           "Detection as the calibration data is poisoned, with and without the check", {"checked window": BLUE, "no defence": RED}, xlabel="attack flows in the calibration data", ylab="%", names={"checked window": "With the check", "no defence": "No defence"})
    w = t[t.defence == "checked window"].set_index(["hidden", "seed", "poison_share"]); nd = t[t.defence == "no defence"].set_index(["hidden", "seed", "poison_share"]); cl, top = nd.xs(0.0, level=2), max(P)
    live = cl.detection > .05; keep = w.xs(top, level=2).detection >= cl.detection - .01; fw = 100 * w.false_alarm.groupby("hidden").mean(); fn = 100 * cl.false_alarm.groupby("hidden").mean()
    N.update(cal_cases=len(cl), cal_live=int(live.sum()), cal_kept=int((keep & live).sum()), cal_dead=int((~live).sum()), cal_clean=int(w.xs(0.0, level=2).window_rejected.sum()), cal_dos_fa=fw["dos"], cal_dos_fa0=fn["dos"],
             cal_dos=dt["dos", "no defence", top], cal_dos0=dt["dos", "no defence", 0.0], cal_dos_on=dt["dos", "checked window", top])
    ag = load("exp6_aggregation"); wc = ag[ag.attack != "none"].groupby(["aggregation", "attack"]).share_of_clean_G.mean().groupby("aggregation").min(); N["rob_best"] = 100 * wc.max()

    # experiment 7
    s7 = load("exp7_summary_all"); z = s7.groupby(["privacy", "attacker", "aggregation", "seed"]).G_net.mean().groupby(level=[0, 1, 2]).agg(["mean", "min", "max"]).sort_values("mean", ascending=False)
    lab = lambda i: ("ε = 3" if i[0] != "none" else "No noise") + ", " + ("one reversed member" if i[1] != "none" else "all honest") + ", " + ("robust average" if "krum" in i[2] else "plain average")
    N["chart_e7"] = rows([(lab(i), r["mean"], r["min"], r["max"], RED if i == ("eps=3", "reverse@F", "clip+multikrum") else BLUE) for i, r in z.iterrows()], "Immunity gain for eight combinations of noise, attacker and averaging, mean and range of three runs", -25, 25, 5)
    N.update(e7_best=z["mean"].iloc[0], e7_all=z["mean"]["eps=3", "reverse@F", "clip+multikrum"], e7_allmax=z["max"]["eps=3", "reverse@F", "clip+multikrum"], e7_rob=z["mean"]["none", "none", "clip+multikrum"], e7_min=s7[s7.privacy == "none"].minutes.mean(), e7_min3=s7[s7.privacy != "none"].minutes.mean(), e7_fa_lo=100 * s7.groupby(["privacy", "attacker", "aggregation"]).false_alarm.mean().min(), e7_fa_hi=100 * s7.groupby(["privacy", "attacker", "aggregation"]).false_alarm.mean().max())

    # experiment 8
    J = R.judge_exp8(*last); tb = J["table"].set_index("weak point"); at = J["attacks"]; N["e8_ok"], N["e8_n"] = int((tb.result == "MET").sum()), len(tb)
    N["chart_e8"] = columns(["Reversed update", "Update scaled 20 times", "Half the labels wrong"], [("With the two tests", BLUE, list(at["with the check"])), ("Without them", RED, list(at["without the check"])), ("Group without a bad member", GREY, list(at["honest group"]))], "Detection with one malicious member, with and without the update tests", h=190, bar=24)
    ev = res[res.arm == "everything on"].set_index(["hidden", "seed", "org"]); al = res[res.arm == "alone"].set_index(["hidden", "seed", "org"]).loc[ev.index]; mean = lambda d, c="detection": d.groupby(["hidden", "seed"])[c].mean().groupby("seed").mean().mean()
    nz = lambda n: 100 * fam("shared, fixed", noise=n).mean(); f1 = lambda arm, col: res[(res.arm == arm) & (res.attack == "none") & ~res.check & (res.noise == "none")].groupby(["hidden", "seed"])[col].mean().mean()
    new = leak[leak.noise == "new"]; win = new[new.err < new.guess]
    N.update(ev=100 * mean(ev), ev_alone=100 * mean(al), noise_old=nz("old"), noise_new=nz("new"), f1_alone=f1("alone", "f1_own_names"), f1_old=f1("shared, before the fixes", "f1_model_names"), f1_new=f1("shared, fixed", "f1_own_names"),
             scan_a=by(alone)["scan"], scan_o=by(old)["scan"], scan_s=by(fixed)["scan"], rep=(run(fixed) - run(norep)).mean(), rep_lo=(run(fixed) - run(norep)).min(), spy_w=len(win), spy_n=len(new), spy_err=win.err.max(), spy_guess=win.guess.max(),
             bad=at["with the check"].min(), bad_ref=at["honest group"].min(), bad_scale=at["without the check"].min())
    out = []; reps = []; scan = []
    for r, kind in (("Runs 5 to 7", "fix"), ("Runs 8 to 10", "fin"), ("Runs 11 to 13", "last")):
        T = R.collect_exp8(kind); G = R.judge_exp8(*T); met = lambda d: int((d.result == "MET").sum()); m8 = G["runs"].mean(); p = T[0][(T[0].attack == "none") & ~T[0].check & (T[0].noise == "none")]
        reps += list(100 * (run(p[p.arm == "shared, fixed"].groupby(["hidden", "seed"]).detection.mean()) - run(p[p.arm == "shared, no report"].groupby(["hidden", "seed"]).detection.mean())))
        by_run = lambda arm: 100 * p[(p.arm == arm) & (p.hidden == "scan")].groupby("seed").detection.mean()
        scan += list(by_run("shared, fixed") - by_run("alone"))
        out.append(f"<tr><td><b>{r}</b></td><td>{m8['alone']:.0f}%</td><td>{m8['shared, before']:.0f}%</td><td>{m8['shared, fixed']:.0f}%</td><td>{met(G['table'])} of 5</td><td>{met(G['table']) + met(G['tried'])} of 7</td></tr>")
    N.update(e8_rounds="".join(out), rep_all=np.mean(reps), rep_pos=sum(q > 0 for q in reps), rep_n=len(reps), sc_last=", ".join(f"{v:+.0f}" if abs(v) >= .5 else "0" for v in scan[-3:]), sc_all=np.mean(scan), sc_pos=sum(v > .5 for v in scan), sc_n=len(scan))
    rc1 = load("exp1_recall"); N["fuzz_known"] = 100 * rc1[rc1.family == "fuzzers"].recall_at_1pct.mean()

    # experiment 9, the final system
    r9, cal9, spy9 = R.collect_round4(); X = R.judge_exp9(r9, cal9, spy9); fx, gx = X["families"], X["gain"]; mx = fx.mean(); nine = R.collect_round4()[0]
    arm9 = lambda arm, attack="none", noise="none": nine[(nine.arm == arm) & (nine.attack == attack) & (nine.noise == noise)].set_index(["hidden", "seed", "org"])
    ev9 = arm9("everything on", "reverse", "on"); al9 = arm9("alone").loc[ev9.index]; c9 = lambda d: 100 * d.groupby(["hidden", "seed"]).detection.mean().groupby("hidden").mean()
    gr = 100 * (run(arm9("shared").groupby(["hidden", "seed"]).detection.mean()) - run(arm9("alone").groupby(["hidden", "seed"]).detection.mean())); rp9 = 100 * (run(arm9("shared").groupby(["hidden", "seed"]).detection.mean()) - run(arm9("shared, no report").groupby(["hidden", "seed"]).detection.mean()))
    sc9 = 100 * arm9("alone").groupby(["hidden", "seed"]).detection.mean().loc["scan"]; ss9 = 100 * arm9("shared").groupby(["hidden", "seed"]).detection.mean().loc["scan"]; low = gx.loc["scan"].idxmin()
    ck = cal9[cal9.defence == "check"]; pc9 = 100 * cal9.groupby(["defence", "poison"]).detection.mean(); f9 = lambda arm: arm9(arm).groupby(["hidden", "seed"]).known_f1.mean().groupby("seed").mean().mean(); k9 = ["hidden", "seed", "org"]
    base9 = cal9[(cal9.poison == 0) & (cal9.defence == "no defence")].set_index(k9).detection; at9 = ck[ck.poison == .05].set_index(k9).detection; bad9 = [c9(arm9("shared, tests on", a)).mean() for a in ("reverse", "scale", "flip")]
    N.update(x_ok=int((X["table"].result == "MET").sum()), x_n=len(X["table"]), xa=mx["alone"], xd=mx["alone, same detector"], xn=mx["shared, no report"], xs=mx["shared"], xz=mx["with noise"], xe=mx["everything on"], xea=c9(al9).mean(), xg=gr.mean(), xg_lo=gr.min(), xg_hi=gr.max(), xg_ci=ci95(gr),
             xr=rp9.mean(), xr_lo=rp9.min(), xfam_lo=X["family_gain"].min(), xfam_hi=X["family_gain"].max(), xfam=fx.T.to_dict(), xgain=X["family_gain"].to_dict(), xcases=int((gx > 0).sum().sum()), xcases_n=gx.size, xscan_run=int(low), xscan_a=sc9[low], xscan_s=ss9[low], xscan_pos=int((gx.loc["scan"] > 0).sum()), xscan_all=", ".join(f"{v:+.0f}" for v in gx.loc["scan"]),
             xfz=fx.loc["fuzzers", "everything on"], xfz_a=c9(al9)["fuzzers"], xfa=100 * arm9("shared").false_alarm.mean(), xfa_a=100 * arm9("alone").false_alarm.mean(), xfa_w=100 * arm9("shared").false_alarm.max(), xf1=f9("shared"), xf1_a=f9("alone, same detector"), xspy=int((spy9.spy < spy9.guess).sum()), xctl=int((spy9.control < spy9.guess).sum()), xspy_n=len(spy9),
             xbad=min(bad9), xsame_lo=(fx["shared"] - fx["alone, same detector"]).min(), xsame_hi=(fx["shared"] - fx["alone, same detector"]).max(), xref=int(ck[ck.poison == 0].refused.sum()), xref_n=int((ck.poison == 0).sum()), xref_f=", ".join(sorted(ck[(ck.poison == 0) & ck.refused].hidden.unique())), xkept=int((at9 >= .8 * base9.loc[at9.index]).sum()), xcal=pc9["check", .05], xcal0=pc9["no defence", 0.0], xcal_off=pc9["no defence", .05])
    N["chart_x1"] = columns([NAME[h] for h in FAMS], [("Sharing", BLUE, list(fx.loc[FAMS, "shared"])), ("Sharing, every defence on", AMBER, list(fx.loc[FAMS, "everything on"])), ("Training alone", GREY, list(fx.loc[FAMS, "alone"]))], "Share of a hidden attack detected by the final system: sharing, sharing with every defence on, and training alone", h=200, bar=22)
    N["chart_x2"] = rows([(NAME[h], gx.loc[h].mean(), gx.loc[h].min(), gx.loc[h].max(), BLUE) for h in FAMS], "Points gained over training alone for each hidden family, mean and range of three runs", -20, 100, 20, left=170)
    pz = sorted(cal9.poison.unique()); N["chart_x3"] = panels({"Mean of six families": {"check": [pc9["check", p] for p in pz], "no defence": [pc9["no defence", p] for p in pz]}}, [f"{100 * p:g}%" for p in pz], "Detection as the calibration data is poisoned, final system, with and without the check", {"check": BLUE, "no defence": RED}, xlabel="attack flows in the calibration data", ylab="%", names={"check": "With the new check", "no defence": "No defence"}, h=180)

    # risk score
    rs = load("risk_samples"); ct = pd.crosstab(rs.truth, rs.verdict); md = rs.groupby("truth").risk.median(); h = rs[rs.truth == "password"]; un = h[h.verdict == "suspicious-unknown"]
    N.update(rk_n=len(h), rk_unknown=len(un), rk_missed=int((h.verdict == "benign").sum()), rk_named=int((h.verdict == "password").sum()), rk_wrong=int((~h.verdict.isin(["benign", "password", "suspicious-unknown"])).sum()), rk_ben=int(ct.loc["benign", "suspicious-unknown"]), rk_ben_n=int(ct.loc["benign"].sum()), rk_dos=int(ct.loc["dos", "dos"]), rk_dos_n=int(ct.loc["dos"].sum()), rk_m_b=md["benign"], rk_m_p=md["password"], rk_m_d=md["dos"],
             rk_top=int((un.top1 == "hs_300s_fail").sum()))
    import report_architecture                                          # section 04, continued: architecture, the seven nodes, federated learning
    N["arch_pages"] = report_architecture.pages()
    N["guide_page"] = report_architecture.p_guide(); N["lab_pages"] = report_architecture.p_labs()      # notebook guide; appendix A (notebooks 15-19)
    return N


def render():
    N = numbers(); src = (OUT / "report_template.html").read_text(encoding="utf-8")

    def fill(m):
        expr, _, spec = m.group(1).partition("|")
        return minus(format(eval(expr, {"__builtins__": {}}, N), spec.strip())) if spec else str(eval(expr, {"__builtins__": {}}, N))
    html = re.sub(r"\{\{(.+?)\}\}", fill, src)
    (OUT / "report.html").write_text(html, encoding="utf-8"); return OUT / "report.html"


def browser():
    found = [shutil.which(n) for n in ("msedge", "google-chrome", "chromium", "chrome")]
    found += [Path(os.environ.get(v, "")) / p for v in ("ProgramFiles(x86)", "ProgramFiles") for p in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")]
    return next((str(p) for p in found if p and Path(p).exists()), None)


if __name__ == "__main__":
    page = render(); print("written", page.relative_to(ROOT))
    if "--html" not in sys.argv:
        exe = browser()
        if not exe:
            sys.exit("no Edge or Chrome found: open report/report.html in a browser and print it to PDF")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            base = [exe, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp}", "--window-size=1200,1700", "--virtual-time-budget=4000"]
            dom = subprocess.run(base + ["--dump-dom", page.as_uri()], capture_output=True, timeout=180).stdout.decode("utf-8", "replace")
            fit = re.search(r'data-fit="([^"]*)"', dom); fit = fit.group(1) if fit else ""
            print("free space per page (mm):", fit or "unknown"); full = [p for p in fit.split() if int(p.split(":")[1]) < 1]
            tmp_pdf = Path(tmp) / PDF.name
            subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={tmp_pdf}", page.as_uri()], capture_output=True, timeout=180, check=True)
            try:                                                       # the browser says nothing when the target is locked, so print to a temporary file first
                shutil.copyfile(tmp_pdf, PDF)
            except PermissionError:
                sys.exit(f"{PDF.name} is open in another program: close it and run this again (report/report.html is up to date)")
        print("written", PDF.name); sys.exit(f"text runs into the footer on page(s) {full}" if full else 0)
