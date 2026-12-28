"""Pages of the report on the architecture, the seven nodes and federated learning (section 04, continued).

Everything is read from results/: the drawings of notebook 07 (results/figures/arch_*.png), the node summaries written by notebooks 08 to 14
(results/nodes/*.json) and the saved tables of experiments 1 to 9. No number is typed by hand. build_report.py calls pages()."""
import json, math
from html import escape
import numpy as np
import pandas as pd
import config as C

NODES = C.RES / "nodes"
NAME = dict(benign="benign", dos="denial of service", scan="scanning", password="password guessing", web="web attacks", botnet="botnet",
            exploits="exploits", fuzzers="fuzzers", generic="generic", other="other")
DATASET = dict(cic="CIC-IDS2017", unsw="CIC-UNSW-NB15")
load = lambda n: pd.read_csv(C.RES / f"{n}.csv")


# ------------------------------------------------------------------ html helpers
def page(num, title, body, lead=None):
    return (f'<div class="page"><section><div class="num">{num}</div><h2>{title}</h2>' + (f'<p class="lead">{lead}</p>' if lead else "")
            + body + "</section></div>\n")


def img(name, cap=None, maxh=None, top=2.4):
    st = f"margin-top:{top}mm" + (f";max-height:{maxh}mm;width:auto;max-width:100%;margin-left:auto;margin-right:auto" if maxh else "")
    return f'<img class="shot" style="{st}" src="../results/figures/{name}.png" alt="{escape(cap or name)}">' + (f'<p class="cap">{cap}</p>' if cap else "")


def table(head, rows, widths=None, size=8.6, top=2.4):
    cg = "<colgroup>" + "".join(f'<col style="width:{w}%">' if w else "<col>" for w in widths) + "</colgroup>" if widths else ""
    th = "<tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="dense" style="font-size:{size}pt;margin-top:{top}mm">{cg}{th}{tr}</table>'


def h3(s, top=4):
    return f'<h3 style="margin-top:{top}mm;margin-bottom:1mm">{s}</h3>'


def soft(s, title=None):
    return f'<div class="soft">{f"<b>{title}</b> " if title else ""}{s}</div>'


pct = lambda v, d=1: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{d}f}%"
num = lambda v, d=3: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"
fams = lambda l: ", ".join(NAME.get(f, f) for f in l) if l else "none"


# ------------------------------------------------------------------ data
def nodes():
    J = {o: json.load(open(NODES / f"node_{o}.json")) for o in C.ORGS}
    K = json.load(open(NODES / "coordinator.json"))
    return J, K


def bad9(l):
    """'dos (run 30)' entries grouped by family: 'dos (runs 30, 32)'."""
    g = {}
    for x in l:
        f, r = x.split(" (run "); g.setdefault(f, []).append(r.rstrip(")"))
    return "; ".join(f"{NAME[f]} (run{'s' if len(r) > 1 else ''} {', '.join(r)})" for f, r in g.items())


def saved_rows(o):
    """This organisation's rows in the saved experiments."""
    r = {}
    e3 = load("exp3_immunity"); x = e3[(e3.org == o) & ~e3.is_victim & (e3.hit_n == 200)]
    r["e3_before"], r["e3_after"], r["e3_ctrl"] = (float(x[c].mean()) if len(x) else np.nan for c in ("rate_before", "rate_after", "rate_control"))
    e2 = load("exp2_unseen"); y = e2[e2.org == o].groupby("variant").rate.mean(); r["e2"] = y.to_dict()
    e4 = load("exp4_sharing_groups"); z = e4[e4.org == o]
    r["e4"] = {f"{a} ({p})": float(g.detection.mean()) for (a, p), g in z.groupby(["arm", "phase"])}
    e9 = load("exp9_members"); w = e9[(e9.org == o) & (e9.attack == "none") & (e9.noise == "none")]
    r["e9"] = w.groupby("arm").detection.mean().to_dict(); r["e9_fa"] = w.groupby("arm").false_alarm.mean().to_dict(); r["e9_f1"] = w.groupby("arm").known_f1.mean().to_dict()
    r["e9_hidden"] = sorted(w.hidden.unique())
    ev = e9[(e9.org == o) & (e9.arm == "everything on")]; r["e9_all"] = float(ev.detection.mean()) if len(ev) else np.nan
    e1 = load("exp1_summary"); r["e1"] = e1[e1.org == o].groupby("model")[["macro_f1", "false_alarm"]].mean().to_dict("index")
    k8 = load("exp8_known"); r["k8"] = k8[k8.org == o][["ours", "xgboost", "false_alarm"]].mean().to_dict()
    fc = load("federation_check"); r["fc"] = fc[fc.org == o].groupby("method").macro_f1.mean().to_dict()
    return r


# ------------------------------------------------------------------ pages
def p_overview(J, K, F):
    rows = []
    for o in C.ORGS:
        j = J[o]
        rows.append([f"<b>{o}</b>", "organisation", f"{DATASET[j['network']]}", f"{j['rows']['train'] + j['rows']['calib'] + j['rows']['test']:,} flows of {j['benign_hosts']} hosts, scaling, keys, own models",
                     "signed update Δ", "shared model g", f"{9 + C.ORGS.index(o):02d}"])
    rows.append(["<b>Coord.</b>", "server", "both groups", "public keys, last rounds, released models", "shared model g", "signed updates", "08"])
    body = img("arch_system", "The seven nodes. Red: the only thing an organisation sends (a signed update). Dashed: the shared model it receives.")
    body += table(["Node", "Kind", "Network", "What it holds", "Sends", "Receives", "Notebook"], rows, [7, 11, 15, 33, 14, 12, 8], 8.0)
    body += soft(f"Training a model together without moving data is <b>federated learning</b>. Here the shared model has {F['n_params']:,} numbers. Each round a member sends a signed change of these numbers "
                 f"({F['msg_bytes']:,} bytes and a 64-byte signature) and never a flow. In experiments 1 to 3 and 5 to 7 all six organisations formed one group. Experiment 4 showed that members of the same network "
                 "should share, so experiment 4 and the final system (experiment 9) use two groups, A-B-C and D-E-F, each with the same coordinator protocol.", "Why this architecture.")
    return page("04 · ARCHITECTURE OVERVIEW", "The federated system at a glance", body,
                "Seven nodes take part: six organisations that hold traffic and one coordinator that holds none. The pages of section 04 describe each node and every design we used; notebooks 07 to 14 run every step and show its output.")


def p_pipeline(F):
    fs = json.load(open(C.PROC / "features.json"))["flow"]
    host = [c for c in json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"] if c not in fs]
    body = img("arch_pipeline") + img("arch_partition", top=3)
    body += h3(f"The {F['n_in']} numbers a model sees for every flow")
    body += (f'<p style="font:7.4pt/1.5 var(--mono);color:#33353b"><b style="font-family:var(--body)">{len(fs)} flow features:</b> ' + escape(", ".join(fs)) + "</p>"
             + f'<p style="font:7.4pt/1.5 var(--mono);color:#33353b;margin-top:1.6mm"><b style="font-family:var(--body)">{len(host)} host-behaviour features</b> (hs = per source host, hp = per source-destination pair; '
             "nflows = flows in the window, ndst = distinct destinations, nports = distinct ports, fail = share of flows with no reply or a reset, cv = irregularity of the gaps between flows): "
             + escape(", ".join(host)) + "</p>")
    body += soft("Labels are mapped to families in <code style='display:inline;font-size:8.4pt'>src/data.canon</code>: DoS and DDoS become denial of service; PortScan and Reconnaissance become scanning; FTP- and SSH-Patator become password guessing; "
                 "Heartbleed, infiltration, shellcode, backdoor, analysis and worms become other. Timestamps are read day first. Host windows count only flows strictly before the current one.", "Details.")
    return page("04 · DATA PIPELINE", "From public files to the input of a model", body,
                f"Steps 1 to 5 simulate what each organisation's own flow meter would record. Step 6 happens inside each node with its own statistics. We read {F['raw']:,} flows and kept {F['clean']:,}.")


def p_nodes(J, F):
    rows = []
    for o in C.ORGS:
        j = J[o]; tr = {k: v for k, v in j["train_by_family"].items() if k != "benign"}
        rows.append([f"<b>{o}</b>", DATASET[j["network"]], str(j["benign_hosts"]), f"{j['train_by_family'].get('benign', 0):,} benign; " + "; ".join(f"{NAME[k]} {v:,}" for k, v in tr.items()),
                     f"{j['rows']['calib']:,}", f"{j['rows']['test']:,}", ", ".join([o] + j["peers"]), fams(j["victim_of"]), (("exp 6-7: " + fams(j["bad_in"]) if j["bad_in"] else "") + ("; " if j["bad_in"] and j["bad_in_exp9"] else "") + ("exp 9: " + bad9(j["bad_in_exp9"]) if j["bad_in_exp9"] else "")) if (j["bad_in"] or j["bad_in_exp9"]) else "never"])
    body = img("arch_nodes", "Training rows (left) and test attack rows (right) of each node. Every node is tested on every family of its network, including families it never trains on.", 50)
    body += table(["Node", "Dataset", "Hosts", "Training rows", "Calib.", "Test", "Final group", "First victim for", "Malicious member in"], rows, [5, 11, 6, 26, 7, 7, 8, 12, 18], 7.6)
    page_ = page("04 · THE NODES", "Six organisation nodes, side by side", body, "The six organisations differ in their hosts and attacks. Calibration flows are benign flows a node never trained on; they set its thresholds. The first victim reports a hidden attack; the malicious member signs harmful updates in the tampering experiments.")
    return page_


def p_inside(F):
    rows = [["Flow meter", "records every connection as one flow of measurements (CICFlowMeter)", "simulated by the datasets", "its own traffic", "no"],
            ["Feature builder", f"{F['n_flow']} flow measurements plus {F['n_host']} host-behaviour measurements over the past 60 and 300 seconds", "src/features.py", "its own flows", "no"],
            ["Scaler", "signed log, z-score with its own benign mean and std, clip to ±10", "src/models.Scaler", "its benign training flows", "no"],
            ["Splits", "first 60% of benign time for training, last 40% alternating calibration and test blocks", "src/partitions.py", "its flows", "no"],
            ["Local trainer", "one pass of Adam (or DP-SGD) over its rows, starting from the shared model", "models.local_train, improve.dp_train", "its training rows and report", "no"],
            ["Signer", "Ed25519 signature over member id, round and update", "src/federated.py", "its private key", "<b>signed Δ</b>"],
            ["Thresholds", "conformal thresholds, or p-value tables and one threshold (design 4); checked before use", "models.conformal_tau, evidence", "its calibration flows", "no"],
            ["Own models", "a two-head model trained alone, and a larger model that names attacks", "models.Detector, improve.OwnModel", "its training rows", "no"],
            ["Detector", "combines shared and own scores into one alarm at 1% false alarms", "evidence.EvidenceDetector", "live flows", "no"],
            ["Alert and risk score", "0-100 score and a label: known family, suspicious-unknown or benign", "src/risk.py", "live flows", "no"],
            ["Analyst report", "confirmed flows of a new attack join its training rows from round 7", "improve.spread_report", "confirmed flows", "no"]]
    body = img("arch_node") + table(["Component", "What it does", "Code", "Data it uses", "Leaves?"], rows, [16, 42, 18, 16, 8], 8.2)
    return page("04 · INSIDE A NODE", "Every component of an organisation node", body, "All six organisation nodes run the same eleven components. Only one of them, the signer, produces something that leaves the node.")


def p_node(o, j, F, K):
    s = saved_rows(o); M = {m["model"]: m for m in j["models"]}; fam = sorted(j["tested_on"])
    unseen = [f for f in fam if f not in j["trains_on"] and f != "other"]
    det_mean = lambda m: np.nanmean([m.get(f"det_{f}", np.nan) for f in unseen]) if unseen else np.nan
    role = [["Network", f"{DATASET[j['network']]} (network {'1' if j['network'] == 'cic' else '2'})"], ["Benign source hosts", f"{j['benign_hosts']} (no other node has them)"],
            ["Attack families in its training data", fams(j["trains_on"])], ["Families it is tested on", fams(fam)], ["Families it never trains on", fams(unseen)],
            ["Rows it holds", f"{j['rows']['train']:,} training, {j['rows']['calib']:,} calibration, {j['rows']['test']:,} test"],
            ["Training rows by family", "; ".join(f"{NAME[k]} {v:,}" for k, v in j["train_by_family"].items())],
            ["Sharing group", f"all six in experiments 1-3 and 5-7; {', '.join([o] + j['peers'])} in experiment 4 and the final system"],
            ["First victim for", fams(j["victim_of"])], ["Malicious member in", (fams(j["bad_in"]) + " (experiments 6-7)" if j["bad_in"] else "") + ("; " if j["bad_in"] and j["bad_in_exp9"] else "") + (bad9(j["bad_in_exp9"]) + " (experiment 9)" if j["bad_in_exp9"] else "") or "never"]]
    P = j["params"]; own = M.get("large own model", {}); xg = M.get("XGBoost", {}); lr = M.get("logistic regression", {}); iso = M.get("Isolation Forest (flow only)", {})
    th = M.get("two-head (section 6)", {}); d4 = j["design4_alone"]
    models = [["<b>1 · Shared two-head model</b>", "MLP 98-64-32-10 + autoencoder 98-32-8-32-98", f"{P['two_head']:,}", "federated: every group member, 1 pass per round", "updates only",
               (f"final system, hidden attack: {pct(s['e9'].get('shared'), 0)} shared" if s["e9"] else f"exp 3, hidden attack: {pct(s['e3_before'], 0)} before, {pct(s['e3_after'], 0)} after a report")],
              ["<b>2 · Own two-head model</b>", "the same", f"{P['two_head']:,}", "its own data, 10 passes", "never", f"macro-F1 {num(j['macro_f1_alone'], 2)}, false alarms {pct(j['false_alarm'], 2)}, τ1 = {j['tau1']:.2e}, τ2 = {j['tau2']:.3f}"],
              ["<b>3 · Large own model</b>", "196 inputs (98 scaled + 98 ranks) → 256 → 128 → 10", f"{P['own_large']:,} + quantile table", "its own data, 30 passes, AdamW", "never",
               f"macro-F1 {num(own.get('macro_f1_known'), 2)}, false alarms {pct(own.get('false_alarm'), 2)}; saved runs 11-13: {num(s['k8'].get('ours'), 2)}"],
              ["<b>4 · DP-SGD version of 1</b>", "the same as 1", f"{P['two_head']:,}", "per-flow clipping + Gaussian noise", "updates only", f"σ = {j['sigma_first']:.3f} (first setting), {j['sigma_final']:.3f} (final); update norm {j['dp_update_norm']:.2f} against {j['update_norm']:.2f}"],
              ["<b>5 · Detector (design 4), alone</b>", "p-values of own 1 and own 2, summed, one threshold", "no weights", "its calibration flows", "never", f"threshold {d4['threshold_on_evidence']:.2f}, false alarms {pct(d4['false_alarm'], 2)}"],
              ["<b>6 · XGBoost</b> (baseline)", "150 trees, depth 6, histogram method", "–", "its own data, all rows", "never", f"macro-F1 {num(xg.get('macro_f1_known'), 2)}, false alarms {pct(xg.get('false_alarm'), 2)}; saved: {num(s['k8'].get('xgboost'), 2)}"],
              ["<b>7 · Logistic regression</b>", "linear, 10 classes, 300 iterations", "990", "50,000 of its rows", "never", f"macro-F1 {num(lr.get('macro_f1_known'), 2)}, false alarms {pct(lr.get('false_alarm'), 2)}"],
              ["<b>8 · Isolation Forest</b>", "100 trees, flow features only", "–", "50,000 of its benign flows", "never", f"false alarms {pct(iso.get('false_alarm'), 2)}; unseen families {pct(det_mean(iso), 0)}"]]
    first = (h3("Identity and role", 0) + table(["", ""], role, [30, 70], 8.4, 1)
             + h3("Every model this node runs") + table(["Model", "Architecture", "Parameters", "Trained on", "Leaves?", "Measured at this node (live, notebook " + f"{9 + C.ORGS.index(o):02d})"], models, [17, 21, 10, 15, 8, 29], 7.7, 1)
)
    # second page
    mlist = [("two-head", th), ("large own", own), ("XGBoost", xg), ("log. regr.", lr), ("Isol. Forest", iso)]
    drows = []
    for f in fam:
        drows.append([f"<b>{NAME[f]}</b>", "yes" if f in j["trains_on"] else "<b>no</b>"] + [pct(m.get(f"det_{f}"), 1) for _, m in mlist] + [pct(d4.get(f"det_{f}"), 1)])
    drows.append(["<b>false alarms</b>", ""] + [pct(m.get("false_alarm"), 2) for _, m in mlist] + [pct(d4.get("false_alarm"), 2)])
    drows.append(["<b>macro-F1, known</b>", ""] + [num(m.get("macro_f1_known"), 2) for _, m in mlist] + ["–"])
    sc = j["signature_checks"]
    rnd = [["Local pass over its rows", f"{j['local_pass_seconds']:.1f} s"], ["Size of its update (L2 norm)", f"{j['update_norm']:.3f}"], ["Message", f"{j['message_bytes']:,} bytes + 64-byte Ed25519 signature"]]
    rnd += [[k[0].upper() + k[1:], "accepted" if v else "<b>rejected</b>"] for k, v in sc.items()]
    sv = [["Experiment 1, first two-head detector", f"macro-F1 {num(s['e1'].get('two-layer (ours)', {}).get('macro_f1'), 2)}, XGBoost (50,000 rows) {num(s['e1'].get('XGBoost', {}).get('macro_f1'), 2)}, logistic regression {num(s['e1'].get('Logistic Regression', {}).get('macro_f1'), 2)}"],
          ["Final own model against XGBoost (runs 11-13)", f"{num(s['k8'].get('ours'), 3)} against {num(s['k8'].get('xgboost'), 3)}, false alarms {pct(s['k8'].get('false_alarm'), 2)}"],
          ["Federation check, macro-F1", ", ".join(f"{k} {v:.2f}" for k, v in s["fc"].items())],
          ["Experiment 2, hidden family, alone", ", ".join(f"{k} {100 * v:.0f}%" for k, v in s["e2"].items()) or "–"],
          ["Experiment 3, as a protected member", f"{pct(s['e3_before'], 0)} before, {pct(s['e3_after'], 0)} after a report, {pct(s['e3_ctrl'], 0)} in the control" if not math.isnan(s["e3_before"]) else "–"]]
    if s["e9"]:
        sv.append(["Experiment 9, final system (" + ", ".join(s["e9_hidden"]) + ")", ", ".join(f"{k} {100 * v:.0f}%" for k, v in s["e9"].items()) + f"; everything on {pct(s['e9_all'], 0)}"])
    else:
        sv.append(["Experiment 9, final system", "not measured here: this node is the first victim for every hidden family of its network, so it reports and is not counted"])
    second = (h3("What it detects at 1% false alarms, by model (live)", 0)
              + table(["Family", "Trained here", "Two-head", "Large own", "XGBoost", "Log. regr.", "Isol. Forest", "Design 4 alone"], drows, [19, 10, 11, 11, 11, 11, 13, 14], 8.2, 1)
              + '<p class="cap">Every model is trained on this node’s data only and judged at a conformal threshold set on its own 30,000 calibration flows (α = 1%). Families marked "no" were never in its training rows.</p>'
              + img(f"node_{o}_scores", "Scores of its own two-head model: its benign calibration flows against each test family (log scale). Dashed line: its threshold at 0.5% per layer.", 60, 3)
              + img(f"node_{o}_loss", "Training of its own two-head model, ten passes: class-weighted cross-entropy (left) and reconstruction error on benign flows (right).", 44, 3))
    third = (h3("This node in one federated round (live)", 0) + table(["", ""], rnd, [40, 60], 8.4, 1)
             + soft(f"The node starts from the initial shared model, trains one pass over its {j['rows']['train']:,} training rows, and sends Δ with its signature. The coordinator accepts it once. A copy with one number changed, "
                    "the same message sent again, and the update signed with another member's key are all refused. With the final privacy setting the same pass uses DP-SGD: clipping each flow's gradient to 32 and adding Gaussian noise "
                    f"with σ = {j['sigma_final']:.3f} gives an update of norm {j['dp_update_norm']:.2f}.", "What happened.")
             + h3("This node in the saved experiments") + table(["Experiment", "Result at node " + o], sv, [32, 68], 8.4, 1))
    lead = f"Organisation {o} holds {j['rows']['train']:,} training flows of {j['benign_hosts']} hosts in {DATASET[j['network']]}, trains on {fams(j['trains_on'])}, and is tested on families it has never met. All values below were measured on its own data."
    return (page(f"04 · NODE {o}", f"Organisation {o}", first, lead) + page(f"04 · NODE {o}, CONTINUED", f"Organisation {o}: what each model detects", second)
            + page(f"04 · NODE {o}, CONTINUED", f"Organisation {o}: one federated round, and the saved results", third))


def p_coord(K, F):
    t = load_round()
    hold = [["Public keys", "one 32-byte Ed25519 public key per member"], ["Last accepted round", "per member; an update with an older or equal round is a replay"], ["Released models", "every version of the shared model (the final detector uses the last three)"],
            ["The Guard's list", "members dropped for the rest of the training, and why"], ["Never", "flows, labels, IP addresses, scaling statistics, calibration data, thresholds, own models, private keys"]]
    sig = [[k[0].upper() + k[1:], "accepted" if v else "<b>rejected</b>"] for k, v in K["signature_tests"].items()]
    body = img("arch_coordinator") + img("arch_message", top=2) + '<div class="cols c2" style="margin-top:2mm"><div>' + h3("What it holds", 0) + table(["", ""], hold, [32, 68], 8.2, 1) + "</div><div>" + h3("Signature tests (live)", 0) + table(["Received", "Verdict"], sig, [70, 30], 8.2, 1) + "</div></div>"
    p1 = page("04 · COORDINATOR NODE", "The coordinator: what it checks and what it keeps", body, "The coordinator is the only node without traffic. It decides which updates count, and how they are combined.")
    E = pd.read_csv(NODES / "coordinator_round_eval.csv"); L = pd.read_csv(NODES / "coordinator_round_log.csv")
    piv = E.pivot(index="round", columns="member", values="detection"); fa = E.pivot(index="round", columns="member", values="false_alarm")
    mem = list(piv.columns)
    rr = [[str(r)] + [f"{L[(L['round'] == r) & (L.member == m)].update_norm.iloc[0]:.2f}" for m in K["group"]] + [pct(piv.loc[r, m], 0) for m in mem] + [pct(fa.loc[r, m], 1) for m in mem] + ["yes" if r > C.ROUNDS_PRE else ""] for r in piv.index]
    d4 = pd.DataFrame(K["design4"]); d4r = [[r.detector, r.member, pct(r.detection, 1), pct(r.false_alarm, 2)] for r in d4.itertuples()]
    g = K["guard"]; ad = K["aggregation_distance"]
    gr = [["no attack", g["none"]], ["update reversed", g["reverse"]], ["update scaled 20 times", g["scale"]], ["half the labels flipped", g["flip"]]]
    rules = ["fedavg", "clip", "median", "multikrum", "clip+multikrum", "Guard + fedavg"]
    ar = [[r] + [num(ad[a][r], 2) for a in ("none", "reverse", "scale", "flip")] for r in rules]
    spy = [[k.split(" / ")[0], k.split(" / ")[1].replace("1 flows", "1 flow"), v] for k, v in K["spy"].items()]
    body2 = (img("node_coordinator_rounds", "A full training of the group A-B-C through the coordinator (notebook 08). The hidden family is password guessing; A reports it from round 7 (red line).", 50, 0)
             + table(["Round"] + [f"‖Δ‖ {m}" for m in K["group"]] + [f"detected at {m}" for m in mem] + [f"false alarms {m}" for m in mem] + ["report"], rr, None, 7.8, 2)
             + h3("The same run with the final detector (design 4)") + table(["Detector", "Member", "Hidden attack detected", "False alarms"], d4r, [50, 12, 20, 18], 8.0, 1)
             + soft(f"B and C caught {pct(K['detection_round6'], 0)} of the hidden attack after round 6, before any report: inside network 1 these flows look unlike normal traffic. With design 1 (one shared model, a threshold per layer), "
                    f"detection at B fell in rounds 9 and 10 once the shared classifier learned a password class from A's report, and B's recalibrated threshold rose. That weakness led to designs 2 to 4; the table above shows the final detector on the same run. "
                    f"Every honest update stayed far inside the Guard's limits (largest size ratio {K['max_size_ratio_honest']:.2f} of 5, largest harm {K['max_harm_honest']:.2f} of 0.8), so all {K['updates_accepted']} of {K['updates_received']} updates were accepted.", "What the run shows."))
    p2 = page("04 · COORDINATOR NODE, CONTINUED", "A live training run through the coordinator", body2)
    body3 = ('<div class="cols c2"><div>' + h3("A malicious member B, first round (live)", 0) + table(["B's update", "Guard verdict"], gr, [55, 45], 8.4, 1) + "</div><div>"
             + h3("The privacy spy on member A's update (live)", 0) + table(["Noise", "Flows in update", "Spy beats guess"], spy, [42, 28, 30], 8.4, 1) + "</div></div>"
             + h3("What each aggregation rule makes of the same updates (live)") + table(["Rule", "No attack", "Reversed", "Scaled 20x", "Labels flipped"], ar, [28, 18, 18, 18, 18], 8.4, 1)
             + '<p class="cap">Relative distance of the combined update from the weighted average of the honest members A and C (0 = the same). FedAvg is dragged far away by a scaled update; the Guard removes the bad update entirely, so its result is the honest average.</p>'
             + soft(f"The spy divides the change of the first layer's weights by the change of its bias, which gives back an input flow when one flow dominates a unit. Without noise it rebuilt the flow better than an equal number of guesses from real benign flows in most tries; with the final privacy setting "
                    f"(DP-SGD, ε = 3, clip 32, batch 8,192, σ = {K['sigma_A_final']:.2f} for A) it never did.", "Spy.")
             + h3("Weight of each member in FedAvg") + group_weights())
    p3 = page("04 · COORDINATOR NODE, CONTINUED", "Tampering, aggregation rules and the spy, on real updates", body3)
    return p1 + p2 + p3


def load_round():
    return pd.read_csv(NODES / "coordinator_round_log.csv")


def group_weights():
    rows = []
    for net in ("cic", "unsw"):
        grp = [o for o in C.ORGS if C.ORG_NETWORK[o] == net]; n = {o: json.load(open(NODES / f"node_{o}.json"))["rows"]["train"] for o in grp}; t = sum(n.values())
        rows.append([f"<b>{DATASET[net]}</b>"] + [f"{o}: {n[o]:,} rows, weight {n[o] / t:.3f}" for o in grp])
    return table(["Group", "Member", "Member", "Member"], rows, [22, 26, 26, 26], 8.2, 1)


def p_fl(F, J):
    from src.improve import NOISE_OLD, NOISE_NEW
    Q = json.load(open(NODES / "fl_models.json"))
    steps = [["1", "Send", f"the coordinator sends the global <b>shared two-head model</b> g<sub>r</sub> (models.Detector: Layer 1 MLP classifier + Layer 2 autoencoder, {F['n_params']:,} numbers) to every member of the group", "all"],
             ["2", "Train", "each member trains its copy of the shared model for one pass of Adam (learning rate 2·10⁻³, batch 512) over its own rows, plus its confirmed report from round 7; with privacy on, DP-SGD. Its own large model, XGBoost and the other baselines are not touched", "member"],
             ["3", "Difference", f"Δ = w − g<sub>r</sub>: the change of all {F['n_params']:,} numbers of the shared model, {len(Q['tensors'])} tensors ({F['n_clf']:,} of Layer 1, {F['n_ae']:,} of Layer 2)", "member"],
             ["4", "Sign", "σ = Ed25519(private key, id ‖ r ‖ Δ)", "member"],
             ["5", "Send", f"(Δ, σ): {F['msg_bytes']:,} + 64 bytes", "member"],
             ["6", "Check", "signature valid with the member's public key, and round newer than its last accepted round", "coordinator"],
             ["7", "Guard", "drop a member whose update is more than 5 x the median size, or that makes every other member call its own normal flows attacks (cross-entropy above 0.8 on 4,000 normal flows)", "coordinator (exp 8, 9)"],
             ["8", "Combine", "g<sub>r+1</sub> = g<sub>r</sub> + Σ n<sub>m</sub> Δ<sub>m</sub> / Σ n<sub>m</sub> over accepted members (FedAvg), n<sub>m</sub> = training rows", "coordinator"],
             ["9", "Release", "g<sub>r+1</sub> goes to every member; the coordinator keeps the version", "coordinator"]]
    body = img("arch_fl_round", maxh=118) + table(["#", "Step", "What happens", "Where"], steps, [4, 11, 68, 17], 8.2)
    p1 = page("04 · FEDERATED LEARNING", "One federated round, step by step", body, "This is the loop of src/federated.py and src/improve.py. Notebook 08 runs it with every step logged.")
    hp = [["Rounds", f"{C.ROUNDS_PRE} before the report, {C.ROUNDS_POST} after; one local pass per round"], ["Optimiser", f"Adam, learning rate {C.LR}, batch {C.BS}; a new optimiser every round"],
          ["Loss", "class-weighted cross-entropy (Layer 1) plus reconstruction error on benign flows (Layer 2)"], ["Combination", "FedAvg weighted by training rows; tested alternatives: clip to median norm, coordinate median, Multi-Krum (f = 1), clip + Multi-Krum"],
          ["Federation check", "FedProx (μ = 0.01) against FedAvg, local only and pooled data"], ["Report", "200 confirmed flows spread over the incident, repeated to about 10% of the victim's rows (at most 50 copies)"],
          ["Privacy, first setting", f"DP-SGD with Opacus, ε = {NOISE_OLD['eps']}, clip {NOISE_OLD['clip']:g}, batch {NOISE_OLD['bs']}, δ = 10⁻⁵ over all rounds"],
          ["Privacy, final setting", f"ε = {NOISE_NEW['eps']}, clip {NOISE_NEW['clip']:g}, batch {NOISE_NEW['bs']:,}, learning rate {NOISE_NEW['lr']}, last {NOISE_NEW['last']} released models averaged"],
          ["Seeds", "a run is one seed; member m in round r trains with seed + 100 r + index of m"]]
    fc = load("federation_check").groupby("method").macro_f1.agg(["mean", "min", "max"])
    fcr = [[k, f"{r['mean']:.3f}", f"{r['min']:.3f} to {r['max']:.3f}"] for k, r in fc.iterrows()]
    rules = [["FedAvg", "Σ n<sub>m</sub> Δ<sub>m</sub> / Σ n<sub>m</sub>", "every experiment"], ["Clip", "each Δ scaled down to the median norm, then FedAvg", "experiment 6"],
             ["Median", "the median of every number over the members", "experiment 6"], ["Multi-Krum", "keep the n − f updates closest to the others (f = 1), average them", "experiments 6, 7"],
             ["Clip + Multi-Krum", "both", "experiments 6, 7"], ["Guard + FedAvg", "drop members that fail the size or harm test, average the rest", "experiments 8, 9"]]
    body = (img("arch_fl_timeline") + table(["Setting", "Value"], hp, [24, 76], 8.2)
            + '<div class="cols c2" style="margin-top:2mm"><div>' + h3("Aggregation rules", 0) + table(["Rule", "How", "Used in"], rules, [26, 50, 24], 7.9, 1) + "</div><div>"
            + h3("Federation check (saved, macro-F1)", 0) + table(["Method", "Mean", "Range over members"], fcr, [44, 20, 36], 7.9, 1) + "</div></div>")
    p2 = page("04 · FEDERATED LEARNING, CONTINUED", "Ten rounds, the immunity test, and every setting", body)
    return p1 + p2


def p_fl_models():
    """Six pages from notebook 22 (results/nodes/fl_models.json): every model by name, the update tensor by tensor, a live round, every setting, what stays home."""
    Q = json.load(open(NODES / "fl_models.json")); P = Q["params"]
    yes = lambda f: f"<b>{f}</b>" if f.startswith("yes") else f
    head = ["Model", "Name in the code", "What it is", "Parameters", "Federated?", "What leaves the node", "Used in"]
    mrow = lambda m: [f"<b>{m['n']} · {m['model']}</b>", m["code"].replace(" · ", "<br>"), m["what"], f"{m['params']:,}" if m["params"] else "–", yes(m["federated"]), m["leaves"], m["used"]]
    shared = [m for m in Q["models"] if m["n"] <= 6]; home = [m for m in Q["models"] if m["n"] > 6]
    W = [14, 15, 24, 8, 14, 10, 15]
    body = (table(head, [mrow(m) for m in shared], W, 7.8, 1)
            + soft(f"Federated learning trains exactly one model: the shared two-head model, {P['shared']:,} numbers ({P['layer1']:,} in Layer 1, the supervised classifier; {P['layer2']:,} in Layer 2, the one-class autoencoder). "
                   "Models 2 to 5 are the same network trained in another way: with privacy noise, with FedProx, with a robust combination rule, or behind the coordinator's update tests. Model 6 is built from models every member has "
                   "already received, so it needs no extra round and costs no extra privacy.", "How to read it."))
    p1 = page("04 · FEDERATED LEARNING, CONTINUED", "Every model, part 1: the shared model and the five ways it is federated", body,
              f"Thirteen models are trained in this project. Only one is shared: the two-head model. This page lists it and its variants; the next page lists the {len(home)} models that never leave a node (notebook 22, part 1).")
    body = (table(head, [mrow(m) for m in home], W, 7.8, 1)
            + soft(f"Models 7 to 13 are trained by one member on its own data and never leave it. The own two-head model and the pooled model are the yardsticks of the federation check: training alone is the floor, pooling everyone's raw data "
                   f"(which a real federation forbids) is the ceiling. The own large model ({P['own_large']:,} numbers) is kept home on purpose, because its rank table describes the member's own traffic. "
                   f"XGBoost, logistic regression ({P['logreg']:,} numbers) and Isolation Forest are the outside baselines of experiments 1 and 2.", "How to read it."))
    p2 = page("04 · FEDERATED LEARNING, CONTINUED", "Every model, part 2: the models that never leave a node", body, "None of these models is sent to the coordinator or to another member, in any experiment (notebook 22, part 1).")
    trows = [[f"<code>{t['tensor']}</code>", t["part"], t["shape"], f"{t['numbers']:,}", f"{t['first_byte']:,} to {t['last_byte']:,}"] for t in Q["tensors"]]
    body = (table(["Tensor", "Part of the shared model", "Shape", "Numbers", "Bytes in the message"], trows, [20, 30, 14, 14, 22], 8.4, 1)
            + soft(f"Bytes 0 to 4 hold the member id (1 byte) and the round number (4 bytes). Then come the {P['shared']:,} numbers of Δ as 4-byte floats, tensor after tensor in the order above: "
                   f"{Q['message_bytes']:,} bytes in all. The member signs exactly these bytes with its Ed25519 key and sends the 64-byte signature next to them. Nothing else of the member is in the message: "
                   "not its flows, its labels, its scaler, its thresholds, nor any of its other models.", "The message."))
    p3 = page("04 · FEDERATED LEARNING, CONTINUED", "What travels in one update, tensor by tensor", body, "An update is the change of the shared model's numbers in a fixed order (notebook 22, part 2).")
    R = Q["round"]
    mrows = [[f"<b>{m['member']}</b>", f"{m['rows']:,}", f"{R['weights'][m['member']]:.3f}", f"{m['seconds']:.1f} s", f"{m['norm']:.3f}", f"{m['norm_layer1']:.3f}", f"{m['norm_layer2']:.3f}", "accepted" if m["accepted"] else "<b>rejected</b>"] for m in R["members"]]
    rrows = [[r["rule"], f"{r['norm']:.3f}", f"{r['distance_to_fedavg']:.3f}"] for r in R["rules"]]
    body = (table(["Member", "Training rows", "FedAvg weight", "Local pass", "‖Δ‖", "‖Δ‖ Layer 1", "‖Δ‖ Layer 2", "Coordinator"], mrows, [11, 14, 12, 12, 10, 13, 13, 15], 8.4, 1)
            + img("fl_update_tensors", "How much each tensor of the shared model moved in round 1, per member. The autoencoder's first and last layers move most.", 70, 3)
            + '<div class="cols c2" style="margin-top:2mm"><div>' + h3("The same three updates, combined five ways", 0)
            + table(["Rule", "Size of the step", "Distance to FedAvg"], rrows, [40, 30, 30], 8.2, 1) + "</div><div>"
            + soft(f"FedAvg weights each member by its training rows. Computed by hand it equals src/federated.py · aggregate exactly. The global model moved by {R['fedavg_norm']:.3f}. "
                   "Clipping barely changes honest updates; the median and Multi-Krum move further from FedAvg, which is the price they pay for resisting a malicious member.", "What it shows.") + "</div></div>")
    p4 = page("04 · FEDERATED LEARNING, CONTINUED", f"One live round in network 1 ({', '.join(R['group'])}), member by member", body,
              "The three members start from the same initial shared model, train one pass each, sign, and the coordinator checks and combines (notebook 22, parts 3 and 4).")
    shead = ["Exp.", "Question", "Who federates", "Models", "Combination", "Privacy", "Attacker", "Rounds", "Code"]; sw = [5, 11, 11, 14, 14, 15, 10, 9, 11]
    srow = lambda s: [f"<b>{s['exp']}</b>", s["question"], s["group"], s["model"], s["rule"], s["privacy"], s["attacker"], s["rounds"], s["code"]]
    early = [x for x in Q["settings"] if x["exp"] in ("1", "2", "check", "3", "4")]; late = [x for x in Q["settings"] if x not in early]
    body = (table(shead, [srow(x) for x in early], sw, 8.2, 1)
            + soft("Experiments 1 and 2 train nothing together: they measure each member alone, as the starting point. The federation check asks whether federated training works at all, against training alone and pooling everyone's data. "
                   "Experiment 3 adds the report of a confirmed attack after round 6, with a control run that gets the same extra rounds without it. Experiment 4 compares three groups with the same training effort and found that "
                   "sharing inside one network works better than sharing across all six.", "Why these settings."))
    p5 = page("04 · FEDERATED LEARNING, CONTINUED", "Every federated setting, part 1: experiments 1 to 4", body, "The shared model is the same in every experiment. What changes is who trains it together, how the updates are combined, the privacy noise and the attacker (notebook 22, part 5).")
    body = (table(shead, [srow(x) for x in late], sw, 8.2, 1)
            + soft("Experiments 5 to 7 keep all six members together and add, one at a time and then together, privacy noise, a malicious member and robust combination rules. Following experiment 4, experiments 8 and 9 federate the three "
                   "members of the victim's network only, put the coordinator's update tests in front of FedAvg, and use the final privacy setting.", "Why these settings."))
    p5 += page("04 · FEDERATED LEARNING, CONTINUED", "Every federated setting, part 2: experiments 5 to 9", body, "Privacy, a malicious member, both together, the fixes and the final system (notebook 22, part 5).")
    hrows = [[f"<b>{a}</b>", b] for a, b in Q["home"]]
    zrows = [[f"<b>{z['node']}</b>", f"{z['raw_training_flows']:,}", f"{z['calibration_flows']:,}", f"{z['scaler_numbers']:,}", f"{z['own_two_head']:,}", f"{z['own_large']:,}", f"{z['rank_table']:,}"] for z in Q["home_sizes"]]
    body = (table(["Kept at the node", "What it is"], hrows, [32, 68], 8.4, 1)
            + h3("How much of it each node holds (live)") + table(["Node", "Training flows", "Calibration flows", "Scaler numbers", "Own two-head model", "Own large model", "Rank table"], zrows, [10, 15, 15, 14, 16, 15, 15], 8.4, 1)
            + soft(f"Each round a member sends {Q['message_bytes']:,} + 64 bytes. Against that, it keeps over a hundred thousand flows, their labels, its scaler, its calibration flows and thresholds, two models of its own and its private key.", "In one sentence."))
    p6 = page("04 · FEDERATED LEARNING, CONTINUED", "What each node keeps to itself", body, "None of this ever leaves the organisation: not in an update, not to the coordinator, not to another member (notebook 22, part 6).")
    return p1 + p2 + p3 + p4 + p5 + p6


def p_models(F):
    from src.models import Detector
    import torch.nn as nn
    det = Detector(F["n_in"]); rows = []
    for part, mod in (("Layer 1", det.clf), ("Layer 2", det.ae)):
        for l in mod:
            if isinstance(l, nn.Linear):
                rows.append([part, f"Linear {l.in_features} → {l.out_features}", f"{l.weight.numel():,}", f"{l.bias.numel()}", f"{l.weight.numel() + l.bias.numel():,}"])
    big = [[f"Linear {a} → {b}", f"{a * b + b:,}"] for a, b in ((2 * F["n_in"], 256), (256, 128), (128, 10))]
    body = (img("arch_detector") + table(["Part", "Layer", "Weights", "Biases", "Parameters"], rows, [16, 34, 18, 14, 18], 8.4)
            + soft("Layer 1 is supervised: it learns family names from labels. Layer 2 is an autoencoder whose loss contains no attack label; it learns to rebuild benign flows only, so it is unsupervised one-class "
                   "anomaly detection that needs only to know which rows are benign. A flow it cannot rebuild well is unusual, which is how it catches families nobody has labelled.", "Supervised or not.")
            + table(["Item", "Value"], [["Input", f"{F['n_in']} numbers: {F['n_flow']} flow and {F['n_host']} host-behaviour measurements, scaled by the member"],
                                        ["Layer 1 output", "10 logits: benign, dos, scan, password, web, botnet, exploits, fuzzers, generic, other; score s1 = 1 − P(benign)"],
                                        ["Layer 2 output", f"a rebuilt flow x̂ of {F['n_in']} numbers; score s2 = mean (x̂ − x)²"],
                                        ["Loss of one flow", "w<sub>y</sub> · CE(logits, y) + [y = benign] · mean (x̂ − x)²"],
                                        ["Class weight", "w<sub>c</sub> = √(N / (n<sub>c</sub> · number of classes present)), from the member's own counts"],
                                        ["Optimiser", f"Adam, learning rate {C.LR}, batch {C.BS}, one pass per federated round"],
                                        ["Thresholds (design 1)", "τ = k-th smallest of n = 30,000 benign calibration scores, k = ⌈(n + 1)(1 − α/2)⌉, α = 1%"]], [24, 76], 8.4))
    body2 = (img("arch_own_model", top=1) + table(["Layer", "Parameters"], big, [60, 40], 8.4, 2)
             + soft("Before training, each member fits a quantile transform (1,000 quantiles, normal output) on its own training rows. Every scaled measurement is given twice: as it is, and as its rank within the member's own data, "
                    "clipped to ±4. Training uses AdamW (learning rate 2·10⁻³, weight decay 10⁻²), cosine decay over 30 passes, batch 512, input dropout 0.1 and the same class weights as the shared model. "
                    "Because the rank table describes the member's own traffic, the model is never shared; it only names the family of an alarm (designs 3 and 4) and is compared with XGBoost in experiment 1.", "Training and why it stays home."))
    return (page("04 · MODELS", "The shared model: one network with two heads", body, f"Only the shared two-head model is federated. Its {F['n_params']:,} numbers are all that members exchange.")
            + page("04 · MODELS, CONTINUED", "The member's own large model", body2, "Each organisation also keeps a larger model that never leaves it."))


def p_designs():
    rows = [["<b>1</b>", "models.OrgDetector", "1 to 7", "Layer 1 score s1 and Layer 2 score s2, one conformal threshold each at α/2", "0.5% + 0.5%", "a report helped one attack only; naming got worse after sharing"],
            ["<b>2</b>", "improve.Detector2", "8, first fixes", "design 1 plus a threshold on logit(reported) − logit(benign)", "0.4% + 0.1% + 0.5%", "naming still behind training alone"],
            ["<b>3</b>", "improve.Detector3 + OwnModel", "8, runs 11-13", "design 2 plus the member's large own model, which also names the attack", "0.35% + 0.1% + 0.05% + 0.5%", "each part had its own slice, so attacks near a threshold (fuzzers) paid"],
            ["<b>4</b>", "evidence.EvidenceDetector", "9, final", "five scores → p-values on calibration half A → Σ w (−log p) → one threshold on half B", "1% once", "final: every family gains 21 to 79 points over training alone on average"]]
    body = img("arch_designs") + table(["Design", "Class", "Experiments", "How it raises an alarm", "Budget split", "Why it changed / result"], rows, [7, 19, 11, 31, 14, 18], 8.0)
    p1 = page("04 · DETECTOR DESIGNS", "Four designs of the member's detector", body, "A design is what a member does with the shared model to raise an alarm. All four keep the same budget: at most 1% of normal flows may raise one.")
    body = img("arch_evidence", top=1)
    body += soft("p<sub>k</sub> = (1 + #{calibration flows of half A with score ≥ s<sub>k</sub>}) / (n<sub>A</sub> + 1). E = Σ w<sub>k</sub> (−log p<sub>k</sub>) with w = 1 for shared 1, shared 2, own 1 and own 2, and w = 2 for the reported attack. "
                 "τ is the conformal threshold of E on half B at α = 1%. The shared scores average the last three released models, which were sent anyway, so they cost no extra privacy.", "Formulas.")
    body += soft("New calibration flows are compared with older benign flows that no model was trained on. If more than 1.5 times the expected 1% of the new flows lie above the old detector's threshold, the new flows are refused and the "
                 "older detector is kept (experiment 9). This protects the threshold against a poisoner who slips attack flows into the data that sets it.", "Calibration check.")
    return p1 + page("04 · DETECTOR DESIGNS, CONTINUED", "Design 4, the final detector", body, "The final system adds up the evidence of five scores and spends the 1% budget once.")


def p_security(J):
    sig = [[o, f"{J[o]['rows']['train']:,}", f"{J[o]['sigma_first']:.3f}", f"{J[o]['sigma_final']:.3f}", f"{J[o]['update_norm']:.2f}", f"{J[o]['dp_update_norm']:.2f}"] for o in C.ORGS]
    body = (img("arch_threats") + img("arch_dp", top=2)
            + h3("Noise of every node (live, notebooks 09-14)") + table(["Node", "Training rows", "σ, first setting", "σ, final setting", "Update norm, no noise", "Update norm, final noise"], sig, [10, 18, 18, 18, 18, 18], 8.2, 1)
            + soft("σ comes from the RDP accountant of Opacus for ε = 3 and δ = 10⁻⁵ over all ten rounds, given each node's number of rows and its batch. A node with more rows samples a smaller share of its data per step and needs less noise for the same ε. "
                   "Secure aggregation is not used: it would hide each update from the coordinator, and then nobody could test an update for tampering.", "How to read it."))
    return page("04 · SECURITY ARCHITECTURE", "Five attackers, and the defences built into the architecture", body, "Every defence sits at a specific place in the architecture: the member's detector, its trainer, the message, the coordinator's tests, or the member's calibration data.")


def pages():
    from src.diagrams import facts
    F = facts(); J, K = nodes()
    html = p_overview(J, K, F) + p_pipeline(F) + p_nodes(J, F) + p_inside(F)
    html += "".join(p_node(o, J[o], F, K) for o in C.ORGS)
    html += p_coord(K, F) + p_fl(F, J) + p_fl_models() + p_models(F) + p_designs() + p_security(J)
    return html


# ------------------------------------------------------------------ notebook guide and appendix A (hands-on labs, notebooks 15-19)
NOTEBOOKS = [
    ("01", "Data and organisations", "audit, common features, host behaviour, the six organisations, time split, scaled arrays"),
    ("02", "Detector and federation", "experiments 1 and 2, the federation check, signature tests"),
    ("03", "Immunity", "experiments 3 and 4: immunity inside a network, rounds needed, who should share with whom"),
    ("04", "Privacy and poisoning", "experiments 5 and 6: the spy, privacy noise and its cost, tampering, poisoned calibration"),
    ("05", "Everything together and demo", "experiments 7, 8 and 9, the risk score, the scorecard, the demo data"),
    ("06", "Results and plots", "every table and figure of the report, from the saved results only"),
    ("07", "Architecture overview", "every part of the architecture with a drawing, every setting, where each part lives in the code"),
    ("08", "Node: coordinator", "keys, signed messages, a full ten-round training through it, the Guard, aggregation rules, the spy"),
    ("09-14", "Nodes A to F", "one organisation each: role, data, hosts, scaling, every model with its size, live training, thresholds, detection by model, one signed round, noise, its saved results"),
    ("15", "Data exploration", "families, sub-types, time, feature distributions, redundancy, mutual information, network shift, host behaviour"),
    ("16", "Thresholds and conformal calibration", "the rule, measured against target at every node, drift, calibration size, design 1 against design 4, poisoning and both checks"),
    ("17", "Federated learning mechanics", "non-IID nodes, six ways to train measured after every round, update geometry, communication cost"),
    ("18", "Security lab", "signature cost and bit flips, a malicious member against every rule and the Guard, the spy at every ε"),
    ("19", "Risk score and explanations", "choosing w, scores and verdicts, per-feature reconstruction error, SHAP"),
    ("20", "Concepts and glossary", "every concept with its formula, its place in the code and a small runnable example"),
    ("21", "Every result file", "the register: every file and figure in results/ with the notebook cell that computes it, its numbers, and a check that no figure is missing or empty"),
    ("22", "Federated learning, every model", "every model by name and whether it is federated, the update tensor by tensor, one live round member by member, every federated setting, what stays home"),
]


def p_guide():
    rows = [[f"<b>{n}</b>", f"<b>{t}</b>", w] for n, t, w in NOTEBOOKS]
    body = table(["Notebook", "Title", "What it shows"], rows, [10, 26, 64], 8.6)
    body += soft("Every number in results/ is computed by a code cell in a notebook: notebooks 02 to 05 start with the exact code of every result shard, and notebook 21 maps every file and figure to the cell that writes it. "
                 "Notebooks 01 to 05 run the experiments and collect their saved results; 06 draws every result. Notebooks 07 to 20 and 22 describe and demonstrate: they train models live on the nodes' own data, but no target is "
                 "judged on them and no saved result changes. Their outputs are saved inside each notebook, and their summaries in <code style='display:inline;font-size:8.4pt'>results/nodes/</code> and "
                 "<code style='display:inline;font-size:8.4pt'>results/labs/</code>. Rebuild them with <code style='display:inline;font-size:8.4pt'>python scripts/build_node_notebooks.py --run</code>, "
                 "<code style='display:inline;font-size:8.4pt'>python scripts/build_extra_notebooks.py --run</code> and <code style='display:inline;font-size:8.4pt'>python scripts/build_fl_notebook.py --run</code>.", "How they fit together.")
    return page("12 · CONTINUED", "Guide to the twenty-two notebooks", body, "Each notebook covers one part of the project in full. All of them are in the notebooks folder, already run, with their outputs.")


LABS = C.RES / "labs"


def lab(name):
    p = LABS / name
    return (pd.read_csv(p) if p.suffix == ".csv" else json.load(open(p))) if p.exists() else None


def p_labs():
    out = []
    d = lab("data_exploration.json")
    if d is not None:
        body = (img("eda_mutual_information", "Mutual information of each input with the family label, 40,000 training flows per network. Red bars are host-behaviour inputs.", 78)
                + img("eda_time", "Attack flows over time in each network, as held by the six organisations (log scale).", 78, 3)
                + soft(f"Taken one input at a time over all families, host-behaviour inputs are {d['host_in_top20']['cic']} of the 20 most informative in CIC-IDS2017 and {d['host_in_top20']['unsw']} of 20 in UNSW-NB15: the large families "
                       "(denial of service, exploits) are told apart by single flows. Host behaviour matters for the families that look ordinary flow by flow: in CIC-IDS2017 a scanning host had touched about 1,000 ports in the minute before, "
                       "and a password-guessing host about 60 failed flows to one destination (notebook 15, section 8; experiment 2). "
                       f"{d['redundant_pairs']} pairs of inputs are near copies (|r| above 0.95) on benign flows. Between the two networks, the median Kolmogorov-Smirnov distance of the benign inputs is {d['ks_median']:.2f}, "
                       f"and {d['ks_above_half']} inputs differ by more than 0.5: the same measurement means different things in the two networks, which is why sharing across them did not help (experiment 4).", "What the data show."))
        out.append(page("APPENDIX A · DATA", "Data exploration (notebook 15)", body, "Before any model: what separates the families, and how different the two networks are."))
    t = lab("conformal_false_alarms.csv"); tt = lab("thresholds_design1_vs_4.csv")
    if t is not None and tt is not None:
        a1 = t[t.alpha == 0.01].set_index("node")
        rows = [[o, pct(a1.loc[o, "layer2_alone"], 2), pct(a1.loc[o, "union_design1"], 2), pct(tt.set_index("node").loc[o, "fa_design4"], 2), pct(tt.set_index("node").loc[o, "fa_both"], 3)] for o in C.ORGS]
        body = (img("lab_conformal_calibration", "Measured false alarms against the target α at every node, one layer alone (left) and design 1, two layers at α/2 each (right). The dashed line is the target.", 70)
                + table(["Node", "Layer 2 alone, α = 1%", "Design 1, α = 1%", "Design 4 alone, α = 1%", "Both layers alarm"], rows, [12, 22, 22, 22, 22], 8.4)
                + img("lab_calibration_size", "False alarms when the threshold is set on n calibration flows (100 random subsets each): the band narrows as n grows.", 62, 3))
        out.append(page("APPENDIX A · THRESHOLDS", "Does the 1% target hold? (notebook 16)", body, "Thresholds set on each node's 30,000 calibration flows, measured on its later test flows."))
    pz = lab("threshold_poisoning.csv")
    if pz is not None:
        rows = [[r.node, NAME[r.family], f"{100 * r.poison:g}%", f"{r.tau2:.3f}", f"{pct(r.detection_no_check, 1)} / {pct(r.false_alarm_no_check, 2)}", "refused" if r.old_check_rejects else "kept",
                 f"{pct(r.detection_old_check, 1)} / {pct(r.false_alarm_old_check, 2)}", "refused" if r.final_check_refuses else "kept", f"{pct(r.detection_final_check, 1)} / {pct(r.false_alarm_final_check, 2)}"] for r in pz.itertuples()]
        body = (table(["Node", "Poison family", "Poison share", "τ2", "No check: detected / false alarms", "Old check", "Detected / false alarms", "Final check", "Design 4: detected / false alarms"], rows, [6, 12, 8, 7, 16, 9, 15, 9, 18], 8.0)
                + '<p class="cap">Columns 5 to 7 use design 1 (two thresholds); the final check is shown with design 4 on the node’s own scores, so compare each defence with its own false alarms, not across columns.</p>'
                + soft("The attacker replaces a share of a node's calibration flows by flows of an attack the node never trained on, so that its threshold rises above them. The old check (experiment 6) compares the new thresholds with those of trusted "
                       "training flows; the final check (experiment 9) counts how many new calibration flows lie above the threshold of older, trusted calibration flows, and refuses the new data when there are more than 1.5 times the expected 1%.", "Setting."))
        out.append(page("APPENDIX A · THRESHOLD POISONING", "Poisoned calibration data, live (notebook 16)", body))
    fl = lab("fl_rounds.csv"); geo = lab("fl_geometry.json")
    if fl is not None:
        R = int(fl["round"].max()); f = fl[fl["round"] == R].groupby("arm")[["macro_f1", "unseen_detection", "false_alarm"]].mean()
        rows = [[a, num(r.macro_f1, 3), pct(r.unseen_detection, 1), pct(r.false_alarm, 2)] for a, r in f.iterrows()]
        body = (img("lab_non_iid", "Left: how different the nodes' label mixes are. Right: how different their benign traffic is (before scaling).", 62)
                + img("lab_fl_rounds", "Six ways to train for ten passes, measured after every round at every node (means of the nodes in each arm).", 60, 3)
                + table(["Way of training", f"Macro-F1, known (round {R})", "Families never trained on: detected", "False alarms"], rows, [40, 20, 24, 16], 8.4)
                + soft("Training alone names a node's own known families best (highest macro-F1), as in experiment 1. Sharing pays off on families a node has never trained on, and most inside one network: mixing both networks also mixes two kinds of normal traffic. "
                       "Pooled data is only an upper limit, since it needs every member's raw traffic in one place." + (f" From the same starting model, the updates of members of the same network point in a more similar direction (mean cosine {geo['cos_same']:.2f}) than those of members of different networks ({geo['cos_cross']:.2f})." if geo else ""), "What it shows."))
        out.append(page("APPENDIX A · FEDERATED LEARNING", "Federated learning, round by round (notebook 17)", body, "Measured on the shared model after each round, with each node's own thresholds and no fine-tuning."))
    s = lab("security_rules.csv"); sp = lab("security_spy.csv"); dr = lab("security_guard_drops.json")
    if s is not None:
        rules = ["fedavg", "median", "multikrum", "clip+multikrum", "Guard + fedavg"]; at = ["none", "reverse", "scale", "flip"]
        pm = s.pivot_table(index="rule", columns="attack", values="macro_f1"); pu = s.pivot_table(index="rule", columns="attack", values="unseen")
        rows = [[r] + [num(pm.loc[r, a], 3) for a in at] + [pct(pu.loc[r, a], 0) for a in at] for r in rules]
        body = (img("lab_security_rules", "Honest members A and C after six rounds with B malicious: macro-F1 on their known families (left) and detection of families they never trained on (right).", 62)
                + table(["Rule", "F1 none", "F1 reversed", "F1 scaled", "F1 flipped", "Unseen none", "Unseen reversed", "Unseen scaled", "Unseen flipped"], rows, [20, 9, 10, 9, 9, 11, 11, 10, 11], 8.0)
                + (soft("Members dropped by the Guard: " + "; ".join(f"{k}: {', '.join(f'{m} ({w})' for m, w in v.items()) or 'nobody'}" for k, v in dr.items()) + ". Once B is dropped, the group is A and C alone, "
                        "and in this run A and C do better without B's data than with it, so the Guard's scores under attack are higher than its score with no attacker. That is not a gain caused by the attack.", "Guard.") if dr else ""))
        if sp is not None:
            g = sp.groupby(["eps", "flows"]).agg(sigma=("sigma", "first"), spy=("spy", "median"), guess=("guess", "median"), wins=("win", "sum"), n=("win", "size")).reset_index()
            out.append(page("APPENDIX A · SECURITY LAB", "Every attack on the system, live (notebook 18)", body, "Group A-B-C, member B malicious, six rounds per setting."))
            body = h3("The spy at every privacy level (member A, one training step)", 0) + table(["ε", "σ", "Flows", "Spy error (median)", "Guess error (median)", "Spy beats guess"],
                                                                                              [[r.eps, f"{r.sigma:.2f}", r.flows, f"{r.spy:.4f}", f"{r.guess:.4f}", f"{int(r.wins)} of {int(r.n)}"] for r in g.itertuples()], [12, 12, 12, 22, 22, 20], 8.0, 1)
            body += soft("Error is the mean absolute difference per input between the rebuilt flow and the nearest real flow; the guess draws as many real benign flows as the spy has candidates. Without noise the spy rebuilds a single flow "
                         "exactly (error 0) and wins for small updates; with DP-SGD at any of the three ε it never beats the guess. σ is the noise multiplier for member A's rows and the final batch of 8,192.", "How to read it.")
            out.append(page("APPENDIX A · SECURITY LAB, CONTINUED", "The privacy spy at every ε (notebook 18)", body, "Can the coordinator read member A's flows out of its update?"))
        else:
            out.append(page("APPENDIX A · SECURITY LAB", "Every attack on the system, live (notebook 18)", body, "Group A-B-C, member B malicious, six rounds per setting."))
    v = lab("risk_verdicts_A.csv")
    if v is not None:
        ct = pd.crosstab(v.truth, v.verdict); cols_ = list(ct.columns)
        rows = [[f"<b>{NAME.get(t, t)}</b>", "yes" if t in C.ORG_FAMILIES["A"] or t == "benign" else "no"] + [str(int(ct.loc[t, c])) for c in cols_] + [f"{v[v.truth == t].risk.median():.0f}"] for t in ct.index]
        body = (img("lab_risk", "Risk scores at organisation A by group, on the 70% of its test flows not used to choose w (log scale).", 60)
                + table(["Truth", "Trained at A"] + [c for c in cols_] + ["Median risk"], rows, None, 8.2)
                + img("lab_shap_A", "Layer 1 at A: which inputs push flagged flows away from benign (mean |SHAP| of P(benign)). Red bars are host-behaviour inputs.", 70, 3))
        out.append(page("APPENDIX A · RISK SCORE", "The risk score, the verdict and the explanations (notebook 19)", body, "What an analyst at organisation A sees for each flow."))
    return "".join(out)
