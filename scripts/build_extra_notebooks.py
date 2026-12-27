"""Writes notebooks 15 to 20: live, hands-on notebooks that go deeper into one topic each.

    15_data_exploration              the two datasets, families, time, features, what separates attacks, network shift
    16_thresholds_and_conformal      how the 1% alarm threshold is set, checked and attacked, at every node
    17_federated_learning_mechanics  non-IID nodes, FedAvg / FedProx / groups / local / pooled round by round, update geometry, cost
    18_security_lab                  signatures, malicious members against every aggregation rule, threshold poisoning, the spy at every epsilon
    19_risk_score_and_explanations   the 0-100 risk score, the verdict, per-feature reconstruction error and SHAP
    20_concepts_and_glossary         every concept of the project, with a formula and a small runnable example

    python scripts/build_extra_notebooks.py [15_ 16_ ...] [--run]

They describe and demonstrate; no target is judged on them and no saved experiment result changes. Summaries go to results/labs/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_node_notebooks import SETUP, nb, run, NBDIR

SETUP_LAB = SETUP.replace('OUT = C.RES / "nodes"', 'OUT = C.RES / "labs"')

# ======================================================================================================== 15
DATA = [
("md", """# 15 · Data exploration: the two networks, their attacks and their features
A look at the data itself, before any model. It reads the six organisations' flows (`data/partitions/`) and the audit (`results/audit.csv`).

1. What the datasets contain after cleaning
2. Attack families and sub-types in each network
3. When the attacks happen
4. How single flow measurements differ between families
5. Redundant measurements (correlation)
6. Which single measurements carry the most information about the family (mutual information)
7. Why the two networks are hard to share between (distribution shift)
8. Host behaviour, family by family"""),
("code", SETUP_LAB + '''
from src.experiments import feature_sets
fs = feature_sets(); cols = fs["all"]
parts = {o: pd.read_parquet(C.PARTS / f"org_{o}.parquet") for o in C.ORGS}
for o, p in parts.items():
    p["org"] = o; p["network"] = C.ORG_NETWORK[o]
D = pd.concat(parts.values(), ignore_index=True)
print(f"{len(D):,} flows held by the six organisations, {len(cols)} model inputs ({len(fs['flow'])} flow, {len(fs['host'])} host)")
lab = {}'''),
("md", "## 1 · What the datasets contain after cleaning"),
("code", '''a = pd.read_csv(C.RES / "audit.csv").set_index("network")
display(a.T)
fam = a.filter(like="n_").fillna(0).astype(int).T; fam.index = [i[2:] for i in fam.index]
display(Markdown("**Flows per family after cleaning (whole datasets, before the caps of each organisation):**")); display(fam.assign(share_cic=lambda t: (100 * t.cic / t.cic.sum()).round(3), share_unsw=lambda t: (100 * t.unsw / t.unsw.sum()).round(3)))
print("attack share: cic", round(100 * (1 - fam.loc["benign", "cic"] / fam.cic.sum()), 2), "% | unsw", round(100 * (1 - fam.loc["benign", "unsw"] / fam.unsw.sum()), 2), "%")'''),
("md", "## 2 · Families and sub-types held by the organisations"),
("code", '''st = D[D.family != "benign"].groupby(["network", "family", "subtype"]).size().rename("flows").reset_index()
display(st.pivot_table(index=["network", "family", "subtype"], values="flows").astype(int))
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for a_, (net, g) in zip(ax, D.groupby("network")):
    v = g.family.value_counts(); v.plot.barh(ax=a_, logx=True); a_.set_title(f"{net}: flows per family held by its three organisations (log scale)")
plt.tight_layout(); plt.savefig(FIGS / "eda_families.png", dpi=150); plt.show()'''),
("md", "## 3 · When the attacks happen\nCIC-IDS2017 covers five working days, one family per day; UNSW-NB15 covers two capture periods. This is why attacks are split at the median time of each sub-type and not by day (decision 5)."),
("code", '''fig, ax = plt.subplots(2, 1, figsize=(13, 5.6))
for a_, (net, g) in zip(ax, D[D.family != "benign"].groupby("network")):
    t = pd.to_datetime(g.ts, unit="s")
    for f, h in g.assign(t=t).groupby("family"):
        a_.hist(h.t, bins=200, histtype="step", label=f, lw=1.2)
    a_.set_yscale("log"); a_.set_title(f"{net}: attack flows over time (as held by the organisations)"); a_.legend(fontsize=7, ncol=5)
plt.tight_layout(); plt.savefig(FIGS / "eda_time.png", dpi=150); plt.show()
display(D.groupby(["network", "family"]).ts.agg(["min", "max"]).apply(lambda c: pd.to_datetime(c, unit="s")))'''),
("md", "## 4 · Single flow measurements, family by family\nMedians (table) and inter-quartile ranges (box plots, no outliers) of a few measurements. Where a family's box overlaps the benign box, single flows cannot tell the two apart; section 8 shows what the host view adds."),
("code", '''key = ["Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet", "Flow Bytes/s", "Packet Length Mean", "SYN Flag Count", "FWD Init Win Bytes"]
q = D.groupby(["network", "family"])[key].quantile([.25, .5, .75]).unstack()
display(q.xs(0.5, axis=1, level=1).round(1))
smp = D.groupby(["network", "family"], group_keys=False).apply(lambda g: g.sample(min(len(g), 3000), random_state=0))
fig, ax = plt.subplots(2, 4, figsize=(15, 6.4))
for a_, c in zip(ax.ravel(), key):
    data = [np.log10(1 + np.abs(g[c].to_numpy())) for _, g in smp.groupby("family")]
    a_.boxplot(data, labels=sorted(smp.family.unique()), showfliers=False); a_.set_title(f"log10(1 + {c})", fontsize=9); a_.tick_params(axis="x", rotation=70, labelsize=7)
plt.tight_layout(); plt.savefig(FIGS / "eda_features.png", dpi=150); plt.show()'''),
("md", "## 5 · Redundant measurements\nCorrelation of the 98 inputs on benign training flows (after the signed log). Many CICFlowMeter measurements are near copies of each other; the list below names every pair with |r| above 0.95."),
("code", '''B = D[(D.family == "benign") & (D.split == "train")].sample(60_000, random_state=0)[cols].astype(np.float64)
L = np.sign(B) * np.log1p(np.abs(B)); L = L.loc[:, L.std() > 0]
R = L.corr()
fig, ax = plt.subplots(figsize=(10, 8.5)); im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(im, fraction=.04)
ax.set_title("correlation of the inputs on benign training flows (98 inputs; constant ones left out)"); ax.set_xticks([]); ax.set_yticks([]); plt.tight_layout(); plt.savefig(FIGS / "eda_correlation.png", dpi=150); plt.show()
pairs = R.where(np.triu(np.ones(R.shape, bool), 1)).stack().rename("r").reset_index(); hi = pairs[pairs.r.abs() > .95].sort_values("r", ascending=False)
print(len(hi), "pairs of inputs with |r| > 0.95 (the models get all of them; a neural network copes with this, and dropping columns would differ by network)"); display(hi.head(25))
lab["redundant_pairs"] = int(len(hi)); lab["constant_inputs_benign"] = int(len(cols) - L.shape[1])'''),
("md", "## 6 · Which single measurements carry the most information about the family\nMutual information between each input and the family label, on up to 8,000 training flows per family and network. It looks at one input at a time and at all families together, so the large, easy families weigh most. Red bars are host-behaviour inputs (names starting with hs_ or hp_). Experiment 2 measures what host behaviour adds to a model for the families that look ordinary flow by flow."),
("code", '''from sklearn.feature_selection import mutual_info_classif
mi = {}
for net, g in D[D.split == "train"].groupby("network"):
    s = g.groupby("family", group_keys=False).apply(lambda h: h.sample(min(len(h), 8000), random_state=0))
    X = s[cols].to_numpy(np.float64); X = np.sign(X) * np.log1p(np.abs(X))
    mi[net] = pd.Series(mutual_info_classif(X, s.family, random_state=0), index=cols)
M = pd.DataFrame(mi); top = {n: M[n].sort_values(ascending=False).head(20) for n in M}
for n, t in top.items():
    print(n, "- host features among the top 20:", sum(c.startswith(("hs_", "hp_")) for c in t.index))
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
for a_, (n, t) in zip(ax, top.items()):
    t[::-1].plot.barh(ax=a_, color=["#d0202e" if c.startswith(("hs_", "hp_")) else "#2f6db5" for c in t.index[::-1]]); a_.set_title(f"{n}: mutual information with the family (red = host behaviour)")
plt.tight_layout(); plt.savefig(FIGS / "eda_mutual_information.png", dpi=150); plt.show()
M.to_csv(OUT / "mutual_information.csv"); lab["host_in_top20"] = {n: int(sum(c.startswith(("hs_", "hp_")) for c in t.index)) for n, t in top.items()}'''),
("md", "## 7 · Why the two networks are hard to share between\nThe same measurement has a different distribution in each network, even for benign traffic. The Kolmogorov-Smirnov statistic is 0 for identical distributions and 1 for distributions that do not overlap at all."),
("code", '''from scipy.stats import ks_2samp
bc = D[(D.family == "benign") & (D.network == "cic")].sample(20_000, random_state=0); bu = D[(D.family == "benign") & (D.network == "unsw")].sample(20_000, random_state=0)
ks = pd.Series({c: ks_2samp(bc[c], bu[c]).statistic for c in cols}).sort_values(ascending=False)
display(ks.head(15).rename("KS statistic, benign cic vs unsw").to_frame())
print(f"median KS over {len(cols)} inputs: {ks.median():.2f}; inputs with KS > 0.5: {(ks > .5).sum()}")
rr = pd.read_csv(C.RES / "feature_range_report.csv"); display(Markdown("**The range check that chose the 78 common flow features (medians of both networks lie inside the other's 1-99% range):**")); display(rr.head(12))
lab["ks_median"] = float(ks.median()); lab["ks_above_half"] = int((ks > .5).sum())'''),
("md", """## 8 · Host behaviour, family by family
Median of each statistic over the past 60 seconds, per source host (hs_) and per source-destination pair (hp_).

* **CIC-IDS2017:** the host view separates the families clearly. A scanning host touched about 1,000 distinct ports in the minute before the flow; a password-guessing host opened about 60 flows to a single destination and every one of them failed; a denial-of-service host sent thousands of flows, all failing. A benign host talked to about 20 destinations with few failures.
* **CIC-UNSW-NB15:** the attack families come from the same few attacking hosts, so their host statistics are almost the same for every family (about 24 flows to 8 destinations). There, host behaviour separates attacks from benign traffic (benign hosts are busier: about 210 flows and 58 ports) rather than one family from another."""),
("code", '''hc = [c for c in fs["host"] if c.startswith("hs_60s")] + [c for c in fs["host"] if c.startswith("hp_60s")]
display(D.groupby(["network", "family"])[hc].median().round(2))
nz = D.assign(active=D.hs_60s_nflows > 0).groupby(["network", "family"]).active.mean()
display(Markdown("**Share of flows whose source host had at least one earlier flow in the past 60 s:**")); display(nz.unstack(0).round(3))
json.dump(lab, open(OUT / "data_exploration.json", "w"), indent=1); print(lab)'''),
]

# ======================================================================================================== 16
THRESH = [
("md", """# 16 · Thresholds: how the 1% alarm budget is set, checked and attacked
Every alarm in this project comes from a threshold set by **conformal calibration** on benign flows the model never trained on. This notebook trains each node's own
two-head model (10 passes, as in notebooks 09-14) and then studies the thresholds live:

1. The rule, with numbers
2. Does the measured false-alarm rate follow the target? (every node, α from 0.1% to 10%)
3. Calibration flows against test flows, and against training flows (drift)
4. How many calibration flows are needed
5. Two thresholds (design 1) against one threshold on summed evidence (design 4)
6. Poisoned calibration data, and the two checks"""),
("code", SETUP_LAB + '''
from src.models import Detector, OrgDetector, get_orgs, local_train, scores, conformal_tau
from src.evidence import parts, EvidenceDetector, check_calibration
from src.attacks import poison_calibration, thresholds, checked_thresholds
orgs = get_orgs(); d = orgs["A"].Xtr.shape[1]; SEED = 0
M = {}; t0 = time.time()
for o, x in orgs.items():
    torch.manual_seed(SEED); M[o] = local_train(Detector(d), x.Xtr, x.ytr, epochs=C.ROUNDS_PRE + C.ROUNDS_POST, seed=SEED)   # seed before the initial weights too
print(f"six own two-head models trained in {time.time() - t0:.0f} s")
SC = {o: {k: scores(M[o], np.asarray(a)) for k, a in (("cal", x.Xcal), ("ben", x.Xte_ben), ("tr", x.Xtr[x.ytr == 0][:30000]))} for o, x in orgs.items()}'''),
("md", """## 1 · The rule
Given n benign calibration scores and a target α, the threshold is the k-th smallest score with `k = ⌈(n + 1)(1 − α)⌉`. If new benign flows are *exchangeable* with the
calibration flows (drawn the same way), the chance that a new benign flow scores above τ is at most α. If k > n, no finite threshold exists (τ = ∞)."""),
("code", '''rows = [dict(n=n, alpha=a, k=math.ceil((n + 1) * (1 - a)), flows_above_tau=n - math.ceil((n + 1) * (1 - a)) if math.ceil((n + 1) * (1 - a)) <= n else None) for n in (50, 99, 100, 199, 1000, 30000) for a in (0.01, 0.005)]
display(pd.DataFrame(rows))'''),
("md", "## 2 · Measured false alarms against the target, every node\nFor each α, thresholds are set on the calibration flows and the false-alarm rate is measured on the later test benign flows of the same node."),
("code", '''alphas = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]; rows = []
for o in C.ORGS:
    c, b = SC[o]["cal"], SC[o]["ben"]
    for a in alphas:
        t1, t2 = conformal_tau(c["s1"], a / 2), conformal_tau(c["s2"], a / 2); t = conformal_tau(c["s2"], a)
        rows.append(dict(node=o, alpha=a, layer2_alone=float((b["s2"] > t).mean()), union_design1=float(((b["s1"] > t1) | (b["s2"] > t2)).mean())))
T = pd.DataFrame(rows); display(T.pivot(index="alpha", columns="node", values="union_design1").round(4))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a_, col in zip(ax, ("layer2_alone", "union_design1")):
    for o, g in T.groupby("node"):
        a_.plot(100 * g.alpha, 100 * g[col], "o-", label=o)
    a_.plot([0.1, 10], [0.1, 10], "k--", lw=1, label="target"); a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("target α, %"); a_.set_ylabel("measured false alarms, %"); a_.set_title(col.replace("_", " ")); a_.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIGS / "lab_conformal_calibration.png", dpi=150); plt.show()
T.to_csv(OUT / "conformal_false_alarms.csv", index=False)'''),
("md", "## 3 · Drift: calibration against test, and against training\nThe KS statistic compares two score distributions. Calibration and test flows are interleaved in time (decision 23), so they should match. Training flows were *learned*, so their scores are lower: this is why a check that trusts training flows refused clean data (decision 37) and why the final check trusts older calibration flows instead."),
("code", '''from scipy.stats import ks_2samp
rows = []
for o in C.ORGS:
    s = SC[o]
    rows.append(dict(node=o, ks_cal_vs_test=ks_2samp(s["cal"]["s2"], s["ben"]["s2"]).statistic, ks_train_vs_cal=ks_2samp(s["tr"]["s2"], s["cal"]["s2"]).statistic,
                     median_s2_train=float(np.median(s["tr"]["s2"])), median_s2_cal=float(np.median(s["cal"]["s2"])), median_s2_test=float(np.median(s["ben"]["s2"]))))
display(pd.DataFrame(rows).set_index("node").round(4))'''),
("md", "## 4 · How many calibration flows are needed\nThe threshold is re-set 100 times on random subsets of n calibration flows; the spread of the measured false-alarm rate shrinks as n grows."),
("code", '''rng = np.random.default_rng(SEED); rows = []
for o in C.ORGS:
    c, b = SC[o]["cal"]["s2"], SC[o]["ben"]["s2"]
    for n in (100, 300, 1000, 3000, 10000, 30000):
        fa = [float((b > conformal_tau(c[rng.choice(len(c), n, replace=False)], 0.01)).mean()) for _ in range(100 if n < 30000 else 1)]
        rows.append(dict(node=o, n=n, mean_false_alarm=np.mean(fa), p5=np.percentile(fa, 5), p95=np.percentile(fa, 95)))
N_ = pd.DataFrame(rows); display(N_.pivot(index="n", columns="node", values="p95").round(4).rename_axis("95th percentile of false alarms at α = 1%"))
fig, ax = plt.subplots(figsize=(8, 3.6))
for o, g in N_.groupby("node"):
    ax.fill_between(g.n, 100 * g.p5, 100 * g.p95, alpha=.15); ax.plot(g.n, 100 * g.mean_false_alarm, "o-", label=o)
ax.axhline(1, color="k", ls="--", lw=1); ax.set_xscale("log"); ax.set_xlabel("calibration flows n"); ax.set_ylabel("false alarms, % (5-95% band)"); ax.legend(); plt.tight_layout(); plt.savefig(FIGS / "lab_calibration_size.png", dpi=150); plt.show()'''),
("md", "## 5 · Two thresholds or one\nDesign 1 gives each layer α/2. Design 4 turns each score into a p-value and sets one threshold on the summed evidence. Below: the share of benign test flows each layer flags, how much the two overlap, and the detection of every test family by both designs."),
("code", '''rows = []
for o, x in orgs.items():
    det = OrgDetector(M[o], x.Xcal); a1 = SC[o]["ben"]["s1"] > det.t1; a2 = SC[o]["ben"]["s2"] > det.t2
    S = {k: parts(None, M[o], np.asarray(a)) for k, a in [("cal", x.Xcal), ("ben", x.Xte_ben)] + list(x.test_att.items())}; ed = EvidenceDetector(S["cal"], seed=SEED)
    r = dict(node=o, fa_layer1=float(a1.mean()), fa_layer2=float(a2.mean()), fa_both=float((a1 & a2).mean()), fa_design1=float((a1 | a2).mean()), fa_design4=float(ed.alert(S["ben"]).mean()))
    for f, a in x.test_att.items():
        if len(a) >= 50:
            r[f"d1_{f}"] = det.rate(np.asarray(a)); r[f"d4_{f}"] = float(ed.alert(S[f]).mean())
    rows.append(r)
TT = pd.DataFrame(rows).set_index("node"); display(TT[["fa_layer1", "fa_layer2", "fa_both", "fa_design1", "fa_design4"]].round(4))
display(Markdown("**Detection by design 1 (d1_) and design 4 alone (d4_), own model only:**")); display(TT.filter(regex="^d[14]_").T.round(3))
TT.to_csv(OUT / "thresholds_design1_vs_4.csv")
ben_p = S["ben"]; pv = {k: (1 + len(ed.ref[k]) - np.searchsorted(ed.ref[k], ben_p[k], "left")) / (len(ed.ref[k]) + 1) for k in ed.ref}
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
for a_, (k, v) in zip(ax, pv.items()):
    a_.hist(v, 50); a_.set_title(f"node F: p-values of '{k}' on benign test flows (about flat if well calibrated)", fontsize=8)
plt.tight_layout(); plt.show()'''),
("md", "## 6 · Poisoned calibration data\nAn attacker slips attack flows of a family the node never trained on into its calibration data, so that the threshold rises above them. Old check (experiment 6): compare thresholds with those of trusted *training* flows. Final check (experiment 9): count how many new flows lie above the threshold of older, trusted *calibration* flows. The final check is shown with design 4 (own scores only), so its detection is not comparable with the design-1 columns; compare each defence with its own false alarms."),
("code", '''hit = pd.read_parquet(C.PARTS / "hitpool.parquet"); cols = json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"]; rows = []
for o, fam_ in (("A", "scan"), ("D", "fuzzers")):
    x = orgs[o]; atk = x.scaler.transform(hit[(hit.network == x.network) & (hit.family == fam_)][cols].to_numpy(np.float32)); test = np.asarray(x.test_att[fam_])
    trusted_train = np.asarray(x.Xtr[x.ytr == 0][-30000:]); cal = np.asarray(x.Xcal); h = len(cal) // 2
    old = {k: v[:h] for k, v in parts(None, M[o], cal).items()}
    for frac in (0, .005, .01, .02, .05):
        Xc = poison_calibration(cal, atk, frac, SEED)
        t1, t2 = thresholds(M[o], Xc); s = scores(M[o], test); b = scores(M[o], np.asarray(x.Xte_ben))
        c1, c2, ratio, rej = checked_thresholds(M[o], Xc, trusted_train)
        new = {k: v[h:] for k, v in parts(None, M[o], Xc).items()}; det4, refused = check_calibration(old, new)
        T4, B4 = parts(None, M[o], test), parts(None, M[o], np.asarray(x.Xte_ben))
        al = lambda sc_, a, b_: float(((sc_["s1"] > a) | (sc_["s2"] > b_)).mean())
        rows.append(dict(node=o, family=fam_, poison=frac, tau2=t2, detection_no_check=al(s, t1, t2), false_alarm_no_check=al(b, t1, t2),
                         old_check_rejects=rej, detection_old_check=al(s, c1, c2), false_alarm_old_check=al(b, c1, c2),
                         final_check_refuses=refused, detection_final_check=float(det4.alert(T4).mean()), false_alarm_final_check=float(det4.alert(B4).mean())))
P = pd.DataFrame(rows); display(P.round(4)); P.to_csv(OUT / "threshold_poisoning.csv", index=False)'''),
]

# ======================================================================================================== 17
FL = [
("md", """# 17 · Federated learning mechanics, round by round
How federated training behaves on our six nodes, measured live after **every round**:

1. How different the nodes are (non-IID data)
2. Six ways to train for ten passes: FedAvg with all six, FedAvg in each network, FedProx with all six, each node alone, and all data pooled (not allowed in practice; an upper limit)
3. Macro-F1 on known families and detection of families a node never trained on, after every round, at every node
4. The geometry of the updates: are members of the same network pulling the same way?
5. What federated learning costs in communication

The models are measured as they are after each round (no local fine-tuning), with each node's own conformal thresholds. This differs from the federation check of experiment 1,
which fine-tunes once at the end."""),
("code", SETUP_LAB + '''
from src.models import Detector, OrgDetector, get_orgs, local_train, scores, macro_f1
from src.federated import federated_rounds
from src.experiments import _known_test
orgs = get_orgs(); d = orgs["A"].Xtr.shape[1]; SEED = 0; R = C.ROUNDS_PRE + C.ROUNDS_POST
KT = {o: _known_test(x, o) for o, x in orgs.items()}
UNSEEN = {o: [f for f in x.test_att if f not in C.ORG_FAMILIES[o] and f != "other" and len(x.test_att[f]) >= 50] for o, x in orgs.items()}
print({o: u for o, u in UNSEEN.items()})'''),
("md", "## 1 · How different the nodes are\nLabel mix of each node's training rows, and how far apart their benign traffic is (mean absolute difference of the signed-log measurements, before any scaling)."),
("code", '''lm = pd.DataFrame({o: np.bincount(x.ytr, minlength=10) for o, x in orgs.items()}, index=C.CLASSES).T; display((lm.div(lm.sum(1), axis=0) * 100).round(2))
from scipy.spatial.distance import jensenshannon
P_ = lm.div(lm.sum(1), axis=0); js = pd.DataFrame([[jensenshannon(P_.loc[a], P_.loc[b]) for b in C.ORGS] for a in C.ORGS], index=C.ORGS, columns=C.ORGS)
cols = json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"]; mu = {}
for o in C.ORGS:
    p = pd.read_parquet(C.PARTS / f"org_{o}.parquet"); b = p[(p.family == "benign") & (p.split == "train")][cols].to_numpy(np.float64); mu[o] = (np.sign(b) * np.log1p(np.abs(b))).mean(0)
dist = pd.DataFrame([[float(np.abs(mu[a] - mu[b]).mean()) for b in C.ORGS] for a in C.ORGS], index=C.ORGS, columns=C.ORGS)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a_, (m_, t) in zip(ax, ((js, "Jensen-Shannon distance of the label mix"), (dist, "distance of benign traffic (signed-log means)"))):
    im = a_.imshow(m_, cmap="Blues"); a_.set_xticks(range(6)); a_.set_xticklabels(C.ORGS); a_.set_yticks(range(6)); a_.set_yticklabels(C.ORGS); a_.set_title(t, fontsize=9)
    for i in range(6):
        for j in range(6):
            a_.text(j, i, f"{m_.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIGS / "lab_non_iid.png", dpi=150); plt.show()'''),
("md", "## 2 · Six ways to train, measured after every round"),
("code", '''def measure(model, members, arm, r):
    for o in members:
        x = orgs[o]; Xt, yt = KT[o]; det = OrgDetector(model, x.Xcal)
        row = dict(arm=arm, round=r, node=o, macro_f1=macro_f1(yt, scores(model, Xt)["pred"]), false_alarm=det.rate(x.Xte_ben))
        row["unseen_detection"] = float(np.mean([det.rate(np.asarray(x.test_att[f])) for f in UNSEEN[o]])) if UNSEEN[o] else np.nan
        LOG.append(row)
LOG = []; t0 = time.time()
groups = {"FedAvg, all six": (C.ORGS, 0.0), "FedProx (mu 0.01), all six": (C.ORGS, 0.01), "FedAvg, network 1 (A-B-C)": (["A", "B", "C"], 0.0), "FedAvg, network 2 (D-E-F)": (["D", "E", "F"], 0.0)}
for arm, (mem, mu_) in groups.items():
    torch.manual_seed(SEED); sub = {o: orgs[o] for o in mem}
    federated_rounds(Detector(d), sub, R, 1, "fedavg", mu=mu_, seed=SEED, callback=lambda m, r, arm=arm, mem=mem: measure(m, mem, arm, r + 1))
    print(arm, f"{time.time() - t0:.0f} s", flush=True)
for o, x in orgs.items():
    torch.manual_seed(SEED); m = Detector(d)
    for r in range(R):
        m = local_train(m, x.Xtr, x.ytr, epochs=1, seed=SEED + 100 * r + C.ORGS.index(o)); measure(m, [o], "alone", r + 1)
print("alone", f"{time.time() - t0:.0f} s", flush=True)
Xp = np.concatenate([np.asarray(x.Xtr) for x in orgs.values()]); yp = np.concatenate([x.ytr for x in orgs.values()]); torch.manual_seed(SEED); m = Detector(d)
for r in range(R):
    m = local_train(m, Xp, yp, epochs=1, seed=SEED + 100 * r); measure(m, C.ORGS, "pooled (upper limit)", r + 1)
print("pooled", f"{time.time() - t0:.0f} s"); del Xp
Lg = pd.DataFrame(LOG); Lg.to_csv(OUT / "fl_rounds.csv", index=False)'''),
("code", '''fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for arm, g in Lg.groupby("arm", sort=False):
    m_ = g.groupby("round")[["macro_f1", "unseen_detection", "false_alarm"]].mean()
    ax[0].plot(m_.index, m_.macro_f1, "o-", label=arm); ax[1].plot(m_.index, 100 * m_.unseen_detection, "o-", label=arm); ax[2].plot(m_.index, 100 * m_.false_alarm, "o-", label=arm)
ax[0].set_title("macro-F1 on known families (mean of nodes)"); ax[1].set_title("families never trained on: detected, % (mean of nodes)"); ax[2].set_title("false alarms, %"); ax[2].axhline(1, color="k", ls="--", lw=1)
for a_ in ax:
    a_.set_xlabel("round (one pass each)")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(FIGS / "lab_fl_rounds.png", dpi=150); plt.show()
fin = Lg[Lg["round"] == R].pivot_table(index="node", columns="arm", values=["macro_f1", "unseen_detection"]).round(3); display(fin)'''),
("md", """**How to read it.** Families a node has never trained on are where sharing matters: the federated arms see attacks that other members own. Mixing the two networks (all six)
also mixes two very different kinds of normal traffic (section 1), which is why the group of one network is the final choice. Pooled data is only an upper limit: it needs every member's
raw traffic in one place, which is exactly what the project avoids. On the families a node already owns, training alone names them best (highest macro-F1), as experiment 1 found:
sharing pays off on what a node has never seen, not on what it already knows."""),
("md", "## 3 · The geometry of the updates\nFrom the same starting model, every node trains one pass. Cosine similarity of their updates: 1 = same direction, 0 = unrelated."),
("code", '''torch.manual_seed(SEED); g = Detector(d); g0 = p2v(g.parameters()).detach(); U = {}
for o, x in orgs.items():
    U[o] = p2v(local_train(g, x.Xtr, x.ytr, epochs=1, seed=SEED + C.ORGS.index(o)).parameters()).detach() - g0
cos = pd.DataFrame([[float(F.cosine_similarity(U[a], U[b], 0)) for b in C.ORGS] for a in C.ORGS], index=C.ORGS, columns=C.ORGS)
display(cos.round(3)); same = np.mean([cos.loc[a, b] for a in C.ORGS for b in C.ORGS if a < b and C.ORG_NETWORK[a] == C.ORG_NETWORK[b]]); cross = np.mean([cos.loc[a, b] for a in C.ORGS for b in C.ORGS if a < b and C.ORG_NETWORK[a] != C.ORG_NETWORK[b]])
print(f"mean cosine, same network: {same:.3f} | across networks: {cross:.3f} | update norms:", {o: round(float(u.norm()), 2) for o, u in U.items()})
json.dump(dict(cos_same=same, cos_cross=cross), open(OUT / "fl_geometry.json", "w"))'''),
("md", "## 4 · What it costs to communicate"),
("code", '''n = sum(p.numel() for p in Detector(d).parameters()); msg = n * 4 + 5 + 64
rows = []
for o in C.ORGS:
    size = (C.PARTS / f"org_{o}.parquet").stat().st_size
    rows.append(dict(node=o, bytes_per_round_up=msg, bytes_per_round_down=n * 4, rounds=R, total_kB=(msg + n * 4) * R / 1024, own_flow_file_MB=size / 2**20, flows_held=len(orgs[o].Xtr) + len(orgs[o].Xcal) + len(orgs[o].Xte_ben)))
display(pd.DataFrame(rows).set_index("node").round(1))
print(f"Each member sends {msg:,} bytes per round and receives {n * 4:,}; ten rounds cost about {(msg + n * 4) * R / 1024:.0f} kB, against tens of megabytes of flow records that never move.")'''),
]

# ======================================================================================================== 18
SEC = [
("md", """# 18 · Security lab: every attack on the system, live
1. Signatures: cost, and what a single changed bit does
2. A malicious member during a full training, against every aggregation rule and the Guard
3. Threshold poisoning (see also notebook 16)
4. The privacy spy against every privacy level

Group: network 1 (A, B, C); the malicious member is **B**; the honest members A and C are measured. Six rounds each (the pre-training of the protocol)."""),
("code", SETUP_LAB + '''
from src.models import Detector, OrgDetector, get_orgs, local_train, scores, macro_f1, dp_sigma
from src.federated import make_keys, Coordinator, update_bytes, federated_rounds
from src.improve import train_group, NOISE_NEW
from src.experiments import _known_test
from src.privacy import leak_from_gradient
orgs = get_orgs(); d = orgs["A"].Xtr.shape[1]; SEED = 0; GROUP = ["A", "B", "C"]; near = {o: orgs[o] for o in GROUP}; BAD = "B"; HON = ["A", "C"]'''),
("md", "## 1 · Signatures"),
("code", '''keys = make_keys(GROUP); vec = torch.randn(15700); msg = update_bytes(vec, "A", 3)
t0 = time.perf_counter(); sigs = [keys["A"].sign(msg) for _ in range(300)]; ts = (time.perf_counter() - t0) / 300
pub = keys["A"].public_key(); t0 = time.perf_counter(); [pub.verify(sigs[0], msg) for _ in range(300)]; tv = (time.perf_counter() - t0) / 300
print(f"sign: {1e3 * ts:.3f} ms, verify: {1e3 * tv:.3f} ms per {len(msg):,}-byte update")
from cryptography.exceptions import InvalidSignature
rng = np.random.default_rng(SEED); ok = 0
for _ in range(500):
    b = bytearray(msg); i = int(rng.integers(len(b))); b[i] ^= 1 << int(rng.integers(8))
    try:
        pub.verify(sigs[0], bytes(b)); ok += 1
    except InvalidSignature:
        pass
print(f"500 messages with one random bit flipped: {ok} accepted, {500 - ok} rejected")'''),
("md", "## 2 · A malicious member against every rule\nFor each attack and rule: six rounds of training of A-B-C, then the honest members A and C are tested with their own thresholds: macro-F1 on their known families, detection of the families they never trained on, false alarms. The Guard runs in `improve.train_group`; the other rules in `federated.federated_rounds`."),
("code", '''def judge(model, arm, attack):
    for o in HON:
        x = orgs[o]; Xt, yt = _known_test(x, o); det = OrgDetector(model, x.Xcal); un = [f for f in x.test_att if f not in C.ORG_FAMILIES[o] and f != "other" and len(x.test_att[f]) >= 50]
        ROWS.append(dict(attack=attack, rule=arm, node=o, macro_f1=macro_f1(yt, scores(model, Xt)["pred"]), unseen=float(np.mean([det.rate(np.asarray(x.test_att[f])) for f in un])), false_alarm=det.rate(x.Xte_ben)))
ROWS, DROP = [], {}; t0 = time.time()
for attack in ("none", "reverse", "scale", "flip"):
    mal = None if attack == "none" else dict(org=BAD, mode=attack)
    for rule in ("fedavg", "median", "multikrum", "clip+multikrum"):
        torch.manual_seed(SEED); m, _ = federated_rounds(Detector(d), near, C.ROUNDS_PRE, 1, rule, malicious=mal, seed=SEED); judge(m, rule, attack)
    m, out = train_group(near, d, SEED, bad=None if attack == "none" else BAD, mode=attack, guard=True, last=C.ROUNDS_PRE); judge(m, "Guard + fedavg", attack); DROP[attack] = out
    print(attack, f"{time.time() - t0:.0f} s", "Guard dropped:", out or "nobody", flush=True)
S = pd.DataFrame(ROWS); S.to_csv(OUT / "security_rules.csv", index=False)
for c in ("macro_f1", "unseen", "false_alarm"):
    display(Markdown(f"**{c}, mean of the honest members A and C:**")); display(S.pivot_table(index="rule", columns="attack", values=c).round(3))'''),
("code", '''fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for a_, c in zip(ax, ("macro_f1", "unseen")):
    S.pivot_table(index="attack", columns="rule", values=c).loc[["none", "reverse", "scale", "flip"]].plot.bar(ax=a_, rot=0); a_.set_title(f"honest members: {c}"); a_.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIGS / "lab_security_rules.png", dpi=150); plt.show()
json.dump({k: v for k, v in DROP.items()}, open(OUT / "security_guard_drops.json", "w"))'''),
("md", "## 3 · Threshold poisoning\nRun live in notebook 16, section 6 (`results/labs/threshold_poisoning.csv`). The saved experiments are in notebook 04 (experiment 6) and 05 (experiment 9)."),
("code", '''p = OUT / "threshold_poisoning.csv"
display(pd.read_csv(p).round(4) if p.exists() else "run notebook 16 first")'''),
("md", "## 4 · The privacy spy against every privacy level\nThe direct attack on one training step of member A (notebook 08 explains it), at ε = 8, 3 and 1 with the final clipping (32) and batch (8,192), and without noise. 15 tries per setting; the guess gets as many tries as the spy."),
("code", '''torch.manual_seed(SEED); m0 = Detector(d); x = orgs["A"]; pool = np.asarray(x.Xtr[x.ytr == 0][:2000]); rng = np.random.default_rng(SEED); rows = []
for eps in (None, 8, 3, 1):
    dp = None if eps is None else dict(clip=NOISE_NEW["clip"], sigma=dp_sigma(eps, len(x.Xtr), NOISE_NEW["bs"], C.ROUNDS_PRE + C.ROUNDS_POST))
    for n in (1, 4, 16, 64):
        for i in range(15):
            ix = np.sort(rng.choice(len(x.Xtr), n, replace=False)); r = leak_from_gradient(m0, np.asarray(x.Xtr[ix]), x.ytr[ix], pool, dp=dp, seed=i)
            rows.append(dict(eps="none" if eps is None else eps, sigma=0 if dp is None else dp["sigma"], flows=n, spy=r["err"], guess=r["guess"], win=r["err"] < r["guess"]))
SP = pd.DataFrame(rows); SP.to_csv(OUT / "security_spy.csv", index=False)
display(SP.groupby(["eps", "flows"]).agg(sigma=("sigma", "first"), spy_error=("spy", "median"), guess_error=("guess", "median"), spy_wins=("win", "sum"), tries=("win", "size")).round(4))'''),
]

# ======================================================================================================== 19
RISK = [
("md", """# 19 · The risk score, the verdict and the explanations
What an analyst sees for every flow, built live at organisation A with its own two-head model:

1. The 0-100 risk score: `risk = 100 · (w · (1 − P(benign)) + (1 − w) · A)`, where A is the share of benign calibration flows with a lower reconstruction error
2. How w is chosen (known families only; the hidden family can never be used)
3. The verdict: **known** (with its family), **suspicious-unknown**, or **benign**
4. Why a flow was flagged: per-feature reconstruction error (Layer 2) and SHAP values (Layer 1)"""),
("code", SETUP_LAB + '''
from src.models import Detector, OrgDetector, get_orgs, local_train, scores
from src.risk import risk_score, verdict, tune_w
from src.experiments import _owned
orgs = get_orgs(); x = orgs["A"]; d = x.Xtr.shape[1]; SEED = 0; cols = json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"]
torch.manual_seed(SEED); m = local_train(Detector(d), x.Xtr, x.ytr, epochs=C.ROUNDS_PRE + C.ROUNDS_POST, seed=SEED); det = OrgDetector(m, x.Xcal)
print("trained; thresholds", det.t1, det.t2)'''),
("md", "## 1-2 · Choosing w\nw is tuned on the first 30% (in time) of A's test flows, known families only, and kept within [0.2, 0.8] so that Layer 2 always counts (decision 24)."),
("code", '''cut = lambda a: np.asarray(a)[:max(20, int(.3 * len(a)))]; tail = lambda a: np.asarray(a)[int(.3 * len(a)):]
known = _owned("A", x.test_att); Xa = np.concatenate([cut(x.test_att[f]) for f in known]); Xb = cut(x.Xte_ben)
sa, sb = scores(m, Xa), scores(m, Xb); rows = []
for w in np.linspace(0, 1, 11):
    ra, rb = risk_score(sa["pb"], sa["s2"], det.cal_s2, w), risk_score(sb["pb"], sb["s2"], det.cal_s2, w); thr = np.quantile(rb, .99); rows.append(dict(w=w, known_detected_at_1pct=float((ra > thr).mean())))
display(pd.DataFrame(rows).round(3)); w, top = tune_w(det, Xa, Xb); print("chosen w =", w)'''),
("md", "## 3 · Scores and verdicts on the remaining 70% of the test flows"),
("code", '''rng = np.random.default_rng(SEED); pick = lambda a, k: a[np.sort(rng.choice(len(a), min(k, len(a)), replace=False))]
groups = [("benign", pick(tail(x.Xte_ben), 3000))] + [(f, pick(tail(a), 1000)) for f, a in sorted(x.test_att.items()) if len(a) >= 50]
X = np.concatenate([g for _, g in groups]); truth = np.concatenate([[n] * len(g) for n, g in groups])
lab, sc = verdict(det, X); risk = risk_score(sc["pb"], sc["s2"], det.cal_s2, w)
V = pd.DataFrame(dict(truth=truth, verdict=lab, risk=risk, trained_here=[t in C.ORG_FAMILIES["A"] for t in truth]))
display(pd.crosstab(V.truth, V.verdict, margins=True)); display(V.groupby("truth").risk.describe(percentiles=[.1, .5, .9]).round(1))
fig, ax = plt.subplots(figsize=(10, 3.6))
for t, g in V.groupby("truth"):
    ax.hist(g.risk, np.linspace(0, 100, 51), histtype="step", lw=1.5, label=f"{t} ({'known' if t in C.ORG_FAMILIES['A'] else 'never trained'})" if t != "benign" else "benign", weights=np.full(len(g), 100 / len(g)))
ax.set_yscale("log"); ax.set_xlabel("risk score"); ax.set_ylabel("% of the group"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(FIGS / "lab_risk.png", dpi=150); plt.show()
V.to_csv(OUT / "risk_verdicts_A.csv", index=False)'''),
("md", "## 4 · Why a flow was flagged\n**Layer 2:** the measurements the autoencoder rebuilt worst, per flow. **Layer 1:** SHAP values (expected gradients) of P(benign) for a sample of flagged flows; a negative value pushes the flow away from benign."),
("code", '''with torch.no_grad():
    xt = torch.as_tensor(X); _, rec = m(xt); err = ((rec - xt) ** 2).numpy()
V["top_reconstruction_errors"] = [", ".join(f"{cols[j]} ({e[j]:.1f})" for j in np.argsort(-e)[:3]) for e in err]
show = V[V.verdict != "benign"].groupby("truth").head(2); display(show[["truth", "verdict", "risk", "top_reconstruction_errors"]])
mean_err = pd.DataFrame(err, columns=cols).assign(truth=truth).groupby("truth").mean().T
display(Markdown("**Mean reconstruction error of each measurement, by family (top 12 for each attack family):**"))
display(pd.concat({t: mean_err[t].sort_values(ascending=False).head(12).round(2).reset_index().rename(columns={"index": "feature", t: "error"}) for t in mean_err.columns if t != "benign"}, axis=1))'''),
("code", '''import shap
class PBenign(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return torch.softmax(s.m.clf(x), 1)[:, :1]
bg = torch.as_tensor(np.asarray(x.Xcal[np.random.default_rng(SEED).choice(len(x.Xcal), 200, replace=False)]))
flag = np.flatnonzero(V.verdict.to_numpy() != "benign"); fl = torch.as_tensor(X[np.random.default_rng(SEED).choice(flag, min(300, len(flag)), replace=False)])
ex = shap.GradientExplainer(PBenign(m).eval(), bg); sv = ex.shap_values(fl); sv = np.asarray(sv).reshape(len(fl), -1)
imp = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.4)); imp.head(15)[::-1].plot.barh(ax=ax, color=["#d0202e" if c.startswith(("hs_", "hp_")) else "#2f6db5" for c in imp.head(15).index[::-1]])
ax.set_title("Layer 1 at A: mean |SHAP| of P(benign) over flagged flows (red = host behaviour)"); plt.tight_layout(); plt.savefig(FIGS / "lab_shap_A.png", dpi=150); plt.show()
imp.to_csv(OUT / "shap_A.csv")'''),
]

# ======================================================================================================== 20
GLOSS = [
("md", """# 20 · Concepts and glossary
Every concept the project uses, with its definition, its formula, where it lives in the code, and a small example you can run. Grouped by topic:

**A. Data** · flow, CICFlowMeter, family, sub-type, host behaviour, distribution shift
**B. Learning** · supervised, unsupervised / one-class, MLP, autoencoder, cross-entropy, class weights, macro-F1, XGBoost, Isolation Forest
**C. Alarms** · false-alarm rate, conformal calibration, union bound, p-value, evidence, risk score
**D. Federated learning** · federated learning, round, update, FedAvg, FedProx, non-IID, robust aggregation (median, Krum, Multi-Krum, clipping), the Guard
**E. Security** · CIA triad, authenticity, Ed25519, replay, threat model, malicious member, poisoning, gradient leakage, differential privacy (ε, δ, DP-SGD, clipping, noise multiplier, accountant), secure aggregation
**F. The experiments** · hidden family, first victim, report, immunity gain G, control arm, run / seed"""),
("code", SETUP_LAB + "\nrng = np.random.default_rng(0)"),
("md", """## A · Data
| Term | Meaning | In the code |
|---|---|---|
| **Flow** | all packets of one connection (same 5-tuple) within a time limit, summarised by ~80 numbers: duration, packet counts and sizes, inter-arrival times, flags | `data/raw`, `src/data.py` |
| **CICFlowMeter** | the tool that turned the packet captures of both datasets into flows; because both used it, the two networks share columns | |
| **Family / sub-type** | our grouping of labels (e.g. family `dos` = sub-types DoS Hulk, GoldenEye, slowloris, Slowhttptest, DDoS) | `data.canon` |
| **Host behaviour** | what the source host did in the past 60 / 300 s: flows, distinct destinations and ports, share of failures, regularity | `features.host_features` |
| **Distribution shift** | the same measurement is distributed differently in two places (here: two networks), so a model learned in one transfers badly | notebook 15 §7 |"""),
("md", """## B · Learning
| Term | Meaning | In the code |
|---|---|---|
| **Supervised** | learns from labelled examples (Layer 1, the large own model, XGBoost, logistic regression) | |
| **Unsupervised / one-class** | learns what *normal* looks like from benign data only and flags what differs (Layer 2, Isolation Forest) | |
| **MLP** | a stack of linear layers with ReLU between them; Layer 1 is 98-64-32-10 | `models.Detector.clf` |
| **Autoencoder** | a network that squeezes its input through a narrow middle (8 numbers) and rebuilds it; badly rebuilt flows are unusual | `models.Detector.ae` |
| **Cross-entropy** | −log of the probability the model gives to the true class | `F.cross_entropy` |
| **Class weights** | rare classes count more: `w_c = √(N / (n_c · K))` | `improve._class_weights` |
| **Macro-F1** | F1 = 2·precision·recall / (precision + recall), averaged over classes with equal weight, so rare attacks count as much as benign | `models.macro_f1` |
| **XGBoost** | boosted decision trees, a strong baseline on tabular data | experiment 1 |
| **Isolation Forest** | random trees that isolate unusual points in few splits | experiment 2 |"""),
("code", '''from sklearn.metrics import f1_score
y = np.array([0] * 95 + [1] * 5); p = np.zeros(100, int)
print("A model that calls everything benign: accuracy", (y == p).mean(), "| macro-F1", round(f1_score(y, p, average="macro", zero_division=0), 3), "<- why we never report accuracy")
import torch.nn as nn
ae = nn.Sequential(nn.Linear(2, 1), nn.Linear(1, 2)); opt = torch.optim.Adam(ae.parameters(), 0.05); t = torch.linspace(-1, 1, 200)[:, None]; normal = torch.cat([t, 2 * t], 1) + 0.02 * torch.randn(200, 2)
for _ in range(400):
    opt.zero_grad(); ((ae(normal) - normal) ** 2).mean().backward(); opt.step()
with torch.no_grad():
    print("autoencoder trained on points along y = 2x: error on a normal point", float(((ae(torch.tensor([[0.5, 1.0]])) - torch.tensor([[0.5, 1.0]])) ** 2).mean()), "| on an unusual point", float(((ae(torch.tensor([[0.5, -1.0]])) - torch.tensor([[0.5, -1.0]])) ** 2).mean()))'''),
("md", """## C · Alarms
| Term | Meaning | In the code |
|---|---|---|
| **False-alarm rate** | share of benign flows that raise an alarm; our target is 1% | everywhere |
| **Conformal calibration** | τ = k-th smallest of n benign scores, k = ⌈(n+1)(1−α)⌉; guarantees ≤ α if new benign flows resemble the calibration flows | `models.conformal_tau` |
| **Union bound** | if layer 1 alarms on ≤ α/2 and layer 2 on ≤ α/2, together they alarm on ≤ α | `models.OrgDetector` |
| **p-value** | share of benign calibration flows scoring at least as high; small p = rare for normal traffic | `evidence.EvidenceDetector` |
| **Evidence** | E = Σ w·(−log p): rare on several scores at once adds up | design 4 |
| **Risk score** | 0-100 mix of Layer 1 and Layer 2 for the analyst | `risk.risk_score` |"""),
("code", '''n, alpha = 2000, 0.01; cal = rng.normal(size=n); k = math.ceil((n + 1) * (1 - alpha)); tau = np.sort(cal)[k - 1]; new = rng.normal(size=200_000)
print(f"conformal: n = {n}, k = {k}, tau = {tau:.3f}; false alarms on 200,000 new normal scores: {100 * (new > tau).mean():.2f}% (target 1%)")
p = (1 + (cal[None, :] >= new[:5, None]).sum(1)) / (n + 1); print("p-values of five new normal scores:", p.round(3))'''),
("md", """## D · Federated learning
| Term | Meaning | In the code |
|---|---|---|
| **Federated learning** | members train one model together; only model changes leave a member, never data | `federated.federated_rounds` |
| **Round** | coordinator sends g, members train, send Δ, coordinator combines | notebook 08 |
| **FedAvg** | g ← g + Σ n_m Δ_m / Σ n_m (weighted by each member's rows) | `federated.aggregate` |
| **FedProx** | adds (μ/2)·‖w − g‖² to the local loss so members do not drift far | `models.local_train(mu=)` |
| **Non-IID** | members' data differ (labels, traffic), which slows and biases training | notebook 17 |
| **Coordinate median** | the median of each number over the members; one outlier cannot move it far | `aggregate("median")` |
| **Krum / Multi-Krum** | keep the update(s) closest to the others (sum of distances to the n−f−2 nearest), average the kept ones | `aggregate("multikrum")` |
| **Norm clipping** | scale every update down to the median norm | `aggregate("clip")` |
| **The Guard** | drop a member whose update is too large or harms everyone else's normal traffic | `improve.Guard` |"""),
("code", '''import torch
from src.federated import aggregate
D_ = torch.tensor([[1.0, 1.0], [1.1, 0.9], [0.9, 1.1], [-20.0, -20.0]]); W = torch.tensor([100., 100., 100., 100.])
for r in ("fedavg", "clip", "median", "multikrum", "clip+multikrum"):
    print(f"{r:15s} -> {aggregate(D_, W, r).numpy().round(3)}   (three honest updates near (1, 1), one attacker at (-20, -20))")'''),
("md", """## E · Security
| Term | Meaning | In the code |
|---|---|---|
| **Confidentiality / integrity / availability** | data not read / not changed / still usable by those allowed (lecture 1) | threat table |
| **Authenticity** | the message comes from who it claims | Ed25519 |
| **Ed25519** | a digital signature on an elliptic curve: 32-byte public key, 64-byte signature | `federated.make_keys` |
| **Replay** | sending an old valid message again; stopped by the round number | `federated.Coordinator` |
| **Threat model** | who the attackers are and what they can do | report section 04 |
| **Poisoning** | corrupting training or calibration data, or an update, to make the model fail | experiments 6-9 |
| **Gradient leakage** | rebuilding training data from a shared update | `privacy.leak_from_gradient` |
| **Differential privacy (ε, δ)** | a training algorithm whose output changes little whether one record is in or out; smaller ε = stronger privacy | |
| **DP-SGD** | clip each record's gradient to C, add Gaussian noise σ·C to the sum, then step | `improve.dp_train`, Opacus |
| **Accountant** | computes ε after many noisy steps (RDP); we invert it to get σ for a target ε | `models.dp_sigma` |
| **Secure aggregation** | cryptography that lets the coordinator see only the sum; not used, because the Guard must see each update | |"""),
("code", '''from src.federated import make_keys, update_bytes, Coordinator
keys = make_keys(["A"]); c = Coordinator(keys); u = torch.zeros(4); m_ = update_bytes(u, "A", 1); s = keys["A"].sign(m_)
print("genuine:", c.accept("A", 1, u, s), "| replay:", c.accept("A", 1, u, s), "| altered:", c.accept("A", 2, u + 1e-6, keys["A"].sign(m_)))
from src.models import dp_sigma
display(pd.DataFrame([dict(epsilon=e, sigma_batch_512=dp_sigma(e, 120000, 512, 10), sigma_batch_8192=dp_sigma(e, 120000, 8192, 10)) for e in (1, 3, 8)]).round(3).set_index("epsilon"))
g = torch.tensor([[3.0, 4.0], [0.3, 0.4]]); C_ = 1.0; cl = g * torch.clamp(C_ / g.norm(dim=1, keepdim=True), max=1)
print("clipping two per-record gradients of norm 5 and 0.5 to C = 1:", cl.numpy(), "-> no single record can move the sum by more than C")'''),
("md", """## F · The experiments
| Term | Meaning |
|---|---|
| **Hidden family** | an attack family removed from every member's training rows, to play the role of a new attack |
| **First victim** | the member that meets the hidden attack first; its analyst confirms 200 flows |
| **Report** | those confirmed flows, added to the victim's training rows from round 7 |
| **Immunity gain G** | rise in detection of the hidden family at the *other* members, after the report, in percentage points |
| **Control arm** | the same extra rounds without the report, so G measures the report and not the extra training |
| **Run / seed** | one repetition with its own random numbers; results are averaged over 3 to 5 runs |
| **Design 1-4** | the four ways a member turns the shared model into alarms (notebook 07, report section 04) |
| **Repaired / final system** | experiment 8 (runs 11-13) / experiment 9 (runs 30-32) |"""),
]


def build(sel=()):
    todo = {"15_data_exploration": DATA, "16_thresholds_and_conformal": THRESH, "17_federated_learning_mechanics": FL, "18_security_lab": SEC,
            "19_risk_score_and_explanations": RISK, "20_concepts_and_glossary": GLOSS}
    out = []
    for name, cells in todo.items():
        if not sel or any(s in name for s in sel):
            nb(cells, NBDIR / f"{name}.ipynb"); out.append(NBDIR / f"{name}.ipynb")
    return out


if __name__ == "__main__":
    sel = [a for a in sys.argv[1:] if not a.startswith("--")]
    paths = build(sel); print("written:", ", ".join(p.name for p in paths))
    if "--run" in sys.argv:
        sys.exit(max(run(p) for p in paths))
