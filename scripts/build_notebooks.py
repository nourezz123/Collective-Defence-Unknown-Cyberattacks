"""Regenerates the five notebooks in notebooks/ (they only call code in src/ and scripts/run_full.py).
Each notebook runs the jobs it needs if their shards are missing, collects the shards, draws the figures and judges the
experiment against the success level written in the proposal."""
import nbformat as nbf
import sys
from pathlib import Path

SETUP = '''import sys, pathlib, warnings
warnings.filterwarnings("ignore")
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import config as C
from src import report as R, experiments as E
from IPython.display import display
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 120)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
print("data:", C.DATA, "\\nresults:", C.RES, "\\nFAST mode:", C.FAST, "| seeds:", C.SEEDS, "| hit sizes:", C.HIT_SIZES,
      "| rounds:", C.ROUNDS_PRE, "+", C.ROUNDS_POST)
assert not C.FAST and not C.VALIDATE, "FAST or VALIDATE mode is on (IDS_FAST / IDS_VALIDATE): this is not the full run. Unset it and rerun."'''

NB = {}

# ======================================================================================================== 01
NB["01_data_and_organisations"] = [
("md", """# 01 · Data, host behaviour and the six organisations
**Proposal stages 1-2 (sections 06 and 08, steps 1-2).** From two public datasets to six simulated organisations:

1. **Audit** - corrected CIC-IDS2017 (`data/raw/cic_corrected/*.csv`) and CIC-UNSW-NB15 (`data/raw/unsw/CICFlowMeter_out.csv`): drop *Attempted* flows, bad timestamps, NaN/inf rows and duplicates; keep only columns that exist in both networks with compatible benign ranges. Every fix is counted.
2. **Host behaviour over time** - for each flow, what did its source host do in the previous 1 and 5 minutes (flows, distinct destinations, distinct ports, failed-connection share, timing regularity). Backward-looking only, computed per source host (`hs_*`) and per source-destination pair (`hp_*`), with a gateway check.
3. **Six organisations** - CIC-IDS2017 becomes A, B, C and UNSW-NB15 becomes D, E, F. Benign hosts are split among organisations; every split is by **time**, never random.

Decisions the code makes are listed in `DECISIONS.md`. The heavy steps (reading ~5.6 M flows) are cached; set `RERUN = True` to redo them."""),
("code", SETUP + "\nfrom src import pipeline, data as D\nfrom src.models import get_orgs, cache_orgs\nfrom src.partitions import load_partitions\nRERUN = False   # True = rebuild audit, host features and partitions from the raw CSVs (about 10 minutes)"),
("md", "## 1 · Audit: what the cleaning removed"),
("code", """if RERUN or not (C.RES / 'audit.csv').exists():
    pipeline.run_audit(drop_mismatch=True)
audit = pd.read_csv(C.RES / 'audit.csv')
drops = audit.set_index('network')[['rows_raw', 'dropped_attempted', 'dropped_bad_time', 'dropped_nan_inf', 'dropped_duplicate', 'rows_clean']]
display(drops)
print((100 * (1 - drops.rows_clean / drops.rows_raw)).round(2).rename('% of rows removed').to_string())
# timestamps: both datasets write the day first, so a month-first parse would silently give wrong dates
print(audit[['network', 'ts_min', 'ts_max']].to_string(index=False))
assert audit.loc[0, 'ts_min'] >= '2017-07-03' and audit.loc[0, 'ts_max'] < '2017-07-09', 'CIC timestamps outside 3-8 July 2017'
assert audit.loc[1, 'ts_min'] >= '2015-01-22' and audit.loc[1, 'ts_max'] < '2015-02-20', 'UNSW timestamps outside the capture days'"""),
("code", """# flow counts per family after cleaning vs the published ones in proposal section 07
published = {'dos': 380688 + 4467, 'scan': 158930 + 16735, 'password': 13835, 'web': 2180, 'botnet': 1966, 'exploits': 30951, 'fuzzers': 29613, 'generic': 4632}
fam = audit.set_index('network')[[c for c in audit.columns if c.startswith('n_') and c != 'n_benign']].T
fam.index = fam.index.str[2:]
fam = fam.fillna(0).astype(int).assign(total=lambda d: d.sum(axis=1), published=pd.Series(published)).fillna(0)
fam['hidden family candidate (>= 1000 flows)'] = fam.total >= 1000
display(fam)
ax = fam[['total', 'published']].drop(index=['other'], errors='ignore').plot.bar(figsize=(8, 3.2), logy=True, rot=0)
ax.set_title('Attack flows per family: after our cleaning vs the proposal table'); plt.show()"""),
("md", """## 2 · Common feature set
A feature is kept only if it exists in both networks, is not constant, and the median of each network's benign traffic lies inside the other's 1%-99% range (so the two datasets mean the same thing by it). Flow ID, IP addresses, source port and timestamp are **never** given to a model."""),
("code", """rep = pd.read_csv(C.RES / 'feature_range_report.csv')
fs = E.feature_sets()
print(len(rep), 'candidate columns ->', len(fs['flow']), 'flow features kept;', len(fs['host']), 'host-behaviour columns;', len(fs['all']), 'model inputs')
display(rep[rep.range_mismatch | rep.constant][['feature', 'constant', 'range_mismatch', 'cic_med', 'unsw_med']].round(3))
forbidden = {'Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Timestamp', 'ts', 'src', 'dst', 'sport'}
assert not forbidden & set(fs['all']), 'an identifier leaked into the model inputs'"""),
("md", """## 3 · Host behaviour over time
`hs_60s_*` / `hs_300s_*` summarise what the **source host** did before this flow; `hp_*` do the same per source-destination pair. In CIC-IDS2017 all outside attacks come through one gateway address, so the gateway check asks whether a model could separate attack from benign from the source address alone."""),
("code", """if RERUN:
    pipeline.run_host_features()
hc = [c for c in fs['host'] if c.startswith('hs_60s_')]
cic = pd.read_parquet(C.PROC / 'cic.parquet', columns=['family', 'src'] + hc)      # only the columns needed (the full table is ~1 GB)
print(len(fs['host']), 'host columns')
display(cic.groupby('family')[hc].mean().round(2))
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
gate = []
for net in ['cic', 'unsw']:
    df = cic[['family', 'src']] if net == 'cic' else pd.read_parquet(C.PROC / 'unsw.parquet', columns=['family', 'src'])
    y = (df.family != 'benign').astype(int)
    t = DecisionTreeClassifier(max_depth=3).fit(df[['src']], y)
    gate.append(dict(network=net, F1_from_source_id_alone=round(f1_score(y, t.predict(df[['src']])), 3),
                     top_attacker_share_of_attack_flows=round(df[y == 1].src.value_counts(normalize=True).iloc[0], 3)))
display(pd.DataFrame(gate))
del cic, df"""),
("md", """**Reading the gateway check.** If the source-id-only model scores high, the per-host features may only be learning that one address; the per-pair features (`hp_*`) and the held-out-family tests in notebook 02 are then the evidence to trust."""),
("md", """## 4 · The six organisations and the time split
Benign flows: split among the three organisations of a network by source host, then **by time**: the first 60% trains, and the last 40% is cut into 40 blocks that alternate between calibration and test (so both come from the same period, which keeps the 1% threshold valid). Attack flows: each family and sub-type is cut at its own median time - first half = training data of the owning organisations (and the pool the first victim is drawn from), second half = test data shared by **all** organisations of the network, so every member can be tested on every family of its network."""),
("code", """if RERUN or not (C.PARTS / 'org_A.parquet').exists():
    pipeline.run_partitions()
man = pd.read_csv(C.RES / 'partition_manifest.csv')
display(man.pivot_table(index=['org', 'split'], columns='family', values='flows', fill_value=0).astype(int))
owned = pd.DataFrame({o: pd.Series(C.ORG_FAMILIES[o]) for o in C.ORGS}).T
print('attack families in each organisation\\'s own training data (proposal section 06):'); display(owned)"""),
("code", """parts, hit = load_partitions()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
tr = man[man.split == 'train'].pivot_table(index='org', columns='family', values='flows', fill_value=0).drop(columns='benign')
te = man[man.split == 'test'].pivot_table(index='org', columns='family', values='flows', fill_value=0).drop(columns='benign')
tr.plot.bar(stacked=True, ax=axs[0], rot=0, legend=False); axs[0].set_title('attack flows in training data (what each member knows)')
te.plot.bar(stacked=True, ax=axs[1], rot=0); axs[1].set_title('attack flows in test data (every member is tested on its network)')
axs[1].legend(fontsize=7, ncol=2); plt.tight_layout(); plt.show()
# time ranges of the three benign splits must not overlap (train < calibration < test), per organisation
rows = []
for o, df in parts.items():
    b = df[df.family == 'benign']; t0 = df.ts.min()
    r = {s: (b[b.split == s].ts.min() - t0) / 3600 for s in ('train', 'calib', 'test')}
    r.update({s + '_end': (b[b.split == s].ts.max() - t0) / 3600 for s in ('train', 'calib', 'test')})
    rows.append(dict(org=o, **{k: round(v, 1) for k, v in r.items()}))
tt = pd.DataFrame(rows).set_index('org'); display(tt)
print('benign splits are cut by time; with the per-organisation caps the three windows are time-ordered samples of the capture period')"""),
("md", """## 5 · Which families can be the hidden one?
A family can be hidden only where there are enough test flows and enough early flows for the first victim's 50 / 200 / 1,000 labelled examples."""),
("code", """pool = hit.groupby(['network', 'family']).size().unstack(0).fillna(0).astype(int)
test = man[man.split == 'test'].groupby(['org', 'family']).flows.sum().unstack(0).fillna(0).astype(int)
display(pd.concat({'first-victim pool': pool, 'test flows per member': test}, axis=1))
print('hidden families used:', C.HIDDEN_CANDIDATES, '| cross-network:', C.CROSS_NETWORK)
print('web attacks and botnet stay in training but are not hidden families: the corrected data has only a few hundred flows of each (see README).')"""),
("md", "## 6 · Scaled arrays for the experiments\nEach organisation scales its inputs with **its own benign statistics** (never shared). The scaled arrays are written once to a memory-mapped cache so that parallel workers share them."),
("code", """orgs = get_orgs(parts=parts, feat_cols=fs['all'])
print(pd.DataFrame({o: dict(train=len(x.Xtr), calib=len(x.Xcal), test_benign=len(x.Xte_ben), test_attack=sum(len(a) for a in x.test_att.values())) for o, x in orgs.items()}).T)
print('cache:', C.PROC / 'orgcache')"""),
]

# ======================================================================================================== 02
NB["02_detector_and_federation"] = [
("md", """# 02 · The two-layer detector, host behaviour, federation and signed updates
**Proposal stages 3-4 (experiments 1 and 2, methodology steps 3-4).**

* **Layer 1** is a small neural network that names known families; **Layer 2** is an autoencoder trained on benign traffic only. Each organisation sets its own alert threshold by **conformal calibration**: `tau = k-th smallest benign score, k = ceil((n+1)(1-alpha))`, alpha = 1% split 0.5% / 0.5% between the layers.
* **Experiment 1** - is the detector sound on known attacks? (vs XGBoost and Logistic Regression)
* **Experiment 2** - does host behaviour reveal families the model never saw? (vs flow features only and Isolation Forest)
* **Federation** - local-only vs FedAvg vs FedProx vs pooled data, then the **signature tests**: forged, altered and replayed updates must all be rejected.

Every number is the mean over `C.SEEDS` random seeds with a 95% interval. Missing shards are computed by `scripts/run_full.py` (resumable, parallel)."""),
("code", SETUP + "\nR.ensure(['exp1', 'exp2', 'fed'])"),
("md", """## Experiment 1 - known attacks
Success level: macro-F1 within 3 points of XGBoost and false alarms near 1%. Macro-F1 is averaged over the classes that exist in the organisation's test data."""),
("code", """s1 = R.collect('exp1_s*_summary.csv'); rec1 = R.collect('exp1_s*_recall.csv')
s1.to_csv(C.RES / 'exp1_summary.csv', index=False); rec1.to_csv(C.RES / 'exp1_recall.csv', index=False)
f1 = R.mean_ci(s1, ['org', 'model'], 'macro_f1')
display(f1.pivot(index='org', columns='model', values='mean').round(3))
v1 = R.judge_exp1(s1); display(v1)
fig, ax = plt.subplots(figsize=(8, 3.4))
f1.pivot(index='org', columns='model', values='mean').plot.bar(ax=ax, rot=0, yerr=f1.pivot(index='org', columns='model', values='ci95'), capsize=2)
ax.set_ylabel('macro-F1'); ax.set_title('Experiment 1: known attacks, mean over seeds with 95% interval'); plt.show()
print(f'{int(v1.success.sum())} of {len(v1)} organisations meet the success level')"""),
("code", """# recall of each known family at the 1% false-alarm threshold, and the real false-alarm rate per organisation
display(rec1.groupby(['org', 'family']).recall_at_1pct.mean().unstack().round(3))
fa = s1[s1.model.str.startswith('two')].groupby('org').false_alarm.agg(['mean', 'std']).round(4)
display(fa.rename(columns={'mean': 'false-alarm rate on LATER benign traffic', 'std': 'sd over seeds'}))
print('target alpha = 1%. Calibration and test benign flows are separated in time, so the realised rate may drift from 1%; we report it as it is.')"""),
("md", """## Experiment 2 - does host behaviour reveal unseen families?
Each family is hidden in turn (removed from the training data of **all six** organisations). Detection rate of the hidden family at each organisation's own 1% false-alarm threshold, for flow features only, flow + host features, and an Isolation Forest baseline. Success level: at least two families that flow features miss gain 20 points or more."""),
("code", """r2 = R.collect('exp2_*_s*.csv'); r2.to_csv(C.RES / 'exp2_unseen.csv', index=False)
t2 = R.judge_exp2(r2); display(t2)
fig, ax = plt.subplots(figsize=(8, 3.4))
(100 * t2[['isolation forest', 'flow only', 'flow + host']]).plot.bar(ax=ax, rot=0)
ax.set_ylabel('hidden family detected (%) at 1% false alarms'); ax.set_title('Experiment 2: unseen families'); plt.show()
print('families that flow features missed and host features rescued by >= 20 points:', list(t2.index[t2['success family']]))
display(r2.groupby('variant')[['rate', 'layer1', 'layer2', 'false_alarm']].mean().round(3))"""),
("code", """# which layer catches the unseen family? (flow + host variant) and per-organisation detail
d = r2[r2.variant == 'flow + host'].groupby(['hidden', 'org'])[['rate', 'layer1', 'layer2']].mean().round(3)
display(d.unstack('org')['rate'])
fig, ax = plt.subplots(figsize=(8, 3))
r2[r2.variant == 'flow + host'].groupby('hidden')[['layer1', 'layer2']].mean().mul(100).plot.bar(ax=ax, rot=0)
ax.set_ylabel('% flagged by each layer'); ax.set_title('Layer 1 (classifier) vs Layer 2 (autoencoder) on the hidden family'); plt.show()"""),
("md", """## Federation: does training together work at all?
Sanity check of the training loop with no hidden family. **Pooled data is the upper limit** (all six training sets in one model, then fine-tuned on each member's own data exactly like the federated model). Federation is expected to match local models on *known* attacks; its benefit is measured on unseen ones in notebook 03."""),
("code", """fed = R.collect('fed_s*.csv'); fed.to_csv(C.RES / 'federation_check.csv', index=False)
ft = R.mean_ci(fed, ['org', 'method'], 'macro_f1').pivot(index='org', columns='method', values='mean')[['local only', 'FedAvg', 'FedProx', 'pooled (upper limit)']]
display(ft.round(3)); display(ft.mean().round(3).rename('mean over organisations').to_frame().T)
ft.plot.bar(figsize=(8, 3.4), rot=0); plt.ylabel('macro-F1 (known families)'); plt.title('Local vs federated vs pooled'); plt.show()"""),
("md", """## Signed updates
Every update is signed with Ed25519 over *(update, member id, round)*. The coordinator must accept only the legitimate update."""),
("code", """sig = E.signature_tests(); sig.to_csv(C.RES / 'signature_tests.csv', index=False); display(sig)
assert sig.accepted.tolist() == [True, False, False, False, False], 'a forged, altered or replayed update was accepted'
print('PASS: forged, altered and replayed updates are all rejected; only the legitimate one is accepted.')
print('A signature proves WHO sent an update, not that it is honest - that is what the poisoning defences in notebook 04 are for.')"""),
]

# ======================================================================================================== 03
NB["03_immunity"] = [
("md", """# 03 · Immunity: do the other members gain protection? (core)
**Proposal stage 5 (experiments 3 and 4, methodology step 5).**

```
Hide      the family is removed from all six organisations' training data
Before    test every member on it (each at its own 1% false-alarm threshold)
Hit       ONE member (the first victim) gets 50, 200 or 1,000 analyst-confirmed flows of it
Update    federated rounds - no traffic is shared, only signed model updates
After     test the same members again
```
**Immunity gain** `G = mean over the other members (rate after - rate before)` in percentage points. The **control** runs the same extra rounds *without* the victim's flows, so `G_net = G - G_control` measures shared knowledge, not extra training. Baselines: each member alone (no sharing) and pooled data (the upper limit).

Every suitable member takes a turn as first victim, for every hidden family, every hit size, every seed. This is the longest computation of the project; results are saved per (family, seed) and the notebook resumes where it stopped."""),
("code", SETUP + "\nR.ensure(['exp3'])"),
("code", """res = R.collect('exp3_*_s*.csv'); res.to_csv(C.RES / 'exp3_immunity.csv', index=False)
print(len(res), 'rows;', res.hidden.nunique(), 'hidden families;', res.victim.nunique(), 'victims;', res.seed.nunique(), 'seeds;', sorted(res.hit_n.unique()), 'hit sizes')
print('mean false-alarm rate after sharing:', round(res.fpr_after.mean(), 4), '(target 0.01)')"""),
("md", "## Experiment 3 - immunity inside the victim's network\nSuccess level: **G at least 20 points inside one network**."),
("code", """inside, best = R.judge_exp3(res)
display(inside)
print('best hit size per family:'); display(best)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
for h, g in inside.groupby('hidden'):
    axs[0].errorbar(g.hit_n, g.G_net, yerr=g.ci95, marker='o', capsize=2, label=h)
axs[0].axhline(20, color='k', ls='--', lw=1); axs[0].set_xscale('log'); axs[0].set_xlabel('flows sent by the first victim'); axs[0].set_ylabel('G net of control (points)')
axs[0].set_title('Immunity gain vs flows needed'); axs[0].legend(fontsize=7)
b = inside[inside.hit_n == inside.hit_n.max()].set_index('hidden')[['G_control', 'G_net']]
b.plot.bar(stacked=True, ax=axs[1], rot=0); axs[1].set_title('largest hit: extra training (control) vs shared knowledge'); axs[1].set_ylabel('points'); plt.tight_layout(); plt.show()"""),
("code", """# federation vs "each member alone" vs pooled data (hit size 200, where the pooled model was trained)
cmp = inside[inside.hit_n == 200].set_index('hidden')[['G_local', 'G', 'G_pooled']].rename(columns={'G_local': 'each member alone', 'G': 'federated', 'G_pooled': 'pooled data (upper limit)'})
display(cmp.round(2)); cmp.plot.bar(figsize=(8, 3.2), rot=0); plt.ylabel('gain over before (points)'); plt.title('Where does federation sit between no sharing and pooled data?'); plt.show()
print('Any weak pooled result is reported as it is: the pooled model must still serve six differently scaled organisations.')"""),
("md", "### How many federated rounds are needed?\nDetection by the other members after each round (thresholds re-calibrated, no local fine-tuning), with the control."),
("code", """cur = E.rounds_curve(res, 'inside'); cur = cur[cur.hit_n == 200]
hs = list(cur.hidden.unique())
fig, axs = plt.subplots(1, len(hs), figsize=(3.2 * len(hs), 3), sharey=True); axs = np.atleast_1d(axs)
for ax, (h, g) in zip(axs, cur.groupby('hidden')):
    ax.plot(g['round'], g.hit, marker='o', label='victim shares'); ax.plot(g['round'], g.control, marker='s', ls='--', label='control'); ax.set_title(h); ax.set_xlabel('round after the hit')
axs[0].set_ylabel('hidden family detected (%)'); axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()
need = []
for h, g in cur.groupby('hidden'):
    ok = g[(g.hit - g.control) >= 20]
    need.append(dict(hidden=h, rounds_to_20_points=int(ok['round'].min()) if len(ok) else None))
display(pd.DataFrame(need).set_index('hidden'))"""),
("md", """### Would Layer 2 have raised the first alert by itself?
The first victim's own detector must notice the hidden attack before any analyst confirms it. `l2_before` is the share of hidden-family flows that the autoencoder alone flags at 1% false alarms - the part of the protocol that does not depend on a human."""),
("code", """v = res[res.is_victim].groupby(['hidden', 'victim'])[['rate_before', 'l1_before', 'l2_before']].mean().mul(100).round(1)
display(v.rename(columns={'rate_before': 'either layer (%)', 'l1_before': 'Layer 1 (%)', 'l2_before': 'Layer 2 only (%)'}))
print('Families with a low first-alert rate are the ones where a human analyst is what starts the whole chain.')"""),
("md", "## Experiment 4 - does immunity cross networks?\nOnly **denial of service** and **scanning** exist in both networks. `G` is computed separately for members inside the victim's network and members in the other network. Success level: the 95% interval of cross-network `G` is above zero."),
("code", """t4 = R.judge_exp4(res); t4.to_csv(C.RES / 'exp4_cross_network.csv', index=False); display(t4)
fig, ax = plt.subplots(figsize=(8, 3.4))
for (sc, h), g in t4.groupby(['scope', 'hidden']):
    ax.errorbar(g.hit_n, g.G_net, yerr=g.ci95, marker='o', capsize=2, label=f'{h} - {sc}', ls='-' if sc == 'inside' else '--')
ax.axhline(0, color='k', lw=1); ax.set_xscale('log'); ax.set_xlabel('flows sent by the first victim'); ax.set_ylabel('G net of control (points)')
ax.set_title('Inside the network vs across networks'); ax.legend(fontsize=7); plt.show()
cr = t4[t4.scope == 'cross-network']
for h, g in cr.groupby('hidden'):
    print(h, ': cross-network interval above zero at hit sizes', list(g[g['CI above zero']].hit_n) or 'none')"""),
("code", """# direction matters: CIC -> UNSW and UNSW -> CIC reported separately
x = res[~res.is_victim & ~res.same_network & res.hidden.isin(C.CROSS_NETWORK)].copy()
x['direction'] = np.where(x.victim.isin(['A', 'B', 'C']), 'CIC -> UNSW', 'UNSW -> CIC')
x['G_net'] = 100 * (x.rate_after - x.rate_control)
display(x.groupby(['hidden', 'direction', 'hit_n']).G_net.mean().unstack('hit_n').round(1))"""),
]

# ======================================================================================================== 04
NB["04_privacy_and_poisoning"] = [
("md", """# 04 · Attacks and defences: privacy and poisoning
**Proposal stage 6 (experiments 5 and 6, methodology steps 6-7).** Three hidden families (`password`, `dos`, `scan`) as in the proposal.

**Experiment 5 - confidentiality.** A *curious coordinator* follows the protocol but tries to rebuild a member's traffic: it optimises fake flows until their gradients match the member's update (Zhu et al., deep leakage from gradients), for a single gradient (the easy case) and for a full local round (the realistic case), and compares the rebuilt flow with a **random benign flow used as the guess**. Defence: DP-SGD (Opacus) at epsilon = 8, 3, 1. The guarantee covers one training record, not a whole host.

**Experiment 6 - integrity.** One of six members flips labels, reverses its update or scales it up; plain averaging vs norm clipping, coordinate-wise median and Multi-Krum. Separately, 0.5%-5% attack flows are slipped into one member's benign calibration data to push its threshold up, with and without a frozen, checked calibration window. Updates are signed (notebook 02)."""),
("code", SETUP + "\nR.ensure(['exp5', 'exp6', 'thr'])"),
("md", "## Experiment 5 - do updates leak traffic, and what does the fix cost?"),
("code", """util = R.collect('exp5_*_util.csv'); rec = R.collect('exp5_*_rec.csv')
util.to_csv(C.RES / 'exp5_utility.csv', index=False); rec.to_csv(C.RES / 'exp5_reconstruction.csv', index=False)
order = ['no privacy', 'eps=8', 'eps=3', 'eps=1']
r, u = R.judge_exp5(util, rec)
display(r.assign(p=r.privacy.map(order.index)).sort_values(['attack', 'p']).drop(columns='p'))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
for att, g in r.groupby('attack'):
    g = g.set_index('privacy').loc[order]; axs[0].plot(order, g.ratio, marker='o', label=att)
axs[0].axhline(1, color='k', ls='--', lw=1); axs[0].set_ylabel('rebuilt error / random-guess error'); axs[0].set_title('Reconstruction attack (below 1 = attack beats the guess)'); axs[0].legend(fontsize=8)
ui = u[u.scope == 'inside'].set_index('privacy').loc[order]; axs[1].bar(order, ui.G_net); axs[1].set_ylabel('immunity gain G net (points)'); axs[1].set_title('What privacy costs in protection'); plt.tight_layout(); plt.show()
display(u.assign(p=u.privacy.map(order.index)).sort_values(['scope', 'p']).drop(columns='p'))"""),
("code", """# a real flow beside its rebuild (scaled feature space), for the largest-deviation features
import json
ex = json.load(open(C.SHARDS / 'exp5_dos_s0_example.json'))
real = np.array(ex['real']); top = np.argsort(-np.abs(real))[:14]
fig, ax = plt.subplots(figsize=(10, 3.2)); w = .2
ax.bar(np.arange(len(top)) - 1.5 * w, real[top], w, label='real flow', color='k')
for i, (lab, vec) in enumerate(ex['rebuilt'].items()):
    ax.bar(np.arange(len(top)) + (i - .5) * w, np.array(vec)[top], w, label=f'rebuilt, {lab}')
ax.set_xticks(range(len(top))); ax.set_xticklabels([ex['features'][i] for i in top], rotation=60, ha='right', fontsize=7); ax.legend(fontsize=7); ax.set_title('Real vs rebuilt flow'); plt.tight_layout(); plt.show()"""),
("md", """**Reading it.** `ratio < 1` means the attack rebuilds the flow better than guessing a random benign one. The assumptions are the attacker's best case (known labels, small batches of 4 flows) and are listed in `DECISIONS.md`: the result is an upper bound on leakage, not a prediction of real-world risk."""),
("md", "## Experiment 6 - can one member break it?\nSuccess level: the best defence keeps **at least 80% of G**, and no forged update is accepted."),
("code", """agg = R.collect('exp6_*_agg.csv'); agg.to_csv(C.RES / 'exp6_aggregation.csv', index=False)
a, worst = R.judge_exp6(agg)
display(a.pivot(index='aggregation', columns='attack', values='share_of_clean_G').round(2).rename_axis('share of clean G kept'))
display(a.pivot(index='aggregation', columns='attack', values='known_f1').round(3).rename_axis('macro-F1 on known families (honest members)'))
display(worst)
fig, ax = plt.subplots(figsize=(8, 3.4)); a.pivot(index='aggregation', columns='attack', values='share_of_clean_G').plot.bar(ax=ax, rot=0)
ax.axhline(.8, color='k', ls='--', lw=1); ax.set_ylabel('share of clean immunity gain'); ax.set_title('One malicious member of six: which aggregation survives?'); plt.show()
print('defences that keep >= 80% in their worst case:', list(worst.index[worst['keeps >= 80% of G']]) or 'none')"""),
("code", """thr = R.collect('thr_*.csv'); thr.to_csv(C.RES / 'exp6_threshold.csv', index=False)
t = thr.groupby(['poison_share', 'defence'])[['tau2', 'detection', 'false_alarm', 'threshold_ratio']].mean().reset_index()
display(t.pivot(index='poison_share', columns='defence', values='detection').round(3).rename_axis('hidden-family detection'))
display(t.pivot(index='poison_share', columns='defence', values='tau2').round(5).rename_axis('Layer-2 threshold tau2'))
fig, ax = plt.subplots(figsize=(7, 3.2))
for d, g in t.groupby('defence'): ax.plot(100 * g.poison_share, 100 * g.detection, marker='o', label=d)
ax.set_xlabel('% attack flows slipped into the calibration data'); ax.set_ylabel('hidden family detected (%)'); ax.set_title('Threshold poisoning'); ax.legend(); plt.show()
print('window rejected by the check at:', sorted(thr[(thr.defence == 'checked window') & thr.window_rejected].poison_share.unique()))"""),
("code", """sig = E.signature_tests(); display(sig)
print('forged / altered / replayed updates accepted:', int(sig.accepted.sum() - 1), '(must be 0)')"""),
]

# ======================================================================================================== 05
NB["05_everything_together_and_demo"] = [
("md", """# 05 · Everything on, the risk score, and the demo
**Proposal stages 7-8 (experiment 7, methodology step 8, section 10).**

* **Experiment 7** switches every defence on together: privacy noise (eps = 3) x one malicious member (reversed updates) x robust aggregation (clip + Multi-Krum), for the hidden families `password` and `dos`. It reports the immunity gain, false alarms, accuracy on known families and **training time**, and names the best setting and its price.
* **Risk score** `Risk = 100 x [w (1 - P_benign) + (1 - w) A]` with `A` the share of benign calibration flows whose anomaly score is lower. Each alert is labelled *known (family)*, *suspicious-unknown* or *benign*. Layer 2 is explained by per-feature reconstruction error, Layer 1 by SHAP. `w` is tuned on validation data that **excludes the hidden family**: the first 30% (in time) of the test split, scored afterwards on the remaining 70%.
* **Scorecard** of the seven experiments against the success levels in the proposal.
* **Demo**: `streamlit run app/dashboard.py` replays held-out test flows through all six organisations."""),
("code", SETUP + "\nR.ensure(['exp7', 'risk'])"),
("md", "## Experiment 7 - every defence on"),
("code", """s7 = R.collect('exp7_*_summary.csv'); o7 = R.collect('exp7_*_orgs.csv'); rp = R.collect('exp7_*_replay.csv')
s7.to_csv(C.RES / 'exp7_summary_all.csv', index=False); o7.to_csv(C.RES / 'exp7_orgs.csv', index=False)
rp.to_csv(C.RES / 'replay.csv', index=False)
g = s7.groupby(['privacy', 'attacker', 'aggregation'])[['G_net', 'G', 'false_alarm', 'known_f1', 'minutes']].mean().reset_index().sort_values('G_net', ascending=False)
g.to_csv(C.RES / 'exp7_summary.csv', index=False)
display(g.round(3))
best = g.iloc[0]
print(f"best setting: privacy={best.privacy}, attacker={best.attacker}, aggregation={best.aggregation} -> G_net {best.G_net:.1f} points, false alarms {100 * best.false_alarm:.2f}%, {best.minutes:.1f} min per run")
base = g[(g.privacy == 'none') & (g.attacker == 'none') & (g.aggregation == 'fedavg')].iloc[0]
full = g[(g.privacy != 'none') & (g.attacker != 'none') & (g.aggregation == 'clip+multikrum')].iloc[0]
print(f"price of switching everything on: G_net {base.G_net:.1f} -> {full.G_net:.1f} points; training time x{full.minutes / base.minutes:.1f}")"""),
("code", """fig, ax = plt.subplots(figsize=(9, 3.6))
lab = g.privacy + ' | ' + g.attacker + ' | ' + g.aggregation
ax.barh(lab[::-1], g.G_net[::-1]); ax.set_xlabel('immunity gain G net of control (points)'); ax.set_title('Experiment 7: every combination'); plt.tight_layout(); plt.show()
by_h = s7.groupby(['hidden', 'privacy', 'attacker', 'aggregation']).G_net.mean().unstack('hidden').round(1); display(by_h)
print('The conflict the proposal expected: noise that hides a member\\'s data can also erase the small signal of a new attack and make a poisoned update harder to spot.')
display(s7.assign(dp=s7.privacy != 'none').groupby(['dp', 'aggregation']).G_net.mean().unstack().round(1))"""),
("md", "## Risk score and explanations"),
("code", """import json
rs = pd.read_csv(C.RES / 'risk_samples.csv'); info = json.load(open(C.RES / 'risk_w.json'))
print(f"organisation {info['victim']}, hidden family '{info['hidden']}', tuned w = {info['w']:.2f}")
display(rs.groupby(['truth', 'verdict']).risk.agg(['size', 'mean']).round(1))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
rs.boxplot(column='risk', by='truth', ax=axs[0]); axs[0].set_title('risk score by true label'); axs[0].set_xlabel(''); plt.suptitle('')
pd.crosstab(rs.truth, rs.verdict).plot.bar(stacked=True, ax=axs[1], rot=30); axs[1].set_title('verdict: known / suspicious-unknown / benign'); plt.tight_layout(); plt.show()
hid = rs[rs.truth == info['hidden']]
print(f"hidden-family flows: {(hid.verdict != 'benign').mean():.0%} raised (known or suspicious-unknown); mean risk {hid.risk.mean():.0f} vs benign {rs[rs.truth == 'benign'].risk.mean():.0f}")"""),
("code", """# Layer 2 explanation: the features with the largest reconstruction error, by true label
top = pd.concat([rs[c] for c in ('top1', 'top2', 'top3')]).to_frame('feature').join(pd.concat([rs.truth] * 3).rename('truth'))
display(top.groupby('truth').feature.agg(lambda s: ', '.join(s.value_counts().index[:5])).to_frame('most frequent top-3 error features'))
display(rs[rs.truth == info['hidden']][['risk', 'verdict', 'top_features']].head(6))
shap = C.RES / 'shap_layer1.csv'
if shap.exists():
    sv = pd.read_csv(shap).drop(columns='row'); m = sv.abs().mean().sort_values(ascending=False).head(12)
    m[::-1].plot.barh(figsize=(7, 3.4)); plt.title('Layer 1: mean |SHAP| for P(benign)'); plt.tight_layout(); plt.show()
else:
    print('SHAP file not found')"""),
("md", "## Scorecard: the seven experiments against the proposal"),
("code", """sc = R.scorecard(); sc.to_csv(C.RES / 'scorecard.csv', index=False)
pd.set_option('display.max_colwidth', 200)
display(sc.style.set_properties(**{'text-align': 'left'}).hide(axis='index'))
print(sc.result.value_counts().to_dict())
print('Success levels are our targets, not results. A MISSED or PARTLY row is a finding, and is reported as one.')"""),
("md", """## The demo
```powershell
streamlit run app/dashboard.py
```
Three-minute walkthrough from the proposal: **Hit** (replay a hidden attack at organisation A; see which members notice and which stay blind) -> **Share** (the analyst confirms, the update is shared, the same flows are replayed) -> **Spy** (compare the real flow with the rebuilt one, privacy noise off then on) -> **Betray** (turn one member malicious, show the damage, switch on robust averaging, show the recovery). The dashboard replays saved held-out test flows; it is **not** a live packet capture."""),
("code", """print(rp.groupby(['hidden', 'org', 'phase']).size().unstack().head(12))
print('files for the dashboard:', sorted(p.name for p in C.RES.glob('*.csv') if p.name in {'replay.csv', 'exp7_orgs.csv', 'exp7_summary.csv', 'risk_samples.csv', 'scorecard.csv'}))"""),
]


def build(out="notebooks"):
    Path(out).mkdir(exist_ok=True)
    if any(p for p in Path(out).glob("0[1-5]_*.ipynb")) and "--force" not in sys.argv:
        sys.exit("notebooks 01-05 already exist and are newer than the texts in this script: they were edited and run by hand afterwards.\n"
                 "Nothing was written. Use --force only if you want to throw those versions away.")
    for old in Path(out).glob("0[1-5]_*.ipynb"):                      # notebooks 06-14 are written by other scripts
        old.unlink()
    for name, cells in NB.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [(nbf.v4.new_markdown_cell if k == "md" else nbf.v4.new_code_cell)(v) for k, v in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, f"{out}/{name}.ipynb")
    print(len(NB), "notebooks written")


if __name__ == "__main__":
    build()
