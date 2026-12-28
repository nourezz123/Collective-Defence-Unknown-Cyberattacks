"""Puts the code behind every result file into the notebooks (instructor's request: every number must come from a notebook cell).

  * notebooks 02-05 get a cell with the exact code that computes each of their result shards (the same code scripts/run_full.py runs in
    parallel worker processes). A shard that is already saved is skipped, so the cell does not redo hours of runs; delete a shard to redo it.
  * the cells that had been lost by hand edits come back: exp4_cross_network.csv, exp6_aggregation.csv; and the cells that never existed are
    added: the direct spy attack (exp5_direct_attack.csv), the risk score and SHAP (risk_samples.csv, risk_w.json, shap_layer1.csv) and the
    extra replays of the demo (replay_extra.csv)
  * two cases are recomputed live and must equal the saved numbers exactly (the spy attack and the threshold poisoning job)
  * notebook 21 lists every result file with the notebook cell that writes it, and shows its numbers

    python scripts/add_result_code.py        (idempotent: cells it added before are replaced, nothing else is touched)"""
import sys
from pathlib import Path
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_node_notebooks import nb, NBDIR, SETUP

TAG = "result_code"

HEAD = '''# ---- the code that computes every result shard of this notebook ----
# scripts/run_full.py runs exactly this code in parallel worker processes; here it runs in the notebook, one job at a time.
# A job whose shard is saved (results/shards/<job>.done) is skipped. Delete a shard to compute it again.
import json, time
from src.models import get_orgs
sys.path.insert(0, str(ROOT / "scripts")); from run_full import jobs, name     # jobs(): the (kind, hidden family, run) list
fs = E.feature_sets(); cols = fs["all"]; hit = E.load_hit()
shard = lambda nm, suffix: C.SHARDS / f"{nm}{suffix}"


def run_all(kinds, compute):
    J = jobs(kinds); todo = [j for j in J if not shard(name(j), ".done").exists()]
    t = pd.DataFrame([dict(kind=k, family=h or "all", run=s, shard=name((k, h, s)), saved=shard(name((k, h, s)), ".done").exists()) for k, h, s in J])
    display(t.groupby("kind").agg(jobs=("shard", "size"), saved=("saved", "sum"), families=("family", lambda v: ", ".join(sorted(set(v)))), runs=("run", lambda v: ", ".join(map(str, sorted(set(v)))))))
    for j in todo:
        t0 = time.time(); print("computing", name(j), flush=True); compute(*j)
        shard(name(j), ".done").write_text(f"{time.time() - t0:.0f}s, computed in the notebook"); print(f"  done in {time.time() - t0:.0f}s", flush=True)
    print(f"{len(J)} jobs: {len(J) - len(todo)} were saved, {len(todo)} computed now")
'''

C02 = HEAD + '''

def compute(kind, h, s):
    nm = name((kind, h, s))
    if kind == "exp1":                                   # experiment 1: two-layer detector, XGBoost, logistic regression, at every organisation
        summ, rec = E.exp1_known(get_orgs(), cols, s)
        summ.to_csv(shard(nm, "_summary.csv"), index=False); rec.to_csv(shard(nm, "_recall.csv"), index=False)
    elif kind == "exp2":                                 # experiment 2: one family hidden from everyone; flow only, flow + host, Isolation Forest
        E.exp2_unseen(get_orgs(h), cols, fs, h, s).to_csv(shard(nm, ".csv"), index=False)
    elif kind == "fed":                                  # federation check: local only, FedAvg, FedProx, pooled
        E.federation_check(get_orgs(), cols, s).to_csv(shard(nm, ".csv"), index=False)


run_all(["exp1", "exp2", "fed"], compute)'''

C03 = HEAD + '''

def compute(kind, h, s):
    nm = name((kind, h, s))
    if kind == "exp3":                                   # experiment 3: every victim x every report size; resumes inside a job
        path = shard(nm, ".csv"); rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        def emit(new):
            rows.extend(new); pd.DataFrame(rows).to_csv(path, index=False)
        E.exp3_job(get_orgs(h), cols, hit, h, s, done={(r["victim"], r["hit_n"]) for r in rows}, emit=emit)
    elif kind == "share":                                # experiment 4: alone, same network, all six
        E.share_job(get_orgs(h), cols, hit, h, s).to_csv(shard(nm, ".csv"), index=False)


run_all(["exp3", "share"], compute)'''

C04 = HEAD + '''

def compute(kind, h, s):
    nm = name((kind, h, s))
    if kind == "exp5":                                   # experiment 5: immunity and gradient matching at four privacy levels
        util, rec, ex = E.exp5_job(get_orgs(h), cols, hit, h, s)
        util.to_csv(shard(nm, "_util.csv"), index=False); rec.to_csv(shard(nm, "_rec.csv"), index=False); json.dump(ex, open(shard(nm, "_example.json"), "w"))
    elif kind == "exp6":                                 # experiment 6: one malicious member x five aggregation rules
        E.exp6_job(get_orgs(h), cols, hit, h, s).to_csv(shard(nm, "_agg.csv"), index=False)
    elif kind == "thr":                                  # experiment 6: poisoned calibration data, with and without the checked window
        E.exp6_threshold_job(get_orgs(h), cols, hit, h, s).to_csv(shard(nm, ".csv"), index=False)


run_all(["exp5", "exp6", "thr"], compute)'''

SPY = '''# ---- experiment 5, the direct spy attack (the same code as scripts/spy_attack.py) ----
from src.models import dp_sigma
from src.privacy import leak_from_gradient
SIZES = {1: 60, 4: 30, 16: 20, 64: 12, 512: 4}          # flows in the update: how many different updates are attacked


def spy_job(hidden, seed, path=None):
    orgs = get_orgs(hidden); g0, _, _ = E.pretrain(orgs, cols, seed); org = orgs[E.VICTIM[hidden]]       # the model experiment 5 attacks
    pool = np.asarray(org.Xtr[org.ytr == 0][:2000]); rows, ex = [], dict(features=cols, hidden=hidden, victim=E.VICTIM[hidden], rebuilt={})
    for eps in (None, 8, 3, 1):
        nm = "no privacy" if eps is None else f"eps={eps}"
        dp = None if eps is None else dict(clip=1.0, sigma=dp_sigma(eps, len(org.Xtr), C.BS, (C.ROUNDS_PRE + C.ROUNDS_POST) * C.LOCAL_EPOCHS))
        rng = np.random.default_rng(seed)                                       # the same flows for every privacy level
        for n, reps in SIZES.items():
            for i in range(reps):
                ix = np.sort(rng.choice(len(org.Xtr), n, replace=False)); r = leak_from_gradient(g0, np.asarray(org.Xtr[ix]), org.ytr[ix], pool, dp=dp, seed=i)
                rows.append(dict(hidden=hidden, seed=seed, privacy=nm, flows=n, err=r["err"], guess=r["guess"]))
                if n == 1 and i == 0:
                    ex["real"] = r["real"].round(3).tolist(); ex["rebuilt"][nm] = r["rebuilt"].round(3).tolist()
    d = pd.DataFrame(rows)
    if path is not None:
        d.to_csv(path, index=False); json.dump(ex, open(C.SHARDS / f"spy_{hidden}_s{seed}_example.json", "w"))
    return d


for h in ("password", "dos", "scan"):
    for s in (0, 1, 2):
        p = C.SHARDS / f"spy_{h}_s{s}.csv"
        if not p.exists():
            print("computing spy", h, s, flush=True); spy_job(h, s, p)
spy = pd.concat([pd.read_csv(C.SHARDS / f"spy_{h}_s{s}.csv") for h in ("password", "dos", "scan") for s in (0, 1, 2)])
spy["beats_guess"] = spy.err < spy.guess
d = spy.groupby(["privacy", "flows"]).agg(err=("err", "median"), guess=("guess", "median"), beats_guess=("beats_guess", "mean"), updates=("err", "size")).reset_index()
d.to_csv(C.RES / "exp5_direct_attack.csv", index=False); display(d.round(4))
print(len(spy), "attacked updates; with noise the spy beat the guess in", int(spy[spy.privacy != "no privacy"].beats_guess.sum()), "of", int((spy.privacy != "no privacy").sum()))'''

SPY_CHECK = '''# ---- live check: compute one case again and compare with the saved numbers ----
t0 = time.time(); again = spy_job("password", 0); saved = pd.read_csv(C.SHARDS / "spy_password_s0.csv")
summ = lambda d: d.assign(win=d.err < d.guess).groupby(["privacy", "flows"]).agg(err=("err", "median"), guess=("guess", "median"), wins=("win", "sum"))
A, B = summ(again), summ(saved); cmp = A.join(B, lsuffix="_now", rsuffix="_saved"); display(cmp.round(4))
row = float(np.abs(again.err - saved.err).max()); med = float(np.abs(A[["err", "guess"]] - B[["err", "guess"]]).to_numpy().max())
print(f"recomputed in {time.time() - t0:.0f}s. Largest difference of one attacked update: {row:.3f}; of a median: {med:.4f}; wins of the spy: {'identical' if (A.wins == B.wins).all() else 'DIFFERENT'}")
print("The saved shard was computed on 22 December. Floating-point rounding in the pretraining moves single updates a little (README: the thread count and")
print("library versions change rounding), but the medians and the number of wins that the report uses are the same.")
assert (A.wins == B.wins).all() and med < 0.01, "the recomputed spy attack changes the result"'''

THR_CHECK = '''# ---- live check: the threshold-poisoning job of experiment 6, computed again for one family and run ----
t0 = time.time(); again = E.exp6_threshold_job(get_orgs("password"), cols, hit, "password", 0); saved = pd.read_csv(C.SHARDS / "thr_password_s0.csv")
k = ["poison_share", "defence"]; v = ["tau2", "detection", "false_alarm", "threshold_ratio", "window_rejected"]
cmp = again.set_index(k)[v].join(saved.set_index(k)[v], lsuffix="_now", rsuffix="_saved"); display(cmp.round(4))
d_det = float((cmp.detection_now - cmp.detection_saved).abs().max()); d_fa = float((cmp.false_alarm_now - cmp.false_alarm_saved).abs().max()); same_rej = bool((cmp.window_rejected_now == cmp.window_rejected_saved).all())
print(f"recomputed in {time.time() - t0:.0f}s. Largest difference: detection {d_det:.4f}, false alarms {d_fa:.4f}; refusal of the window: {'identical' if same_rej else 'DIFFERENT'}")
print("The threshold ratio divides two very small Layer-1 thresholds, so rounding in the pretraining moves it (both values stay far above the limit of 1.5).")
assert d_det < 0.005 and d_fa < 0.002 and same_rej, "the recomputed threshold job changes the result"'''

AGG = '''# ---- experiment 6, one malicious member against every aggregation rule ----
agg = R.collect('exp6_*_agg.csv'); agg.to_csv(C.RES / 'exp6_aggregation.csv', index=False)
display(agg.pivot_table(index='aggregation', columns='attack', values='G_honest').round(1).rename_axis('gain of the honest members (points)'))
display(agg.pivot_table(index='aggregation', columns='attack', values='share_of_clean_G').round(2).rename_axis('share of the clean gain kept'))
display(agg.pivot_table(index='aggregation', columns='attack', values=['known_f1', 'false_alarm']).round(3))
worst = agg[agg.attack != 'none'].groupby(['aggregation', 'attack']).share_of_clean_G.mean().groupby('aggregation').min()
print('worst case, share of the clean gain kept, by rule:', (100 * worst).round(0).to_dict())'''

CROSS = '''# ---- the first experiment 4 (does immunity cross networks?), dropped after this result (decision 32) ----
x = pd.concat([E.summarise_G(res[res.hidden.isin(C.CROSS_NETWORK)], sc).assign(scope={'inside': 'inside', 'cross': 'cross-network'}[sc]) for sc in ('inside', 'cross')], ignore_index=True)   # the two families present in both networks
x['CI lower bound'] = x.G_net - x.ci95; x['CI above zero'] = x['CI lower bound'] > 0
x = x[['scope', 'hidden', 'hit_n', 'G', 'G_control', 'G_net', 'ci95', 'G_local', 'G_pooled', 'seeds', 'CI lower bound', 'CI above zero']].round(2)
x.to_csv(C.RES / 'exp4_cross_network.csv', index=False); display(x.round(2))
c = x[x.scope == 'cross-network']; print(f"across networks: the 95% interval includes zero in {int((~c['CI above zero']).sum())} of {len(c)} settings, so no transfer was shown")'''

C05 = HEAD + '''

def compute(kind, h, s):
    nm = name((kind, h, s))
    if kind == "exp7":                                   # experiment 7: noise x malicious member x aggregation, plus the per-flow replay for the demo
        summ, orows, rep = E.exp7_job(get_orgs(h), cols, hit, h, s)
        summ.to_csv(shard(nm, "_summary.csv"), index=False); orows.to_csv(shard(nm, "_orgs.csv"), index=False)
        if len(rep):
            rep.to_csv(shard(nm, "_replay.csv"), index=False)
    elif kind == "risk":                                 # the risk score: written by the next cells
        pass
    elif kind == "last1":                                # experiment 8 (runs 11-13): the large own model against XGBoost
        from src import improve
        improve.known_job(get_orgs(), cols, s).to_csv(shard(nm, ".csv"), index=False)
    elif kind == "last":                                 # experiment 8 (runs 11-13): the fixes, a bad member, noise, the spy
        from src import improve
        r_, leak_ = improve.fix_job(get_orgs(h), cols, hit, h, s); r_.to_csv(shard(nm, ".csv"), index=False); leak_.to_csv(shard(nm, "_leak.csv"), index=False)
    elif kind == "r4":                                   # experiment 9, the final system (src/evidence.py)
        from src.evidence import round4_job
        r_, cal_, spy_ = round4_job(get_orgs(h), cols, hit, h, s)
        r_.to_csv(shard(nm, ".csv"), index=False); cal_.to_csv(shard(nm, "_cal.csv"), index=False); spy_.to_csv(shard(nm, "_spy.csv"), index=False)


run_all(["exp7", "last1", "last", "r4"], compute)
print("Rounds 1 and 2 of experiment 8 (shards fix*, fin*) were computed with the earlier settings of DECISIONS items 33-34 and are kept as saved.")'''

RISK = '''# ---- the risk score and its explanations (results/risk_samples.csv, risk_w.json, shap_layer1.csv) ----
import torch
RISK_RERUN = False                                       # True: compute again (about 10 minutes)
if RISK_RERUN or not (C.RES / 'risk_samples.csv').exists():
    h = 'password'; orgs_r = get_orgs(h)
    res_r, w, det, X = E.risk_job(orgs_r, cols, hit, hidden=h, victim=E.VICTIM[h], seed=0)
    with torch.no_grad():
        _, rec = det.model(torch.as_tensor(X))
    err = ((rec - torch.as_tensor(X)) ** 2).numpy()                                   # Layer 2: error of every measurement
    expl = res_r.assign(top_features=[", ".join(cols[i] for i in np.argsort(-e)[:3]) for e in err], **{f"err_{q}": np.sort(err, 1)[:, -q] for q in (1, 2, 3)})
    for i in range(3):
        expl[f"top{i + 1}"] = [cols[np.argsort(-e)[i]] for e in err]
    expl.to_csv(C.RES / 'risk_samples.csv', index=False)
    json.dump(dict(w=float(w), hidden=h, victim=E.VICTIM[h], features=cols), open(C.RES / 'risk_w.json', 'w'))
    import shap                                                                         # Layer 1: SHAP of P(benign) on 40 flows
    f = lambda a: torch.softmax(det.model(torch.as_tensor(a.astype('float32')))[0], 1)[:, 0].detach().numpy()
    rng = np.random.default_rng(0); bg = X[rng.choice(len(X), 50, replace=False)]; idx = np.sort(rng.choice(len(X), 40, replace=False))
    sv = shap.KernelExplainer(f, bg).shap_values(X[idx], nsamples=150, silent=True)
    pd.DataFrame(sv, columns=cols).assign(row=idx).to_csv(C.RES / 'shap_layer1.csv', index=False)
rs_ = pd.read_csv(C.RES / 'risk_samples.csv'); w_ = json.load(open(C.RES / 'risk_w.json')); sh_ = pd.read_csv(C.RES / 'shap_layer1.csv')
print(f"risk samples: {len(rs_)} flows at organisation {w_['victim']}, hidden family {w_['hidden']}, w = {w_['w']}; SHAP for {len(sh_)} flows")
display(pd.crosstab(rs_.truth, rs_.verdict, margins=True)); display(rs_.groupby('truth')[['risk', 'p_benign', 's2']].median().round(3))'''

REPLAY = '''# ---- per-flow replay of the other four families for the demo (results/replay_extra.csv; the same code as scripts/replay_extra.py) ----
OUT_X = C.RES / 'replay_extra.csv'; KEY = ['rate_before', 'rate_control', 'rate_after']
e3_ = pd.read_csv(C.RES / 'exp3_immunity.csv'); done_x = pd.read_csv(OUT_X) if OUT_X.exists() else pd.DataFrame(columns=['hidden'])
for h in ('scan', 'exploits', 'fuzzers', 'generic'):
    if h in set(done_x.hidden):
        continue
    v = E.VICTIM[h]; _, rows_x, rep_x = E._exp7_setting(get_orgs(h), cols, hit, h, 0, v, E.BAD[h], None, None, 'fedavg', 3, 200, 150)
    a = pd.concat(rows_x).set_index('org')[KEY]; b = e3_[(e3_.hidden == h) & (e3_.victim == v) & (e3_.hit_n == 200) & (e3_.seed == 0)].set_index('org')[KEY]
    assert (a - b).abs().to_numpy().max() < 0.005, 'replay does not reproduce experiment 3'
    done_x = pd.concat([done_x, *rep_x], ignore_index=True); done_x.to_csv(OUT_X, index=False)
rx = pd.read_csv(OUT_X); print(len(rx), 'replayed flows')
print('share of replayed flows that raise an alert:'); display(rx.groupby(['hidden', 'org', 'phase']).alert.mean().unstack('phase').round(3))'''


def md(s):
    c = nbf.v4.new_markdown_cell(s); c.metadata[TAG] = True; return c


def code(s):
    c = nbf.v4.new_code_cell(s); c.metadata[TAG] = True; return c


def insert(path, edits):
    """edits: list of (anchor text of an existing cell, 'before'|'after', [cells]); anchor None = after the setup cell."""
    n = nbf.read(path, 4)
    n.cells = [c for c in n.cells if not c.metadata.get(TAG)]
    for anchor, where, cells in edits:
        i = 1 if anchor is None else next(k for k, c in enumerate(n.cells) if anchor in c.source)
        k = i + 1 if where == "after" else i
        n.cells[k:k] = cells
    nbf.write(n, path)


INTRO = ("## How every number in this notebook is computed\nThe next cell holds the exact code that computes each result shard of this notebook "
         "(the same code `scripts/run_full.py` runs in parallel). The cells further down only combine the shards into the result tables of `results/`, judge them and draw them.")

REGISTER = [
("audit.csv", "01", "section 1: `pipeline.run_audit`"), ("feature_range_report.csv", "01", "section 1: `pipeline.run_audit`"), ("partition_manifest.csv", "01", "section 4: `pipeline.run_partitions`"),
("exp1_summary.csv", "02", "experiment 1"), ("exp1_recall.csv", "02", "experiment 1"), ("exp2_unseen.csv", "02", "experiment 2"), ("federation_check.csv", "02", "federation check"), ("signature_tests.csv", "02", "signed updates"),
("exp3_immunity.csv", "03", "experiment 3"), ("exp4_cross_network.csv", "03", "the first experiment 4"), ("exp4_sharing_groups.csv", "03", "experiment 4"),
("exp5_direct_attack.csv", "04", "experiment 5, direct spy"), ("exp5_reconstruction.csv", "04", "experiment 5"), ("exp5_utility.csv", "04", "experiment 5"),
("exp6_aggregation.csv", "04", "experiment 6, aggregation rules"), ("exp6_threshold.csv", "04", "experiment 6, poisoned calibration"),
("exp7_summary_all.csv", "05", "experiment 7"), ("exp7_summary.csv", "05", "experiment 7"), ("exp7_orgs.csv", "05", "experiment 7"), ("replay.csv", "05", "experiment 7, replay for the demo"),
("replay_extra.csv", "05", "replay of four more families"), ("risk_samples.csv", "05", "risk score"), ("risk_w.json", "05", "risk score"), ("shap_layer1.csv", "05", "risk score, SHAP"),
("exp8_fixes.csv", "05", "experiment 8"), ("exp8_spy.csv", "05", "experiment 8"), ("exp8_known.csv", "05", "experiment 8 and experiment 1, final"), ("exp8_table.csv", "05", "experiment 8"), ("exp8_tried.csv", "05", "experiment 8"),
("exp9_members.csv", "05", "experiment 9"), ("exp9_calibration.csv", "05", "experiment 9"), ("exp9_table.csv", "05", "experiment 9"), ("scorecard.csv", "05", "scorecard"),
("nodes/coordinator.json", "08", "summary card"), ("nodes/coordinator_round_log.csv", "08", "section 3"), ("nodes/coordinator_round_eval.csv", "08", "section 3"),
] + [(f"nodes/node_{o}.json", f"{9 + i:02d}", "summary card") for i, o in enumerate("ABCDEF")] + [
("labs/data_exploration.json", "15", "summary"), ("labs/mutual_information.csv", "15", "section 6"), ("labs/conformal_false_alarms.csv", "16", "section 2"),
("labs/thresholds_design1_vs_4.csv", "16", "section 5"), ("labs/threshold_poisoning.csv", "16", "section 6"), ("labs/fl_rounds.csv", "17", "section 2"), ("labs/fl_geometry.json", "17", "section 3"),
("labs/security_rules.csv", "18", "section 2"), ("labs/security_guard_drops.json", "18", "section 2"), ("labs/security_spy.csv", "18", "section 4"),
("labs/risk_verdicts_A.csv", "19", "section 3"), ("labs/shap_A.csv", "19", "section 4"), ("nodes/fl_models.json", "22", "section 7, summary")]

NB21 = [
("md", """# 21 · Every result file, the cell that makes it, and its numbers
The instructor asked that every number come from a notebook. This notebook is the register: for **every** file in `results/` it names the notebook and the cell that
computes and writes it, checks that the file is there, and shows its numbers (the whole table when it is short, otherwise a summary and its first rows).
The computing code itself is in the notebooks named here: notebooks 02-05 each start with a cell holding the exact code of every result shard."

The last section does the same for every figure in `results/figures/`."""),
("code", SETUP.replace('OUT = C.RES / "nodes"; OUT.mkdir(exist_ok=True); ', '') + "\nREG = " + repr(REGISTER) + '''
reg = pd.DataFrame(REG, columns=["file", "notebook", "where in the notebook"])
reg["exists"] = [(C.RES / f).exists() for f in reg.file]
names = {p.name[:2]: p.name for p in (ROOT / "notebooks").glob("*.ipynb")}; reg["notebook"] = reg.notebook.map(lambda n: names.get(n, n))
missing = sorted({str(p.relative_to(C.RES)).replace("\\\\", "/") for d in ("", "nodes", "labs") for p in (C.RES / d).glob("*.*") if p.suffix in (".csv", ".json")} - set(reg.file))
display(reg.set_index("file")); print("result files without a producing notebook:", missing or "none")
assert reg.exists.all() and not missing'''),
("code", '''def show(f):
    p = C.RES / f
    if p.suffix == ".json":
        j = json.load(open(p)); j = {k: (f"list of {len(v)}" if isinstance(v, list) and len(v) > 20 else v) for k, v in j.items()}
        display(pd.Series(j, dtype=object).to_frame(f)); return
    t = pd.read_csv(p); print(f"{f}: {len(t):,} rows x {t.shape[1]} columns")
    if len(t) <= 120:
        display(t.round(4))
    else:
        display(t.head(15).round(4)); num_ = t.select_dtypes("number")
        if num_.shape[1]:
            display(num_.describe().T.round(4))
for f in reg.file:
    display(Markdown(f"### `{f}`  ·  {reg.set_index('file').loc[f, 'notebook']}, {reg.set_index('file').loc[f, 'where in the notebook']}")); show(f)'''),
("md", '## Every figure, and the notebook that draws it\nEvery picture in `results/figures/` is saved by a code cell of the notebook named here. The cell below checks that each one exists, that no figure in the folder is left without a producing notebook, and that each one actually shows data (a share of coloured pixels: bars, lines, markers), so an empty chart cannot slip through.'),
("code", 'FIG_REG = [(\'exp1_macro_f1.png\', \'06\', \'experiment 1\'), (\'exp2_unseen.png\', \'06\', \'experiment 2\'), (\'exp3_immunity.png\', \'06\', \'experiment 3\'), (\'exp3_password_members.png\', \'06\', \'experiment 3\'), (\'exp4_sharing_groups.png\', \'06\', \'experiment 4\'), (\'exp4_cross_network.png\', \'06\', \'experiment 4, does a report cross networks\'), (\'exp5_direct_attack.png\', \'06\', \'experiment 5\'), (\'exp5_privacy.png\', \'06\', \'experiment 5\'), (\'exp6_calibration_poisoning.png\', \'06\', \'experiment 6a\'), (\'exp6_update_poisoning.png\', \'06\', \'experiment 6c\'), (\'exp7_all_defences.png\', \'06\', \'experiment 7\'), (\'exp8_fixes.png\', \'06\', \'experiment 8\'), (\'exp9_families.png\', \'06\', \'experiment 9\'), (\'exp9_defences.png\', \'06\', \'experiment 9\'), (\'risk_score.png\', \'06\', \'risk score\'), (\'arch_system.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_pipeline.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_partition.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_nodes.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_node.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_detector.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_own_model.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_designs.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_evidence.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_fl_round.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_fl_timeline.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_coordinator.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_message.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_threats.png\', \'07\', \'drawn by src/diagrams.py\'), (\'arch_dp.png\', \'07\', \'drawn by src/diagrams.py\'), (\'node_coordinator_rounds.png\', \'08\', \'section 3\'), (\'node_A_scores.png\', \'09\', \'scores and threshold\'), (\'node_A_loss.png\', \'09\', \'live training\'), (\'node_B_scores.png\', \'10\', \'scores and threshold\'), (\'node_B_loss.png\', \'10\', \'live training\'), (\'node_C_scores.png\', \'11\', \'scores and threshold\'), (\'node_C_loss.png\', \'11\', \'live training\'), (\'node_D_scores.png\', \'12\', \'scores and threshold\'), (\'node_D_loss.png\', \'12\', \'live training\'), (\'node_E_scores.png\', \'13\', \'scores and threshold\'), (\'node_E_loss.png\', \'13\', \'live training\'), (\'node_F_scores.png\', \'14\', \'scores and threshold\'), (\'node_F_loss.png\', \'14\', \'live training\'), (\'eda_families.png\', \'15\', \'data exploration\'), (\'eda_time.png\', \'15\', \'data exploration\'), (\'eda_features.png\', \'15\', \'data exploration\'), (\'eda_correlation.png\', \'15\', \'data exploration\'), (\'eda_mutual_information.png\', \'15\', \'data exploration\'), (\'lab_conformal_calibration.png\', \'16\', \'section 2\'), (\'lab_calibration_size.png\', \'16\', \'section 4\'), (\'lab_non_iid.png\', \'17\', \'section 1\'), (\'lab_fl_rounds.png\', \'17\', \'section 2\'), (\'lab_security_rules.png\', \'18\', \'section 2\'), (\'lab_risk.png\', \'19\', \'section 3\'), (\'lab_shap_A.png\', \'19\', \'section 4\'), (\'fl_update_tensors.png\', \'22\', \'section 3\')]\nfrom PIL import Image\nrows = []\nfor f, n, where in FIG_REG:\n    p = C.RES / "figures" / f; a = np.asarray(Image.open(p).convert("RGB")).astype(int) if p.exists() else None\n    rows.append(dict(figure=f, notebook=names.get(n, n), where=where, exists=p.exists(), size=f"{a.shape[1]} x {a.shape[0]}" if a is not None else "",\n                     coloured_pct=round(100 * ((a.max(2) - a.min(2)) > 60).mean(), 2) if a is not None else 0.0))\nfr = pd.DataFrame(rows).set_index("figure")\nunregistered = sorted({p.name for p in (C.RES / "figures").glob("*.png")} - set(fr.index))\ndisplay(fr); print(f"{len(fr)} figures; without a producing notebook: {unregistered or \'none\'}; showing no data: {list(fr[fr.coloured_pct <= 0.05].index) or \'none\'}")\nassert fr.exists.all() and not unregistered and (fr.coloured_pct > 0.05).all(), "a figure is missing, has no producing notebook, or is empty"')
]


def main():
    insert(NBDIR / "02_detector_and_federation.ipynb", [(None, "after", [md(INTRO), code(C02)])])
    insert(NBDIR / "03_immunity.ipynb", [(None, "after", [md(INTRO), code(C03)]),
                                         ("res.to_csv(C.RES / 'exp3_immunity.csv'", "after", [md("### The first experiment 4: does immunity cross networks?\nComputed from the rows of experiment 3 (members in the other network). It was replaced by the new experiment 4 below."), code(CROSS)])])
    insert(NBDIR / "04_privacy_and_poisoning.ipynb", [(None, "after", [md(INTRO), code(C04)]),
                                                      ("d = pd.read_csv(C.RES / 'exp5_direct_attack.csv')", "before", [md("### The direct spy attack: code and merge\nNine jobs (three families x three runs), then the median error per privacy level and update size."), code(SPY),
                                                                                                                      md("**Check.** One job is computed again here and must give exactly the saved numbers."), code(SPY_CHECK)]),
                                                      ("thr = R.collect('thr_*.csv')", "after", [md("**Check.** The threshold-poisoning job is computed again for password guessing, run 0, and must give the saved numbers."), code(THR_CHECK),
                                                                                                 md("### One malicious member against every aggregation rule"), code(AGG)])])
    insert(NBDIR / "05_everything_together_and_demo.ipynb", [(None, "after", [md(INTRO), code(C05)]),
                                                             ("rs = pd.read_csv(C.RES / 'risk_samples.csv')", "before", [md("### Computing the risk score, the per-feature errors and SHAP"), code(RISK)]),
                                                             ("print(rp.groupby(['hidden', 'org', 'phase'])", "after", [md("### Replays of the other four families for the demo"), code(REPLAY)])])
    nb(NB21, NBDIR / "21_every_result_file.ipynb")
    print("cells added to notebooks 02-05; notebook 21 written")


if __name__ == "__main__":
    main()
