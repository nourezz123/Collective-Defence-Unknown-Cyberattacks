"""Writes notebook 22: federated learning, model by model.

    22_federated_learning_every_model   every model of the system by name, which of them federated learning trains and which never leave a node,
                                        the exact contents of a federated update tensor by tensor, one live round of network 1 member by member,
                                        every federated setting used in experiments 1 to 9, and what each node keeps to itself

    python scripts/build_fl_notebook.py [--run]

It describes and demonstrates; no saved experiment result changes. Its summary goes to results/nodes/fl_models.json, which the report reads."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_node_notebooks import SETUP, nb, run, NBDIR

FLM = [
("md", """# 22 · Federated learning, model by model
Which models does federated learning train, which ones never leave an organisation, and what exactly travels between a member and the coordinator?
Everything below is counted from the code in `src/` or measured live on the six organisations' data. The summary is saved to
`results/nodes/fl_models.json`, and report section 04 (federated learning) is built from it.

1. Every model in the system, by name, and whether it is federated
2. The shared model, tensor by tensor: the exact contents of one update
3. One live federated round in network 1 (A, B, C), member by member
4. What FedAvg does with the three updates, checked by hand
5. Every federated setting in experiments 1 to 9
6. What each node keeps to itself, and how big it is
7. Summary"""),
("code", SETUP + '''
from src.models import Detector, Scaler, get_orgs, local_train, K
from src.federated import make_keys, Coordinator, update_bytes, aggregate
from src.improve import NOISE_OLD, NOISE_NEW, Guard
from src.experiments import EPOCHS_LOCAL
cols = json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"]; d = len(cols)
flow = json.load(open(C.PROC / "features.json"))["flow"]
orgs = get_orgs()
print(f"{d} model inputs ({len(flow)} flow, {d - len(flow)} host), {K} classes:", ", ".join(C.CLASSES))
S = {}'''),
("md", """## 1 · Every model in the system, and whether it is federated
*Federated* means: trained by several members together, each on its own rows, with only the change of the weights sent to the coordinator.
Only **one model is federated: the shared two-head model** (`src/models.py`, class `Detector`). Its variants differ only in *how* it is trained
(FedAvg, FedProx, DP-SGD, robust aggregation, the update tests). Every other model is trained by one member on its own data and never leaves it."""),
("code", '''torch.manual_seed(0)
count = lambda m: sum(p.numel() for p in m.parameters())
det = Detector(d)
own_large = nn.Sequential(nn.Linear(2 * d, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, K))   # the layers of improve.OwnModel
n_shared, n_clf, n_ae, n_own = count(det), count(det.clf), count(det.ae), count(own_large)
models = [
 dict(n=1, model="Shared two-head model", code="src/models.py · Detector", what=f"Layer 1: MLP classifier {d}-64-32-{K} (supervised); Layer 2: autoencoder {d}-32-8-32-{d} (one-class, benign rows only)",
      params=n_shared, federated="yes: FedAvg over the members of a group, one local pass per round", leaves="its update Δ, signed", used="every experiment; designs 1 to 4"),
 dict(n=2, model="Shared model with DP-SGD", code="src/models.py · local_train(dp=...) (Opacus); src/improve.py · dp_train", what="the same network; every flow's gradient is clipped and Gaussian noise is added",
      params=n_shared, federated="yes, with noise", leaves="its noised update Δ, signed", used="experiments 5 and 7 (first setting), 8 and 9 (final setting)"),
 dict(n=3, model="Shared model with FedProx", code="src/models.py · local_train(mu=0.01)", what="the same network; the local loss adds μ/2·‖w − g‖² to stay near the global model",
      params=n_shared, federated="yes", leaves="its update Δ, signed", used="federation check"),
 dict(n=4, model="Shared model with robust aggregation", code="src/federated.py · aggregate(method=...)", what="the same network; the coordinator combines the updates by clipping, coordinate median or Multi-Krum instead of FedAvg",
      params=n_shared, federated="yes", leaves="its update Δ, signed", used="experiments 6 and 7"),
 dict(n=5, model="Shared model behind the update tests", code="src/improve.py · train_group(guard=True), Guard", what="the same network; the coordinator drops an update that is too large or that makes the others' normal flows look like attacks",
      params=n_shared, federated="yes", leaves="its update Δ, signed", used="experiments 8 and 9 (final system)"),
 dict(n=6, model="Average of the last three released models", code="src/improve.py · train_group (NOISE_NEW['last'] = 3); src/evidence.py · parts", what="the mean of the shared models of rounds 8, 9 and 10, which every member has already received",
      params=n_shared, federated="built from federated models; no extra training", leaves="nothing", used="design 4 (final detector), final privacy setting"),
 dict(n=7, model="Fine-tuned member copy", code="src/models.py · finalize", what="the shared model after one more local pass at the member", params=n_shared, federated="no: local after federation", leaves="nothing", used="federation check"),
 dict(n=8, model="Own two-head model (alone)", code="src/models.py · Detector + local_train", what="the same network trained by one member alone (8 passes in experiments 1-2, 10 elsewhere)", params=n_shared, federated="no: the 'alone' / 'local only' baseline", leaves="nothing", used="experiments 2, 4, 8, 9, federation check; design 4 ('own 1', 'own 2')"),
 dict(n=9, model="Pooled model", code="src/experiments.py · federation_check", what="the same network trained on all six members' rows put together", params=n_shared, federated="no: an upper limit that breaks privacy, measured only for comparison", leaves="(all raw data, in the lab only)", used="federation check, experiment 3 at 200 flows"),
 dict(n=10, model="Own large model", code="src/improve.py · OwnModel", what=f"MLP {2 * d}-256-128-{K} on {d} scaled inputs plus their {d} ranks (quantile transform of the member's own data)", params=n_own, federated="no", leaves="nothing", used="designs 3 and 4: names the family of an alarm; runs 11-13 against XGBoost"),
 dict(n=11, model="XGBoost", code="xgboost · XGBClassifier", what="150 rounds of trees per class, depth 6, histogram method", params=None, federated="no: baseline", leaves="nothing", used="experiment 1, runs 11-13"),
 dict(n=12, model="Logistic regression", code="sklearn · LogisticRegression", what=f"linear, {K} classes, 300 iterations", params=d * K + K, federated="no: baseline", leaves="nothing", used="experiment 1"),
 dict(n=13, model="Isolation Forest", code="sklearn · IsolationForest", what="100 trees on benign flows, flow measurements only", params=None, federated="no: baseline", leaves="nothing", used="experiment 2"),
]
M = pd.DataFrame(models).set_index("n"); display(M)
print(f"shared model: {n_shared:,} numbers = Layer 1 {n_clf:,} + Layer 2 {n_ae:,}; own large model: {n_own:,}")
S["models"] = models; S["params"] = dict(shared=n_shared, layer1=n_clf, layer2=n_ae, own_large=n_own, logreg=d * K + K)'''),
("md", """## 2 · The shared model, tensor by tensor
An update is the change Δ = w − g of every number of the shared model, written in a fixed order. This is the exact layout of one message:
1 byte of member id, 4 bytes of round number, then the 15,700 numbers as 4-byte floats, and a 64-byte Ed25519 signature next to it."""),
("code", '''rows, off = [], 5
for name, p in det.named_parameters():
    part = "Layer 1 (classifier)" if name.startswith("clf") else "Layer 2 (autoencoder)"
    rows.append(dict(tensor=name, part=part, shape=" x ".join(map(str, p.shape)), numbers=p.numel(), first_byte=off, last_byte=off + 4 * p.numel() - 1)); off += 4 * p.numel()
T = pd.DataFrame(rows); display(T)
msg = update_bytes(p2v(det.parameters()), "A", 0)
assert len(msg) == off == 5 + 4 * n_shared
print(f"{len(T)} tensors, {T.numbers.sum():,} numbers, message {len(msg):,} bytes + 64-byte signature = {len(msg) + 64:,} bytes per member per round")
S["tensors"] = rows; S["message_bytes"] = len(msg)'''),
("md", """## 3 · One live federated round in network 1
The three members of network 1 (A, B, C) start from the same initial shared model, each runs one pass of Adam over its own rows,
signs its update, and the coordinator checks it. Below: how much each part of the model moved at each member."""),
("code", '''GROUP = ["A", "B", "C"]; near = {o: orgs[o] for o in GROUP}
torch.manual_seed(C.SEED); g_model = Detector(d); g = p2v(g_model.parameters()).detach().clone()
keys = make_keys(GROUP); coord = Coordinator(keys); D, W, rows = [], [], []
for o in GROUP:
    t0 = time.time(); loc = local_train(g_model, near[o].Xtr, near[o].ytr, epochs=1, seed=C.SEED + C.ORGS.index(o)); secs = time.time() - t0
    u = p2v(loc.parameters()).detach() - g; sig = keys[o].sign(update_bytes(u, o, 0)); ok = coord.accept(o, 0, u, sig)
    parts = {}; i = 0
    for name, p in det.named_parameters():
        parts[name] = float(u[i:i + p.numel()].norm()); i += p.numel()
    l1 = float(np.sqrt(sum(v ** 2 for k, v in parts.items() if k.startswith("clf")))); l2 = float(np.sqrt(sum(v ** 2 for k, v in parts.items() if k.startswith("ae"))))
    rows.append(dict(member=o, rows=len(near[o].Xtr), seconds=round(secs, 1), norm=float(u.norm()), norm_layer1=l1, norm_layer2=l2, accepted=ok, **{f"‖Δ {k}‖": v for k, v in parts.items()}))
    D.append(u); W.append(float(len(near[o].Xtr)))
R = pd.DataFrame(rows).set_index("member"); display(R.round(4).T)
fig, ax = plt.subplots(figsize=(11, 3.4)); R.filter(like="‖Δ").T.plot.bar(ax=ax); ax.set_ylabel("size of the change (L2 norm)")
ax.set_title("How much each tensor of the shared model moved in round 1, per member"); plt.xticks(rotation=35, ha="right"); plt.tight_layout()
plt.savefig(FIGS / "fl_update_tensors.png", dpi=150); plt.show()'''),
("md", """## 4 · What FedAvg does with the three updates
FedAvg weights each update by the member's number of training rows: g′ = g + Σ nₘ Δₘ / Σ nₘ. The cell computes it by hand and compares it with
`src/federated.py · aggregate`, then shows the result tensor by tensor."""),
("code", '''Dm, Wt = torch.stack(D), torch.tensor(W)
agg = aggregate(Dm, Wt, "fedavg"); hand = sum(w * u for w, u in zip(W, D)) / sum(W)
assert torch.allclose(agg, hand, atol=1e-7)
wts = {o: w / sum(W) for o, w in zip(GROUP, W)}
print("FedAvg weights:", ", ".join(f"{o} {v:.3f}" for o, v in wts.items()), "| largest difference to the hand computation:", float((agg - hand).abs().max()))
others = {m: aggregate(Dm, Wt, m) for m in ("clip", "median", "multikrum", "clip+multikrum")}
cmp = pd.DataFrame([dict(rule=m, norm=float(v.norm()), distance_to_fedavg=float((v - agg).norm())) for m, v in {"fedavg": agg, **others}.items()]).set_index("rule")
display(cmp.round(4))
v2p(g + agg, g_model.parameters())
print("global model after round 1 — size of the step per part: Layer 1", round(float(agg[:n_clf].norm()), 4), "| Layer 2", round(float(agg[n_clf:].norm()), 4))
S["round"] = dict(group=GROUP, members=R[["rows", "seconds", "norm", "norm_layer1", "norm_layer2", "accepted"]].reset_index().to_dict("records"),
                  weights=wts, fedavg_norm=float(agg.norm()), rules=cmp.reset_index().to_dict("records"))'''),
("md", """## 5 · Every federated setting in experiments 1 to 9
The same shared model is trained with a different group, combination rule, privacy setting and attacker in each experiment.
All settings come from `config.py`, `src/experiments.py`, `src/improve.py` and `src/evidence.py`."""),
("code", '''R_ALL = C.ROUNDS_PRE + C.ROUNDS_POST
old = f"first setting: ε = {NOISE_OLD['eps']}, clip {NOISE_OLD['clip']:g}, batch {NOISE_OLD['bs']}"
new = f"final setting: ε = {NOISE_NEW['eps']}, clip {NOISE_NEW['clip']:g}, batch {NOISE_NEW['bs']:,}, lr {NOISE_NEW['lr']}, last {NOISE_NEW['last']} models averaged"
settings = [
 dict(exp="1", question="known attacks", group="none: each member alone", model="own two-head, XGBoost, logistic regression", rule="–", privacy="–", attacker="–", rounds=f"{EPOCHS_LOCAL} local passes", code="experiments.exp1_known"),
 dict(exp="2", question="unseen family, alone", group="none: each member alone", model="own two-head, Isolation Forest", rule="–", privacy="–", attacker="–", rounds=f"{EPOCHS_LOCAL} local passes", code="experiments.exp2_unseen"),
 dict(exp="check", question="does federation work?", group="all six", model="shared two-head", rule="FedAvg; FedProx (μ = 0.01); against local only and pooled", privacy="–", attacker="–", rounds=f"{R_ALL}", code="experiments.federation_check"),
 dict(exp="3", question="immunity after a report", group="all six", model="shared two-head", rule="FedAvg", privacy="–", attacker="–", rounds=f"{C.ROUNDS_PRE} + {C.ROUNDS_POST} (report from round {C.ROUNDS_PRE + 1}), and a control without the report", code="experiments.exp3_job"),
 dict(exp="4", question="who should share with whom", group="alone / own network (3) / all six", model="shared two-head", rule="FedAvg", privacy="–", attacker="–", rounds=f"{C.ROUNDS_PRE} + {C.ROUNDS_POST}", code="experiments.share_job"),
 dict(exp="5", question="privacy", group="all six", model="shared two-head with DP-SGD", rule="FedAvg", privacy="none; ε = 8, 3, 1 (DP-SGD with Opacus, clip 1)", attacker="curious coordinator (spy)", rounds=f"{C.ROUNDS_PRE} + {C.ROUNDS_POST}", code="experiments.exp5_job"),
 dict(exp="6", question="malicious member", group="all six", model="shared two-head", rule="FedAvg, clip, median, Multi-Krum, clip + Multi-Krum", privacy="–", attacker="label flip, reversed, scaled 20x", rounds=f"{C.ROUNDS_PRE} + {C.ROUNDS_POST}", code="experiments.exp6_job"),
 dict(exp="7", question="everything together", group="all six", model="shared two-head with DP-SGD", rule="FedAvg, clip + Multi-Krum", privacy="none; " + old + " (DP-SGD with Opacus)", attacker="none, reversed", rounds=f"{C.ROUNDS_PRE} + {C.ROUNDS_POST}", code="experiments.exp7_job"),
 dict(exp="8", question="the fixes", group="own network (3)", model="shared two-head + own large model", rule="FedAvg, with and without the update tests", privacy="none; " + old + "; " + new + " (both DP-SGD in improve.dp_train)", attacker="reversed, scaled 20x, label flip", rounds=f"{C.ROUNDS_PRE} + {C.ROUNDS_POST}", code="improve.fix_job, train_group"),
 dict(exp="9", question="the final system", group="own network (3)", model="shared two-head (last 3 averaged) + own large + own two-head", rule="FedAvg behind the update tests", privacy="none; " + new + " (DP-SGD in improve.dp_train)", attacker="reversed, scaled 20x, label flip", rounds=f"{C.ROUNDS_PRE} + {C.ROUNDS_POST}", code="evidence.round4_job, train_group"),
]
ST = pd.DataFrame(settings).set_index("exp"); display(ST)
S["settings"] = settings'''),
("md", """## 6 · What each node keeps to itself
None of these ever leaves the organisation: not in an update, not to the coordinator, not to another member. The sizes are measured on each node's own data."""),
("code", '''rows = []
for o, x in orgs.items():
    rows.append(dict(node=o, raw_training_flows=len(x.Xtr), calibration_flows=len(x.Xcal), scaler_numbers=x.scaler.mu.size + x.scaler.sd.size,
                     own_two_head=n_shared, own_large=n_own, rank_table=1000 * d, thresholds="τ1, τ2 (design 1) or τ on the evidence (design 4)"))
K_ = pd.DataFrame(rows).set_index("node"); display(K_)
home = [["its raw flows and their labels", "the flows it trains on; only Δ is computed from them"], ["its scaler", f"mean and spread of the log of each of its {d} benign measurements ({2 * d} numbers)"],
        ["its calibration flows and thresholds", "the benign flows that set its alarm threshold, and the threshold itself"],
        ["its own two-head model", f"{n_shared:,} numbers, trained alone"], ["its own large model and rank table", f"{n_own:,} numbers + a table of 1,000 quantiles for each of {d} inputs"],
        ["its confirmed report (victim only)", "the analyst-confirmed attack flows; they only change the victim's Δ"], ["its private signing key", "Ed25519; the coordinator holds only the public key"]]
display(pd.DataFrame(home, columns=["kept at the node", "what it is"]))
S["home"] = home; S["home_sizes"] = K_.reset_index().to_dict("records")'''),
("md", "## 7 · Summary"),
("code", '''json.dump(S, open(OUT / "fl_models.json", "w"), indent=1, default=float)
print(f"Federated: 1 model (the shared two-head model, {n_shared:,} numbers), trained in {len([s for s in settings if 'shared' in s['model']])} settings.")
print(f"Never shared: {len([m for m in models if m['leaves'] == 'nothing'])} models, plus each node's data, scaler, calibration flows, thresholds and key.")
print(f"One update: {len(msg):,} + 64 bytes; one round of network 1 moved the global model by {S['round']['fedavg_norm']:.4f}.")
print("saved", (OUT / "fl_models.json").relative_to(C.ROOT))'''),
]


if __name__ == "__main__":
    path = NBDIR / "22_federated_learning_every_model.ipynb"
    nb(FLM, path); print("written:", path.name)
    if "--run" in sys.argv:
        sys.exit(run(path))
