"""Writes the architecture notebook (07), the coordinator node notebook (08) and one notebook per organisation node (09 to 14).

    python scripts/build_node_notebooks.py            write the notebooks
    python scripts/build_node_notebooks.py --run      write them, then run each one and save its outputs in place

The node notebooks train real models on the node's own data (a few minutes each) and save a summary of every node to
results/nodes/, which scripts/build_report.py reads. They never change the results of experiments 1 to 9."""
import subprocess, sys
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NBDIR = ROOT / "notebooks"
ORGS = "ABCDEF"
NET = dict(A="1 (CIC-IDS2017)", B="1 (CIC-IDS2017)", C="1 (CIC-IDS2017)", D="2 (CIC-UNSW-NB15)", E="2 (CIC-UNSW-NB15)", F="2 (CIC-UNSW-NB15)")

SETUP = '''import sys, pathlib, json, math, time, warnings
warnings.filterwarnings("ignore")
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p
import config as C
from IPython.display import display, Markdown, Image
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "font.family": ["Segoe UI", "DejaVu Sans"]})
OUT = C.RES / "nodes"; OUT.mkdir(exist_ok=True); FIGS = C.RES / "figures"
assert not C.FAST and not C.VALIDATE, "IDS_FAST or IDS_VALIDATE is on: unset it, this notebook describes the full system"
print("data:", C.DATA, "| results:", C.RES, "| torch threads:", torch.get_num_threads())'''


def nb(cells, path):
    n = nbf.v4.new_notebook()
    n.cells = [(nbf.v4.new_markdown_cell if k == "md" else nbf.v4.new_code_cell)(v) for k, v in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, path)


# ======================================================================================================== 07 architecture
ARCH = [
("md", """# 07 · Overview of the architecture, in every detail
This notebook explains **the whole system and every design we used**, with a drawing for each part. It trains nothing: every number on a drawing is
read from `data/` and `results/`, or counted from the code in `src/`. The drawings are saved to `results/figures/arch_*.png`, and the report uses the same files.

| Part | What it covers | Drawing |
|---|---|---|
| 1 | The whole federated system: two networks, six organisation nodes, one coordinator node | `arch_system.png` |
| 2 | The data pipeline, from public CSV files to 98 numbers per flow | `arch_pipeline.png`, `arch_partition.png` |
| 3 | The six organisation nodes, side by side, and everything inside one node | `arch_nodes.png`, `arch_node.png` |
| 4 | The shared model (two heads) and the member's own large model | `arch_detector.png`, `arch_own_model.png` |
| 5 | The four detector designs, and the final detector in detail | `arch_designs.png`, `arch_evidence.png` |
| 6 | Federated learning: one round, ten rounds, the immunity protocol | `arch_fl_round.png`, `arch_fl_timeline.png` |
| 7 | The coordinator node and the signed message | `arch_coordinator.png`, `arch_message.png` |
| 8 | Security: threat model, differential privacy, tamper tests | `arch_threats.png`, `arch_dp.png` |
| 9 | Every setting, and which file holds which part | tables |

The per-node details (data, models, thresholds, a live federated round) are in notebooks **08** (coordinator) and **09 to 14** (organisations A to F)."""),
("code", SETUP + '''
from src import diagrams as Dg
from src.models import Detector
from src.improve import OwnModel, NOISE_OLD, NOISE_NEW
F_ = Dg.facts()
paths = Dg.draw_all()
print(len(paths), "drawings written:", ", ".join(p.name for p in paths))
show = lambda name: display(Image(filename=str(FIGS / f"{name}.png"), width=1100))'''),
("md", """## 1 · The whole system
**Federated learning** means that every organisation trains the model on its own data, and only the *change* in the model (the update) leaves the organisation.
A coordinator combines the updates into one shared model and sends it back. Our system has:

* **Six organisation nodes (A to F)**, simulated from two public datasets. A, B and C come from network 1 (CIC-IDS2017, July 2017); D, E and F from network 2 (CIC-UNSW-NB15, 2015).
  Each node holds only its own flows: its own benign hosts and its own attacks.
* **One coordinator node** (the server). It holds the public keys of the members, checks every update, combines them and releases the shared model.
* **Two sharing groups.** In experiments 1-3 and 5-7 all six nodes train one model. Experiment 4 showed that members of the *same* network should share, so in experiment 4 and the
  final system (experiment 9) each network is its own group: A-B-C and D-E-F.

What crosses the boundary of an organisation: the **signed update** (out) and the **shared model** (in). Nothing else."""),
("code", 'show("arch_system")\nprint(f"shared model: {F_[\'n_params\']:,} parameters -> {F_[\'n_params\'] * 4:,} bytes of float32; signed message {F_[\'msg_bytes\']:,} bytes + 64-byte signature")'),
("md", """## 2 · The data pipeline
Seven steps turn the public flow files into what a member's model sees. Steps 1-5 simulate what each organisation's own flow meter (CICFlowMeter) would record about its own traffic.
Step 6 is done **inside every node with its own statistics**, which never leave it.

1. **Raw files.** Corrected CIC-IDS2017 (5 daily CSV files) and CIC-UNSW-NB15 (one CSV file, also made with CICFlowMeter, so both have the same columns).
2. **Audit.** Labels are mapped to families (`src/data.canon`): DoS and DDoS → `dos`; PortScan and Reconnaissance → `scan`; FTP/SSH-Patator → `password`; and so on.
   Flows marked *Attempted* (no payload), flows with an unreadable time, NaN or infinite values, and duplicates are removed and counted. Timestamps are read day first.
3. **Common features.** Only columns that exist in both datasets, are not constant, and whose benign ranges overlap are kept: 78 flow features.
4. **Host behaviour.** For every flow we add 20 numbers about what its *source host* did in the 60 and 300 seconds **before** it (number of flows, distinct destinations, distinct
   ports, share of failed connections, regularity of timing), once per source host and once per source-destination pair. The windows only look back, so nothing from the future leaks in.
5. **Six organisations.** Benign flows are dealt to members by source host, then split by time; attacks are split into an early half (training) and a late half (test).
6. **Own scaling.** `sign(x) · log(1 + |x|)`, then a z-score with the member's **own benign** mean and standard deviation, then clipping to ±10.
7. **Model input.** 98 numbers per flow. IP addresses, source port, flow ID and time are never given to a model."""),
("code", '''show("arch_pipeline")
a = pd.read_csv(C.RES / "audit.csv").set_index("network")
display(a[["rows_raw", "dropped_attempted", "dropped_bad_time", "dropped_nan_inf", "dropped_duplicate", "rows_clean", "ts_min", "ts_max"]].T)
fs = json.load(open(C.PROC / "features.json"))["flow"]; host = [c for c in json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"] if c not in fs]
print(len(fs), "flow features:", ", ".join(fs)); print(); print(len(host), "host-behaviour features:", ", ".join(host))'''),
("code", '''show("arch_partition")
m = pd.read_csv(C.RES / "partition_manifest.csv")
display(m.pivot_table(index=["org", "network"], columns=["split", "family"], values="flows", aggfunc="sum").fillna(0).astype(int))'''),
("md", """## 3 · The nodes
Each organisation node trains on its own attack families (the table below) and is tested on **every** family of its network, so that every node meets attacks it has never trained on.
Notebooks 09-14 describe each node in full: its data, its hosts, its scaling, every model it runs, its thresholds, its detection, and one live federated round."""),
("code", '''show("arch_nodes")
rows = []
for o in C.ORGS:
    rows.append(dict(node=o, network=C.ORG_NETWORK[o], trains_on=", ".join(C.ORG_FAMILIES[o]), benign_hosts=F_["hosts"][o], train_flows=int(F_["train"].loc[o].sum()),
                     calibration=F_["calib"][o], test_benign=int(F_["test"].loc[o, "benign"]), test_attacks=int(F_["test"].loc[o].drop("benign").sum()),
                     peers_in_final_group=", ".join(p for p in C.ORGS if C.ORG_NETWORK[p] == C.ORG_NETWORK[o] and p != o)))
display(pd.DataFrame(rows).set_index("node"))'''),
("md", """### Inside one node
Every node runs the same components. The **flow meter** and **feature builder** produce flows; the **scaler** uses the node's own benign statistics; the **splits** give training rows,
calibration flows and live flows. The **local trainer** turns the shared model into an update, the **signer** signs it with the node's private key, and only the signed update leaves.
The **thresholds** come from the node's own calibration flows. The **detector** combines the shared model with the node's **own models** into an alert with a risk score,
and an **analyst** confirms alerts; confirmed flows of a new attack become the report that joins the node's training data."""),
("code", 'show("arch_node")'),
("md", """## 4 · The models
### The shared model: one network, two heads
* **Layer 1** (classifier, an MLP 98 → 64 → 32 → 10) names the known families. Its score is `s1 = 1 − P(benign)`. It has a fixed output of 10 classes
  (benign, dos, scan, password, web, botnet, exploits, fuzzers, generic, other), so a hidden family keeps an empty slot until a report arrives.
* **Layer 2** (autoencoder 98 → 32 → 8 → 32 → 98) is trained to rebuild **benign flows only**, so its loss uses no attack label (it is unsupervised: one-class anomaly detection).
  Its score is the reconstruction error `s2 = mean (x̂ − x)²`; a flow it cannot rebuild is unusual.
* Both heads are trained at once: `loss = w_y · CE(logits, y) + [y = benign] · mean (x̂ − x)²`, with class weights `w_c = √(N / (n_c · classes present))` so rare families count.
* Each node sets its own thresholds by **conformal calibration** on 30,000 benign flows it never trained on: `τ = k-th smallest score, k = ⌈(n+1)(1−α)⌉`."""),
("code", '''show("arch_detector")
def layers(mod, name):
    return pd.DataFrame([dict(part=name, layer=f"{type(l).__name__}", shape=f"{l.in_features} -> {l.out_features}", weights=l.weight.numel(), biases=l.bias.numel(),
                              parameters=l.weight.numel() + l.bias.numel()) for l in mod if isinstance(l, nn.Linear)])
det = Detector(F_["n_in"]); t = pd.concat([layers(det.clf, "Layer 1 (classifier)"), layers(det.ae, "Layer 2 (autoencoder)")], ignore_index=True)
display(t); print("total parameters of the shared model:", t.parameters.sum())'''),
("md", """### The member's own large model (`OwnModel`, used by designs 3 and 4)
It names known attacks. It is never shared, so it can be larger (196 → 256 → 128 → 10) and can use the **rank** of every measurement within the node's own training data
(a quantile transform with 1,000 quantiles), which copes with very skewed measurements the way decision trees do. AdamW, cosine learning rate, 30 passes, input dropout 0.1."""),
("code", '''show("arch_own_model")
own = nn.Sequential(nn.Linear(2 * F_["n_in"], 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
t = layers(own, "own large model"); display(t); print("parameters:", t.parameters.sum(), "+ the quantile table (1,000 quantiles x 98 measurements), also never shared")'''),
("md", """## 5 · The four detector designs
A *design* is what a member does with the shared model to raise an alarm. All four keep the same budget: at most 1% of normal flows may raise an alarm.

| Design | Class (`src/`) | Used in | Alarm parts and their share of the 1% |
|---|---|---|---|
| 1 | `models.OrgDetector` | experiments 1-7 | Layer 1 0.5%, Layer 2 0.5% (union bound) |
| 2 | `improve.Detector2` | experiment 8, first fixes | Layer 1 0.4%, reported attack 0.1%, Layer 2 0.5% |
| 3 | `improve.Detector3` + `improve.OwnModel` | experiment 8, runs 11-13 | Layer 1 0.35%, reported 0.1%, own model 0.05%, Layer 2 0.5% |
| 4 | `evidence.EvidenceDetector` | experiment 9, **final system** | one threshold on the sum of evidence: 1% spent once |

**Design 4 in detail.** Five scores are computed for each flow: from the shared model (mean over its last three released versions) *shared 1*
(`logsumexp(attack logits) − benign logit`), *shared 2* (reconstruction error) and *reported* (`logit(reported family) − benign logit`, weight 2); from the member's own
two-head model, trained alone, *own 1* and *own 2*. Half A of the calibration flows turns each score into a p-value (how rare it is for normal traffic); the evidence is
`E = Σ w · (−log p)`; half B sets one conformal threshold on E. The large own model names the family of an alert. New calibration flows are checked against older, trusted flows before use."""),
("code", 'show("arch_designs"); show("arch_evidence")'),
("md", """## 6 · Federated learning, in detail
**One round** (`src/federated.federated_rounds`, `src/improve.train_group`):
1. The coordinator sends the global model `g_r` (15,700 numbers) to every member of the group.
2. Each member trains **one pass** over its own training flows (Adam, learning rate 2·10⁻³, batch 512), plus its confirmed report from round 7 on. With privacy on, it uses DP-SGD instead.
3. It computes its update `Δ = w − g_r`.
4. It signs `member id ‖ round ‖ Δ` with its Ed25519 private key.
5. It sends `(Δ, σ)`.
6. The coordinator checks the signature with the member's public key, and that the round is newer than the member's last one (no replay).
7. In the repaired and final systems the **Guard** drops a member whose update is more than 5 times the median size, or that makes every other member call its own normal flows attacks.
8. The accepted updates are averaged, weighted by each member's number of training flows (**FedAvg**): `g_{r+1} = g_r + Σ n_m Δ_m / Σ n_m`.
   Robust alternatives were tested in experiment 6: clipping to the median norm, coordinate-wise median, Multi-Krum, and clipping + Multi-Krum.
9. `g_{r+1}` is sent back and the next round starts.

**Ten rounds** per run: 6 before the attack is reported, 4 after. The *control arm* repeats rounds 7-10 without the report, so that the gain is measured against the same extra training.
FedProx (μ = 0.01) was compared with FedAvg in the federation check and gave the same result."""),
("code", '''show("arch_fl_round"); show("arch_fl_timeline")
fc = pd.read_csv(C.RES / "federation_check.csv").groupby("method").macro_f1.agg(["mean", "min", "max"]).round(3)
display(Markdown("**Federation check (macro-F1 on known attacks, all six members, saved results):**")); display(fc)'''),
("md", """## 7 · The coordinator node and the message
The coordinator holds the six **public** keys, the last accepted round of every member, and the released models. It never receives flows, labels, thresholds or scaling statistics.
Notebook 08 runs a full federated training through it, with the Guard, and shows every check on real updates."""),
("code", 'show("arch_coordinator"); show("arch_message")'),
("md", """## 8 · Security: five attackers and their defences
| Attacker | What they do | Objective at risk | Defence | Experiment |
|---|---|---|---|---|
| External attacker | a new attack family that no member trained on | availability, integrity | Layer 2, host behaviour, the shared model | 2, 3, 9 |
| Curious coordinator | rebuilds a member's flows from its update | confidentiality | DP-SGD (ε = 3, δ = 10⁻⁵) | 5, 8, 9 |
| Impostor | forges, alters or replays an update | authenticity, integrity | Ed25519 signature over id, round and update | 6 |
| Malicious member | signs a reversed, 20 x scaled or wrongly trained update | integrity | the Guard (size and harm tests); robust averaging | 6, 7, 8, 9 |
| Threshold poisoner | slips attack flows into a member's calibration data | integrity, availability | compare with an older, trusted window before use | 6, 9 |

Secure aggregation is not used: it would hide each update from the coordinator, and then nobody could test an update for tampering."""),
("code", 'show("arch_threats"); show("arch_dp")'),
("md", "## 9 · Every setting, and where it lives"),
("code", '''S = [("organisations", ", ".join(C.ORGS), "config.ORGS"), ("networks", str(C.ORG_NETWORK), "config.ORG_NETWORK"), ("families each member trains on", str(C.ORG_FAMILIES), "config.ORG_FAMILIES"),
     ("output classes of Layer 1", ", ".join(C.CLASSES), "config.CLASSES"), ("false-alarm budget α", C.ALPHA, "config.ALPHA"), ("host windows (s)", C.WINDOWS, "config.WINDOWS"),
     ("rounds before / after the report", f"{C.ROUNDS_PRE} / {C.ROUNDS_POST}", "config.ROUNDS_PRE, ROUNDS_POST"), ("local passes per round", C.LOCAL_EPOCHS, "config.LOCAL_EPOCHS"),
     ("batch, learning rate", f"{C.BS}, {C.LR}", "config.BS, LR"), ("caps per member", str(C.CAP), "config.CAP"), ("report size", "200 flows, repeated to 10% of training rows, at most 50 copies", "config.HIT_FRAC, HIT_MAXREP"),
     ("privacy, first setting", str(NOISE_OLD), "improve.NOISE_OLD"), ("privacy, final setting", str(NOISE_NEW), "improve.NOISE_NEW"), ("δ", "1e-5", "models.dp_sigma"),
     ("Guard limits", "size 5 x median, harm 0.8, 4,000 normal flows per member", "improve.Guard"), ("calibration check", "refuse above 1.5 x the expected share", "evidence.CHECK"),
     ("evidence weights", "shared 1: 1, shared 2: 1, own 1: 1, own 2: 1, reported: 2", "evidence.WEIGHT"), ("runs", "seeds 0-2 (exp 1-3, 5-7), 0-4 (exp 4), 5-13 (exp 8), 30-32 (exp 9)", "config.SEEDS, improve, evidence"),
     ("torch threads", C.THREADS, "config.THREADS")]
display(pd.DataFrame(S, columns=["setting", "value", "where"]).set_index("setting"))'''),
("code", '''files = [("config.py", "all settings"), ("src/data.py", "loading, labels, cleaning, common features"), ("src/features.py", "host behaviour (numba)"), ("src/partitions.py", "six organisations, time split"),
         ("src/models.py", "Scaler, Detector, local training, DP-SGD (Opacus), conformal thresholds, OrgDetector, org cache"), ("src/federated.py", "signatures, Coordinator, aggregation rules, federated rounds"),
         ("src/improve.py", "Detector2, Detector3, OwnModel, Guard, dp_train, train_group"), ("src/evidence.py", "EvidenceDetector, calibration check, spy control, experiment 9"),
         ("src/privacy.py", "gradient-matching and direct spy attacks"), ("src/attacks.py", "threshold poisoning and the first check"), ("src/risk.py", "0-100 risk score and verdict"),
         ("src/experiments.py", "experiments 1-7"), ("src/report.py", "verdicts and scorecard"), ("src/diagrams.py", "the drawings of this notebook")]
display(pd.DataFrame(files, columns=["file", "what it holds"]).set_index("file"))'''),
]


# ======================================================================================================== 08 coordinator
COORD = [
("md", """# 08 · Node: the coordinator (server)
The coordinator is the only node that is not an organisation. This notebook shows **everything it holds, every check it makes, and a full federated training run through it**,
on the real data of network 1 (organisations A, B and C, the sharing group of the final system), with the Guard on and a hidden attack reported by A.

| | |
|---|---|
| **Holds** | the public key of every member, the last accepted round of every member, the released versions of the shared model, the Guard's list of dropped members |
| **Receives** | `(member id, round, Δ, signature)` from every member, every round |
| **Sends** | the shared model `g` after every round |
| **Never sees** | flows, labels, IP addresses, scaling statistics, calibration data, thresholds, the members' own models |
| **Code** | `src/federated.py` (`Coordinator`, `aggregate`, `federated_rounds`), `src/improve.py` (`Guard`, `train_group`) |

Everything below runs live. Only section 8 reads saved results."""),
("code", SETUP + '''
from src.models import Detector, OrgDetector, get_orgs, local_train, scores, dp_sigma
from src.federated import make_keys, Coordinator, update_bytes, aggregate, tamper
from src.improve import Guard, spread_report, NOISE_NEW, dp_train
from src.experiments import VICTIM, signature_tests
from src.privacy import leak_from_gradient
from cryptography.hazmat.primitives import serialization
SEED, HIDDEN = 30, "password"; GROUP = [o for o in C.ORGS if C.ORG_NETWORK[o] == C.ORG_NETWORK[VICTIM[HIDDEN]]]
cols = json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"]; d = len(cols)
orgs = get_orgs(hidden=HIDDEN); near = {o: orgs[o] for o in GROUP}
hitpool = pd.read_parquet(C.PARTS / "hitpool.parquet")
card = dict(node="coordinator", group=GROUP, hidden=HIDDEN, victim=VICTIM[HIDDEN], seed=SEED)
print("group:", GROUP, "| hidden family:", HIDDEN, "(removed from every member's training rows) | first victim:", VICTIM[HIDDEN])'''),
("md", """## 1 · Keys
Every member makes an Ed25519 key pair. The **private** key never leaves the member; the coordinator stores only the 32-byte **public** key.
(In the simulation all keys are made in one process; in a deployment each member would make its own and register the public half.)"""),
("code", '''keys = make_keys(GROUP); coord = Coordinator(keys)
pk = {o: coord.pub[o].public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw) for o in GROUP}
display(pd.DataFrame([dict(member=o, public_key_bytes=len(pk[o]), public_key_hex=pk[o].hex()) for o in GROUP]).set_index("member"))
print("state of the coordinator: last round per member", coord.last, "| rejected so far", coord.rejected)'''),
("md", """## 2 · The message and its signature
The signed bytes are `member id (1 byte) ‖ round (4 bytes, big-endian) ‖ Δ (float32, little-endian)`. The signature is 64 bytes.
The coordinator accepts an update only if the signature is valid **and** its round is newer than the member's last accepted round."""),
("code", '''torch.manual_seed(SEED); g0 = Detector(d); vec = torch.zeros(sum(p.numel() for p in g0.parameters()))
msg = update_bytes(vec, "A", 7)
print("parameters:", len(vec), "| message bytes:", len(msg), "= 1 (id) + 4 (round) +", 4 * len(vec), "(update)")
print("first 5 bytes:", msg[:5], "-> id", msg[:1].decode(), "round", int.from_bytes(msg[1:5], "big"))
sig = keys["A"].sign(msg); print("signature:", len(sig), "bytes:", sig.hex()[:64], "...")
t = signature_tests(); display(t)
card["signature_tests"] = {r.test: bool(r.accepted) for r in t.itertuples()}'''),
("md", """## 3 · A full federated training through the coordinator (final-system group, Guard on)
Ten rounds, exactly as `improve.train_group` runs them (same seeds), but with every step logged. The hidden family (`password`) is in nobody's training rows. From round 7 on,
the first victim adds its confirmed report: 200 flows spread over its incident, repeated to about 10% of its training rows. After every round the coordinator's model is
tested at members B and C with their own thresholds (detection of the hidden attack, false alarms on their own normal flows)."""),
("code", '''report = {VICTIM[HIDDEN]: spread_report(hitpool, near[VICTIM[HIDDEN]], cols, HIDDEN, 200)}
print("report:", report[VICTIM[HIDDEN]][0].shape[0], "rows =", report[VICTIM[HIDDEN]][0].shape[0] // 200, "copies of 200 confirmed flows")
torch.manual_seed(SEED); m = Detector(d); G = Guard(m, near); keys = make_keys(GROUP); coord = Coordinator(keys)
log, ev, released = [], [], []
t0 = time.time()
for r in range(C.ROUNDS_PRE + C.ROUNDS_POST):
    g = p2v(m.parameters()).detach().clone(); D, W, names = [], [], []
    for o, org in near.items():
        X, y = org.Xtr, org.ytr
        if o in report and r >= C.ROUNDS_PRE:
            X, y = np.concatenate([X, report[o][0]]), np.concatenate([y, report[o][1]])
        loc = local_train(m, X, y, epochs=1, seed=SEED + 100 * r + C.ORGS.index(o))
        u = p2v(loc.parameters()).detach() - g
        ok = coord.accept(o, r, u, keys[o].sign(update_bytes(u, o, r)))
        log.append(dict(round=r + 1, member=o, training_rows=len(X), with_report=o in report and r >= C.ROUNDS_PRE, update_norm=float(u.norm()), signature_ok=ok))
        if ok:
            D.append(u); W.append(float(len(X))); names.append(o)
    nr = torch.stack([x.norm() for x in D]); med = nr.median()
    harm = {names[i]: min(G.damage(g + D[i] * min(1.0, float(med / nr[i])), G.ben[names[k]]) for k in range(len(D)) if k != i) for i in range(len(D))}
    keep = G(g, D, names)
    for row in log[-len(near):]:
        row.update(size_ratio=row["update_norm"] / float(med), harm=harm.get(row["member"]), kept=row["member"] in [names[i] for i in keep])
    agg = aggregate(torch.stack([D[i] for i in keep]), torch.tensor([W[i] for i in keep]))
    v2p(g + agg, m.parameters()); released.append(p2v(m.parameters()).detach().clone())
    for o in GROUP:
        if o == VICTIM[HIDDEN]:
            continue
        det = OrgDetector(m, near[o].Xcal)
        ev.append(dict(round=r + 1, member=o, detection=det.rate(near[o].test_att[HIDDEN]), false_alarm=det.rate(near[o].Xte_ben), aggregate_norm=float(agg.norm())))
print(f"{C.ROUNDS_PRE + C.ROUNDS_POST} rounds in {time.time() - t0:.0f} s; coordinator state: last round {coord.last}, rejected {coord.rejected}, Guard dropped {G.out or 'nobody'}")
L = pd.DataFrame(log); E = pd.DataFrame(ev)
display(L.round(4))'''),
("code", '''display(E.pivot(index="round", columns="member", values=["detection", "false_alarm"]).round(4))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for o, g_ in L.groupby("member"):
    ax[0].plot(g_["round"], g_.update_norm, "o-", label=o)
ax[0].set_title("size of each member's update"); ax[0].set_xlabel("round"); ax[0].legend()
for o, g_ in E.groupby("member"):
    ax[1].plot(g_["round"], 100 * g_.detection, "o-", label=o); ax[2].plot(g_["round"], 100 * g_.false_alarm, "o-", label=o)
for a in ax[1:]:
    a.axvline(C.ROUNDS_PRE + .5, color="#d0202e", ls="--", lw=1); a.set_xlabel("round"); a.legend()
ax[1].set_title(f"hidden attack ({HIDDEN}) detected, %"); ax[2].set_title("false alarms on normal flows, %"); ax[2].axhline(1, color="grey", lw=1)
plt.tight_layout(); plt.savefig(FIGS / "node_coordinator_rounds.png", dpi=160); plt.show()
L.to_csv(OUT / "coordinator_round_log.csv", index=False); E.to_csv(OUT / "coordinator_round_eval.csv", index=False)
card.update(rounds=int(L["round"].max()), updates_received=len(L), updates_accepted=int(L.kept.sum()), detection_round6=E[E["round"] == C.ROUNDS_PRE].detection.mean(),
            detection_round10=E[E["round"] == C.ROUNDS_PRE + C.ROUNDS_POST].detection.mean(), false_alarm_round10=E[E["round"] == C.ROUNDS_PRE + C.ROUNDS_POST].false_alarm.mean(),
            max_harm_honest=float(L.harm.max()), max_size_ratio_honest=float(L.size_ratio.max()))'''),
("md", """**How to read it.** The first six rounds teach the group the families its members own. Password guessing is in nobody's training rows, yet B and C already
flag almost all of it from round 1: in network 1 these flows look unlike anything normal, so Layer 2 and the host features catch them (experiment 4 found the same: inside one
network, several families are detected above 80% before any report). From round 7 the victim's report enters A's update and the coordinator's average carries it to B and C.
With **design 1** (one shared model, a fixed threshold per layer), B's detection then *falls* in rounds 9 and 10: the shared Layer 1 learns a password class from A's flows,
B's own normal flows move, B's recalibrated threshold rises, and the shared model alone no longer separates B's password flows. This is the weakness that led to designs 2-4
(experiments 8 and 9). The next cell measures the **final detector (design 4)** on the same training run. The honest updates stay far below the Guard's limits (size ratio
below 5, harm below 0.8), so nobody is dropped."""),
("code", '''from src.evidence import parts, EvidenceDetector
j = C.CIDX[HIDDEN]; last3 = []
for w in released[-3:]:
    mm = Detector(d); v2p(w.clone(), mm.parameters()); last3.append(mm)
rows = []
for o in GROUP:
    if o == VICTIM[HIDDEN]:
        continue
    x = near[o]; torch.manual_seed(SEED); own = local_train(Detector(d), x.Xtr, x.ytr, epochs=C.ROUNDS_PRE + C.ROUNDS_POST, seed=SEED)
    d1 = OrgDetector(m, x.Xcal); rows.append(dict(member=o, detector="design 1, shared model after round 10", detection=d1.rate(x.test_att[HIDDEN]), false_alarm=d1.rate(x.Xte_ben)))
    for name, models, rep in (("design 4, alone (own model only)", None, None), ("design 4, shared (last 3 models) + report", last3, j)):
        S = {k: parts(models, own, np.asarray(a), rep) for k, a in (("cal", x.Xcal), ("ben", x.Xte_ben), ("hid", x.test_att[HIDDEN]))}
        ed = EvidenceDetector(S["cal"], seed=SEED); rows.append(dict(member=o, detector=name, detection=float(ed.alert(S["hid"]).mean()), false_alarm=float(ed.alert(S["ben"]).mean())))
D4 = pd.DataFrame(rows); display(D4.pivot(index="detector", columns="member", values=["detection", "false_alarm"]).round(4))
card["design4"] = D4.round(4).to_dict("records")'''),
("md", """## 4 · A malicious member, caught by the Guard
The same first round, but member B is malicious. Three attacks: its update **reversed**, **scaled 20 times**, or trained with **half its labels flipped**.
The signature is valid in every case (B signs with its own key), so only the Guard can stop it. We also show what each aggregation rule makes of the same updates."""),
("code", '''torch.manual_seed(SEED); m0 = Detector(d); g = p2v(m0.parameters()).detach().clone(); rows, agg_rows = [], []
honest = {}
for o, org in near.items():
    honest[o] = p2v(local_train(m0, org.Xtr, org.ytr, epochs=1, seed=SEED + C.ORGS.index(o)).parameters()).detach() - g
ref = aggregate(torch.stack([honest[o] for o in GROUP if o != "B"]), torch.tensor([float(len(near[o].Xtr)) for o in GROUP if o != "B"]))
for mode in ("none", "reverse", "scale", "flip"):
    D = []
    for o in GROUP:
        if o == "B" and mode == "flip":
            rg = np.random.default_rng(SEED + C.ORGS.index(o)); y = np.array(near[o].ytr); s = rg.random(len(y)) < 0.5
            y[s] = np.where(y[s] == 0, rg.integers(1, 10, s.sum()), 0)
            D.append(p2v(local_train(m0, near[o].Xtr, y, epochs=1, seed=SEED + C.ORGS.index(o)).parameters()).detach() - g)
        else:
            D.append(tamper(honest[o], mode) if o == "B" else honest[o])
    Gd = Guard(m0, near); keep = Gd(g, D, GROUP); nr = torch.stack([x.norm() for x in D])
    for i, o in enumerate(GROUP):
        rows.append(dict(attack=mode, member=o, update_norm=float(nr[i]), size_ratio=float(nr[i] / nr.median()),
                         harm=min(Gd.damage(g + D[i] * min(1.0, float(nr.median() / nr[i])), Gd.ben[k]) for k in GROUP if k != o), verdict=Gd.out.get(o, "kept")))
    W = torch.tensor([float(len(near[o].Xtr)) for o in GROUP])
    for meth in ("fedavg", "clip", "median", "multikrum", "clip+multikrum"):
        a = aggregate(torch.stack(D), W, meth)
        agg_rows.append(dict(attack=mode, rule=meth, distance_to_honest_average=float((a - ref).norm() / ref.norm()), cosine_with_honest=float(F.cosine_similarity(a, ref, 0))))
    a = aggregate(torch.stack([D[i] for i in keep]), W[keep]); agg_rows.append(dict(attack=mode, rule="Guard + fedavg", distance_to_honest_average=float((a - ref).norm() / ref.norm()), cosine_with_honest=float(F.cosine_similarity(a, ref, 0))))
T = pd.DataFrame(rows); display(T.round(3))
A = pd.DataFrame(agg_rows).pivot(index="rule", columns="attack", values="distance_to_honest_average").round(3)
display(Markdown("**Distance of the combined update from the average of the honest members (0 = perfect), per aggregation rule:**")); display(A)
card["guard"] = {r.attack: r.verdict for r in T[T.member == "B"].itertuples()}; card["aggregation_distance"] = A.to_dict()'''),
("md", """## 5 · What a curious coordinator could read, and what the noise does
The coordinator sees every update. For one training step on a few flows, the change of the first layer's weights divided by the change of its bias gives back an input flow
(the direct spy attack, `privacy.leak_from_gradient`). We attack one real update of member A without noise and with the final privacy setting (DP-SGD, ε = 3, clip 32).
The baseline gets the same number of guesses, drawn from A's real benign flows. Error = mean absolute error per feature of the best candidate (lower = the spy rebuilt the flow)."""),
("code", '''org = near["A"]; pool = np.asarray(org.Xtr[org.ytr == 0][:2000]); rng = np.random.default_rng(SEED)
sig = dp_sigma(NOISE_NEW["eps"], len(org.Xtr), NOISE_NEW["bs"], C.ROUNDS_PRE + C.ROUNDS_POST)
rows = []
for n in (1, 4, 16):
    for i in range(10):
        ix = np.sort(rng.choice(len(org.Xtr), n, replace=False))
        for name, dp in (("no noise", None), ("DP-SGD, eps 3", dict(clip=NOISE_NEW["clip"], sigma=sig))):
            r = leak_from_gradient(m0, np.asarray(org.Xtr[ix]), org.ytr[ix], pool, dp=dp, seed=i)
            rows.append(dict(flows=n, noise=name, spy_error=r["err"], guess_error=r["guess"], spy_wins=r["err"] < r["guess"]))
S = pd.DataFrame(rows); s = S.groupby(["noise", "flows"]).agg(spy_error=("spy_error", "median"), guess_error=("guess_error", "median"), spy_wins=("spy_wins", "sum"), tries=("spy_wins", "size"))
display(s); print(f"noise multiplier sigma for A at eps={NOISE_NEW['eps']}, batch {NOISE_NEW['bs']}, 10 rounds: {sig:.3f}")
card["spy"] = {f"{a} / {b} flows": f"{int(r.spy_wins)} of {int(r.tries)}" for (a, b), r in s.iterrows()}; card["sigma_A_final"] = sig'''),
("md", """## 6 · Both groups of the final system
The coordinator runs the same protocol for network 2 (D, E, F). Its members, their training rows and the weight each gets in FedAvg:"""),
("code", '''all_orgs = get_orgs(); rows = []
for net in ("cic", "unsw"):
    grp = [o for o in C.ORGS if C.ORG_NETWORK[o] == net]; n = sum(len(all_orgs[o].Xtr) for o in grp)
    for o in grp:
        rows.append(dict(group=net, member=o, training_rows=len(all_orgs[o].Xtr), fedavg_weight=len(all_orgs[o].Xtr) / n))
display(pd.DataFrame(rows).set_index(["group", "member"]).round(3))'''),
("md", "## 7 · What the coordinator keeps after training"),
("code", '''print("last accepted round per member:", coord.last)
print("rejected updates:", coord.rejected)
print("released versions of the shared model:", len(released), "x", len(released[0]), "numbers; the final detector uses the last three")
print("Guard: dropped members:", G.out or "none")'''),
("md", "## 8 · The coordinator in the saved experiments"),
("code", '''sg = pd.read_csv(C.RES / "signature_tests.csv"); display(Markdown("**Experiment 6, signature tests:**")); display(sg)
ag = pd.read_csv(C.RES / "exp6_aggregation.csv"); display(Markdown("**Experiment 6, aggregation rules (gain of the honest members, points, mean of runs):**"))
display(ag.pivot_table(index="aggregation", columns="attack", values="G_honest").round(1))
nine = pd.read_csv(C.RES / "exp9_members.csv"); dr = nine[nine.dropped.notna() & (nine.dropped != "")]
display(Markdown("**Experiment 9 (final system): which member the Guard dropped, per attack:**"))
display(dr.groupby(["attack", "dropped"]).size().rename("cases").reset_index())
json.dump(card, open(OUT / "coordinator.json", "w"), indent=1, default=float); print("saved", OUT / "coordinator.json")'''),
]


# ======================================================================================================== 09-14 organisations
def org_cells(o):
    return [
("md", f"""# {9 + 'ABCDEF'.index(o):02d} · Node: organisation {o}
Organisation **{o}** is one of the six member nodes of the federated system. It belongs to network {NET[o]}.
This notebook shows **everything about this node**: who it is and what role it plays, the data it holds, the features and scaling it uses, **every model it runs** (with
their sizes and settings), its thresholds and false alarms, what it detects, how it compares with standard models, and what it sends in one federated round.
Sections 1 to 10 run live on the node's own data; section 11 collects the node's rows from the saved results of experiments 1 to 9.

Nothing computed here changes a saved result. The summary of the node is written to `results/nodes/node_{o}.json` for the report."""),
("code", SETUP + f'''
from src.models import Detector, OrgDetector, get_orgs, local_train, scores, conformal_tau, macro_f1, dp_sigma, K
from src.experiments import VICTIM, BAD, _known_test, _owned, feature_sets
from src.improve import OwnModel, NOISE_OLD, NOISE_NEW, dp_train, _class_weights
from src.evidence import parts, EvidenceDetector, WEIGHT
from src.federated import make_keys, Coordinator, update_bytes
NODE = "{o}"; SEED = 0
card = dict(node=NODE, network=C.ORG_NETWORK[NODE])
cols = json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"]; fs = feature_sets(); d = len(cols)
orgs = get_orgs(); org = orgs[NODE]
df = pd.read_parquet(C.PARTS / f"org_{{NODE}}.parquet")
print("node", NODE, "| network", org.network, "| rows held:", len(df), "| model inputs:", d)'''),
("md", "## 1 · Identity and role in the federated system"),
("code", '''net = C.ORG_NETWORK[NODE]; peers = [p for p in C.ORGS if C.ORG_NETWORK[p] == net and p != NODE]
victim_of = [h for h, v in VICTIM.items() if v == NODE]; bad_in = [h for h, b in BAD.items() if b == NODE]
r4_bad = []
for h, v in VICTIM.items():
    if C.ORG_NETWORK[v] == net and v != NODE:
        r4_bad += [f"{h} (run {s})" for s in (30, 31, 32) if [p for p in C.ORGS if C.ORG_NETWORK[p] == net and p != v][s % 2] == NODE]
role = [("network", f"{net} ({'CIC-IDS2017' if net == 'cic' else 'CIC-UNSW-NB15'})"), ("attack families in its own training data", ", ".join(C.ORG_FAMILIES[NODE])),
        ("families it is tested on", ", ".join(sorted(org.test_att))), ("families it never trains on (unseen)", ", ".join(sorted(set(org.test_att) - set(C.ORG_FAMILIES[NODE]) - {"other"}))),
        ("sharing group, experiments 1-3 and 5-7", "all six: " + ", ".join(C.ORGS)), ("sharing group, experiment 4 and final system", ", ".join([NODE] + peers)),
        ("first victim (reports the attack) for hidden family", ", ".join(victim_of) or "none (it is a protected member)"),
        ("malicious member in experiments 6-7 for", ", ".join(bad_in) or "never"), ("malicious member in experiment 9 for", ", ".join(r4_bad) or "never"),
        ("Ed25519 key pair", "private key kept here; public key registered at the coordinator")]
display(pd.DataFrame(role, columns=["", NODE]).set_index(""))
card.update(peers=peers, trains_on=C.ORG_FAMILIES[NODE], tested_on=sorted(org.test_att), victim_of=victim_of, bad_in=bad_in, bad_in_exp9=r4_bad)'''),
("md", """## 2 · The data this node holds
Benign flows of the hosts dealt to this node (no other node has them), the early half of the attacks it owns (training), and its share of the late half of every attack of its network (test)."""),
("code", '''t = pd.crosstab(df.family, df.split, margins=True, margins_name="total"); display(t)
tr = df[df.split == "train"]; card["rows"] = {s: int(n) for s, n in df.split.value_counts().items()}; card["train_by_family"] = tr.family.value_counts().to_dict()
display(Markdown("**Attack sub-types (as labelled in the dataset):**")); display(df[df.family != "benign"].groupby(["family", "subtype", "split"]).size().unstack(fill_value=0))
tm = df.groupby("split").ts.agg(["min", "max"]).apply(lambda c: pd.to_datetime(c, unit="s")); display(Markdown("**Time covered by each split:**")); display(tm)'''),
("code", '''b = df[df.family == "benign"]; hosts = b.groupby("src").size().sort_values(ascending=False)
print(f"benign source hosts: {len(hosts)} (host ids are integer codes; the IP addresses are never used by a model)")
display(hosts.rename("benign flows").to_frame().T)
other = {p: set(pd.read_parquet(C.PARTS / f"org_{p}.parquet", columns=["src", "family"]).query("family == 'benign'").src) for p in C.ORGS if p != NODE}
print("benign hosts shared with another organisation:", {p: len(set(hosts.index) & s) for p, s in other.items()})
card["benign_hosts"] = int(len(hosts))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
pr = df.groupby(["family", "Protocol"]).size().unstack(fill_value=0); (pr.div(pr.sum(1), axis=0) * 100).plot.barh(stacked=True, ax=ax[0], legend=True)
ax[0].set_title("protocol mix by family (%; 6 = TCP, 17 = UDP)"); ax[0].legend(fontsize=7)
top = b["Dst Port"].value_counts().head(10); top.plot.bar(ax=ax[1]); ax[1].set_title("benign traffic: top 10 destination ports")
plt.tight_layout(); plt.show()'''),
("md", f"""## 3 · Features
Every flow is described by {{len_flow}} flow measurements and 20 host-behaviour measurements (5 statistics × 2 windows × per source host and per source-destination pair).
The table shows why host behaviour helps: attacks such as scanning and password guessing look ordinary as single flows but not as a burst from one host.""".replace("{len_flow}", "78")),
("code", '''print(len(fs["flow"]), "flow features;", len(fs["host"]), "host features:", ", ".join(fs["host"]))
hcols = ["hs_60s_nflows", "hs_60s_ndst", "hs_60s_nports", "hs_60s_fail", "hs_300s_cv", "hp_60s_nflows"]
display(Markdown("**Median host behaviour of training and test flows, by family:**")); display(df.groupby("family")[hcols].median().round(2))'''),
("md", """## 4 · The node's own scaling (never shared)
`x → sign(x) · log(1 + |x|)`, then `(x − μ) / σ` with μ and σ of **this node's own benign training flows**, then clipping to ±10. Two nodes see the same measurement on different scales,
which is one reason why a model trained by one node can only be used by another through the shared weights, never through shared data."""),
("code", '''sc = org.scaler; peer = orgs[peers[0]].scaler
show_cols = ["Flow Duration", "Total Fwd Packet", "Flow Bytes/s", "Dst Port", "hs_60s_nflows", "hs_300s_ndst"]
ix = [cols.index(c) for c in show_cols]
display(pd.DataFrame(dict(feature=show_cols, mean_here=sc.mu[ix], std_here=sc.sd[ix], **{f"mean_at_{peers[0]}": peer.mu[ix], f"std_at_{peers[0]}": peer.sd[ix]})).set_index("feature").round(3))
raw = df[df.split == "train"]["Flow Duration"].to_numpy(np.float64); j = cols.index("Flow Duration")
fig, ax = plt.subplots(1, 2, figsize=(11, 2.8)); ax[0].hist(raw, 80); ax[0].set_title("Flow Duration, raw (microseconds)")
ax[1].hist(np.asarray(org.Xtr[:, j]), 80); ax[1].set_title("Flow Duration, after this node's scaling"); plt.tight_layout(); plt.show()'''),
("md", """## 5 · Every model this node runs
| # | Model | Architecture | Trained on | Leaves the node? | Used in |
|---|---|---|---|---|---|
| 1 | **Shared two-head model** (Layer 1 + Layer 2) | MLP 98-64-32-10 and autoencoder 98-32-8-32-98 | federated: every member's own data, one pass per round | only as signed updates | experiments 1-9 |
| 2 | **Own two-head model** ("alone") | the same | this node's data only, 10 passes | never | baseline "training alone"; *own 1* and *own 2* scores of design 4 |
| 3 | **Large own model** (`OwnModel`) | 196 inputs (98 scaled + 98 ranks) → 256 → 128 → 10 | this node's data, 30 passes | never | names attacks in designs 3 and 4; experiment 1 (final), 8, 9 |
| 4 | **DP-SGD version** of model 1 | the same as model 1 | per-sample clipping and Gaussian noise | only as signed updates | experiments 5, 7, 8, 9 |
| 5 | **Detector wrappers** | thresholds, no weights: design 1 (2 thresholds), 2 (3), 3 (4), 4 (p-value tables + 1 threshold) | this node's calibration flows | never | all |
| 6 | **XGBoost** (baseline) | 150 trees, depth 6, histogram method | this node's data | never | experiments 1 and 8 |
| 7 | **Logistic regression** (baseline) | linear, 10 classes, 300 iterations | 50,000 rows of this node's data | never | experiment 1 |
| 8 | **Isolation Forest** (baseline) | 100 trees, flow features only | 50,000 of this node's benign flows | never | experiment 2 |
| 9 | **Risk score** | `100 · (w · (1 − P(benign)) + (1 − w) · rank of s2)`, w in [0.2, 0.8] | first 30% of this node's test flows, known families | never | demo, experiment 7 |"""),
("code", '''def layers(mod, name):
    return [dict(model=name, layer=f"Linear {l.in_features} -> {l.out_features}", parameters=l.weight.numel() + l.bias.numel()) for l in mod if isinstance(l, nn.Linear)]
det = Detector(d); big = nn.Sequential(nn.Linear(2 * d, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, K))
P = pd.DataFrame(layers(det.clf, "shared / own two-head: Layer 1") + layers(det.ae, "shared / own two-head: Layer 2") + layers(big, "large own model"))
display(P); tot = P.groupby("model", sort=False).parameters.sum(); display(tot.to_frame())
card["params"] = dict(two_head=int(tot.iloc[0] + tot.iloc[1]), layer1=int(tot.iloc[0]), layer2=int(tot.iloc[1]), own_large=int(tot.iloc[2]))'''),
("md", """## 6 · Training the node's own two-head model, live
The same loop as `models.local_train`: Adam, learning rate 2·10⁻³, batch 512, class-weighted cross-entropy plus the reconstruction error of benign flows. Ten passes, like the
"training alone" arm of the experiments. The class weights below are computed from this node's label counts."""),
("code", '''X = torch.as_tensor(np.asarray(org.Xtr)); y = torch.as_tensor(org.ytr); w = _class_weights(y)
display(pd.DataFrame(dict(cls=C.CLASSES, training_rows=torch.bincount(y, minlength=K).numpy(), class_weight=w.numpy().round(3))).set_index("cls").T)
torch.manual_seed(SEED); m = Detector(d); opt = torch.optim.Adam(m.parameters(), lr=C.LR); hist = []; t0 = time.time()
for ep in range(C.ROUNDS_PRE + C.ROUNDS_POST):
    m.train(); perm = torch.randperm(len(X)); s_ce = s_mse = s_n = s_b = 0.0
    for i in range(0, len(X), C.BS):
        idx = perm[i:i + C.BS]; xb, yb = X[idx], y[idx]; logits, rec = m(xb)
        ce = F.cross_entropy(logits, yb, weight=w, reduction="none"); mse = ((rec - xb) ** 2).mean(1); ben = (yb == 0).float()
        loss = (ce + ben * mse).mean(); opt.zero_grad(); loss.backward(); opt.step()
        s_ce += float(ce.sum()); s_mse += float((ben * mse).sum()); s_n += len(idx); s_b += float(ben.sum())
    hist.append(dict(pass_=ep + 1, classifier_loss=s_ce / s_n, autoencoder_loss_on_benign=s_mse / s_b))
H = pd.DataFrame(hist).set_index("pass_"); display(H.round(4)); print(f"{len(H)} passes in {time.time() - t0:.0f} s")
H.plot(subplots=True, layout=(1, 2), figsize=(11, 2.6), marker="o"); plt.tight_layout(); plt.savefig(FIGS / f"node_{NODE}_loss.png", dpi=150); plt.show()
card["train_loss_final"] = H.iloc[-1].to_dict()'''),
("md", """## 7 · Thresholds and false alarms (design 1)
Each layer gets half of the 1% budget. `τ = k-th smallest of the n calibration scores, k = ⌈(n + 1)(1 − α/2)⌉`. The calibration flows are benign flows this node never trained on,
interleaved in time with the test flows."""),
("code", '''det = OrgDetector(m, org.Xcal); n = len(org.Xcal); k = math.ceil((n + 1) * (1 - C.ALPHA / 2))
fa, (fa1, fa2) = det.rate(org.Xte_ben), det.rate_layers(org.Xte_ben)
display(pd.DataFrame([dict(calibration_flows=n, k=k, tau1=det.t1, tau2=det.t2, false_alarm_total=fa, false_alarm_layer1=fa1, false_alarm_layer2=fa2)]).T.rename(columns={0: NODE}))
card.update(tau1=det.t1, tau2=det.t2, false_alarm=fa)
sc_cal = scores(m, org.Xcal); fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for name, a in [("benign (calibration)", org.Xcal)] + [(f, org.test_att[f]) for f in sorted(org.test_att) if len(org.test_att[f]) >= 50]:
    s = scores(m, np.asarray(a))
    for i, (v, lo, hi) in enumerate(((np.log10(np.clip(s["s1"], 1e-8, 1)), -8, 0), (np.log10(np.clip(s["s2"], 1e-3, 1e4)), -3, 4))):
        ax[i].hist(v, np.linspace(lo, hi, 61), histtype="step", weights=np.full(len(v), 100 / len(v)), label=f"{name} ({len(v):,})", lw=1.5)
ax[0].axvline(np.log10(det.t1), color="k", ls="--", lw=1); ax[1].axvline(np.log10(det.t2), color="k", ls="--", lw=1)
for a_ in ax:
    a_.set_yscale("log"); a_.set_ylim(0.01, 100); a_.set_ylabel("% of the flows of each group")
ax[0].set_title("Layer 1 score s1 = 1 - P(benign), log10 (values below 1e-8 shown at -8)"); ax[1].set_title("Layer 2 score s2 = reconstruction error, log10"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIGS / f"node_{NODE}_scores.png", dpi=150); plt.show()'''),
("md", "## 8 · What this node detects at the 1% target"),
("code", '''rows = []
for f in sorted(org.test_att):
    a = np.asarray(org.test_att[f]); l1, l2 = det.rate_layers(a)
    rows.append(dict(family=f, trained_on_here=f in C.ORG_FAMILIES[NODE], test_flows=len(a), detected=det.rate(a), by_layer1=l1, by_layer2=l2))
R = pd.DataFrame(rows).set_index("family"); display(R.round(3)); card["detection_alone"] = R.detected.round(4).to_dict()
Xt, yt = _known_test(org, NODE); pred = scores(m, Xt)["pred"]; card["macro_f1_alone"] = macro_f1(yt, pred)
print("macro-F1 on known families (benign + the families it trains on):", round(card["macro_f1_alone"], 3))
display(pd.crosstab(pd.Series([C.CLASSES[i] for i in yt], name="true"), pd.Series([C.CLASSES[i] for i in pred], name="predicted")))'''),
("md", """## 9 · All models side by side on this node, live
The large own model (model 3), XGBoost (model 6), logistic regression (model 7) and Isolation Forest (model 8), trained here on this node's data with the settings of the experiments,
next to the two-head model of section 6. Detection is measured at a conformal threshold with α = 1% on the same calibration flows."""),
("code", '''from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
Xtr, ytr = np.asarray(org.Xtr), org.ytr; Xcal, Xben = np.asarray(org.Xcal), np.asarray(org.Xte_ben); res, T = {}, {}
t0 = time.time(); own = OwnModel(Xtr, ytr, SEED); T["large own model"] = time.time() - t0
p = lambda M, X: M.prob(X)
tau = conformal_tau(1 - own.prob(Xcal)[:, 0], C.ALPHA); res["large own model"] = (own.prob(Xt).argmax(1), lambda X: 1 - own.prob(X)[:, 0], tau)
cls = np.unique(ytr); t0 = time.time()
xgb = XGBClassifier(n_estimators=150, max_depth=6, tree_method="hist", n_jobs=C.THREADS, random_state=SEED).fit(Xtr, np.searchsorted(cls, ytr)); T["XGBoost"] = time.time() - t0
bx = list(cls).index(0); sx = lambda X: 1 - xgb.predict_proba(X)[:, bx]; res["XGBoost"] = (cls[xgb.predict(Xt)], sx, conformal_tau(sx(Xcal), C.ALPHA))
sub = np.sort(np.random.default_rng(SEED).choice(len(Xtr), min(len(Xtr), 50_000), replace=False)); t0 = time.time()
lr = LogisticRegression(max_iter=300).fit(Xtr[sub], ytr[sub]); T["logistic regression"] = time.time() - t0
bl = list(lr.classes_).index(0); sl = lambda X: 1 - lr.predict_proba(X)[:, bl]; res["logistic regression"] = (lr.predict(Xt), sl, conformal_tau(sl(Xcal), C.ALPHA))
res["two-head (section 6)"] = (pred, None, None)
fi = [cols.index(c) for c in fs["flow"]]; t0 = time.time()
iso = IsolationForest(n_estimators=100, random_state=SEED, n_jobs=C.THREADS).fit(Xtr[ytr == 0][:50_000][:, fi]); T["Isolation Forest"] = time.time() - t0
si = lambda X: -iso.score_samples(np.asarray(X)[:, fi]); ti = conformal_tau(si(Xcal), C.ALPHA)
rows = []
for name, (pr, sfun, tau_) in res.items():
    r = dict(model=name, macro_f1_known=macro_f1(yt, pr), train_seconds=T.get(name, np.nan))
    if sfun is None:
        r["false_alarm"] = fa; r.update({f"det_{f}": det.rate(np.asarray(a)) for f, a in sorted(org.test_att.items())})
    else:
        r["false_alarm"] = float((sfun(Xben) > tau_).mean()); r.update({f"det_{f}": float((sfun(np.asarray(a)) > tau_).mean()) for f, a in sorted(org.test_att.items())})
    rows.append(r)
r = dict(model="Isolation Forest (flow only)", macro_f1_known=np.nan, train_seconds=T["Isolation Forest"], false_alarm=float((si(Xben) > ti).mean()))
r.update({f"det_{f}": float((si(a) > ti).mean()) for f, a in sorted(org.test_att.items())}); rows.append(r)
M = pd.DataFrame(rows).set_index("model"); display(M.round(3))
card["models"] = M.round(4).reset_index().to_dict("records")'''),
("md", """## 10 · Design 4 on this node alone, and this node in one federated round
**Design 4 without sharing** ("alone, same detector" in experiment 9): only the *own 1* and *own 2* scores, turned into p-values on half of the calibration flows,
added up, and one threshold set on the other half.

**One round.** The node receives the initial shared model, trains one pass, computes Δ, signs it, and the coordinator checks it. Then the same Δ with one number changed,
and the same message sent twice. Finally the DP-SGD version of the same round with both privacy settings."""),
("code", '''S = {k: parts(None, m, np.asarray(a)) for k, a in [("cal", org.Xcal), ("ben", org.Xte_ben)] + [(f, a) for f, a in org.test_att.items()]}
ed = EvidenceDetector(S["cal"], seed=SEED)
E4 = pd.DataFrame([dict(scores_used=", ".join(S["cal"]), threshold_on_evidence=ed.tau, false_alarm=float(ed.alert(S["ben"]).mean()), **{f"det_{f}": float(ed.alert(S[f]).mean()) for f in sorted(org.test_att)})]).T
display(E4.rename(columns={0: NODE})); card["design4_alone"] = {k: v for k, v in E4[0].items() if k != "scores_used"}
torch.manual_seed(SEED); g = Detector(d); g0 = p2v(g.parameters()).detach()
t0 = time.time(); loc = local_train(g, org.Xtr, org.ytr, epochs=1, seed=SEED); secs = time.time() - t0
delta = p2v(loc.parameters()).detach() - g0; names = [n for n, _ in g.named_parameters()]; sizes = [p.numel() for p in g.parameters()]
per = pd.DataFrame(dict(tensor=names, numbers=sizes, norm_of_change=[float(c.norm()) for c in torch.split(delta, sizes)])); display(per.round(4))
keys = make_keys(C.ORGS); coord = Coordinator(keys); msg = update_bytes(delta, NODE, 0); sig = keys[NODE].sign(msg)
bad = delta.clone(); bad[123] += 1e-4
checks = [("genuine update, round 0", coord.accept(NODE, 0, delta, sig)), ("one number changed by 0.0001", coord.accept(NODE, 1, bad, keys[NODE].sign(update_bytes(delta, NODE, 1)))),
          ("same message sent again (replay)", coord.accept(NODE, 0, delta, sig)), ("signed with another member's key", coord.accept(NODE, 2, delta, keys[[p for p in C.ORGS if p != NODE][0]].sign(update_bytes(delta, NODE, 2))))]
display(pd.DataFrame(checks, columns=["what the coordinator receives", "accepted"]))
print(f"local pass: {secs:.1f} s | update norm {float(delta.norm()):.4f} | message {len(msg):,} bytes + {len(sig)}-byte signature {sig.hex()[:32]}...")
sig_old = dp_sigma(NOISE_OLD["eps"], len(org.Xtr), NOISE_OLD["bs"], C.ROUNDS_PRE + C.ROUNDS_POST); sig_new = dp_sigma(NOISE_NEW["eps"], len(org.Xtr), NOISE_NEW["bs"], C.ROUNDS_PRE + C.ROUNDS_POST)
dpd = p2v(dp_train(g, org.Xtr, org.ytr, NOISE_NEW, C.ROUNDS_PRE + C.ROUNDS_POST, seed=SEED).parameters()).detach() - g0
display(pd.DataFrame([dict(setting="no noise", sigma=0.0, clip=np.nan, batch=C.BS, update_norm=float(delta.norm())),
                      dict(setting="first (exp 5, 7)", sigma=sig_old, clip=NOISE_OLD["clip"], batch=NOISE_OLD["bs"], update_norm=np.nan),
                      dict(setting="final (exp 8, 9)", sigma=sig_new, clip=NOISE_NEW["clip"], batch=NOISE_NEW["bs"], update_norm=float(dpd.norm()))]).set_index("setting").round(4))
card.update(update_norm=float(delta.norm()), message_bytes=len(msg), local_pass_seconds=secs, sigma_first=sig_old, sigma_final=sig_new, dp_update_norm=float(dpd.norm()),
            signature_checks={a: bool(b) for a, b in checks})'''),
("md", f"""## 11 · Organisation {o} in the saved experiments
Rows of this node from every saved result table (means over runs). Run counts and targets are in notebook 06 and the report."""),
("code", '''L = lambda n: pd.read_csv(C.RES / f"{n}.csv")
def show(title, t):
    display(Markdown(f"**{title}**")); display(t.round(3))
e1 = L("exp1_summary"); show("Experiment 1, first detector against two baselines (macro-F1, false alarms)", e1[e1.org == NODE].groupby("model")[["macro_f1", "false_alarm"]].mean())
r1 = L("exp1_recall"); show("Experiment 1, recall of each known family at 1%", r1[r1.org == NODE].groupby("family").recall_at_1pct.mean().to_frame())
k8 = L("exp8_known"); show("Final detector (large own model) against XGBoost on all rows, runs 11-13", k8[k8.org == NODE][["ours", "xgboost", "false_alarm"]].mean().to_frame(NODE).T)
fc = L("federation_check"); show("Federation check (macro-F1)", fc[fc.org == NODE].groupby("method").macro_f1.mean().to_frame())
e2 = L("exp2_unseen"); show("Experiment 2, a hidden family: share detected (flow only, flow + host, Isolation Forest)", e2[e2.org == NODE].pivot_table(index="hidden", columns="variant", values="rate"))
e3 = L("exp3_immunity"); x = e3[(e3.org == NODE) & ~e3.is_victim & (e3.hit_n == 200)]
show("Experiment 3, as a protected member (200 reported flows): detection before, after, control", x.groupby(["hidden", "victim"])[["rate_before", "rate_after", "rate_control", "fpr_after"]].mean())
v = e3[(e3.org == NODE) & e3.is_victim & (e3.hit_n == 200)]
if len(v): show("Experiment 3, as the first victim: its own detection after reporting", v.groupby("hidden")[["rate_before", "rate_after"]].mean())
e4 = L("exp4_sharing_groups"); show("Experiment 4, who should share with whom (detection of the hidden family)", e4[e4.org == NODE].pivot_table(index="hidden", columns=["arm", "phase"], values="detection"))
e7 = L("exp7_orgs"); y7 = e7[(e7.org == NODE) & ~e7.is_victim]
if len(y7): show("Experiment 7, every combination of noise, attacker and averaging (detection after)", y7.pivot_table(index="hidden", columns=["privacy", "attacker", "aggregation"], values="rate_after"))
e9 = L("exp9_members"); z = e9[e9.org == NODE]
if len(z):
    show("Experiment 9, the final system: detection of the hidden family by arm", z.pivot_table(index="hidden", columns=["arm", "attack", "noise"], values="detection"))
    show("Experiment 9: false alarms and macro-F1 by arm", z.groupby(["arm", "attack", "noise"])[["false_alarm", "known_f1"]].mean())
    q = z[(z.attack == "none") & (z.noise == "none")].groupby("arm").detection.mean(); card["exp9"] = q.round(4).to_dict()
c9 = L("exp9_calibration"); w = c9[c9.org == NODE]
if len(w): show("Experiment 9, calibration check: detection as calibration data is poisoned", w.pivot_table(index="poison", columns="defence", values=["detection", "false_alarm"]))
card["exp1_first_f1"] = float(e1[(e1.org == NODE) & (e1.model == "two-layer (ours)")].macro_f1.mean()); card["exp8_own_f1"] = float(k8[k8.org == NODE].ours.mean()); card["exp8_xgb_f1"] = float(k8[k8.org == NODE].xgboost.mean())'''),
("md", f"## 12 · Summary card of organisation {o}"),
("code", '''json.dump(card, open(OUT / f"node_{NODE}.json", "w"), indent=1, default=lambda v: float(v) if np.isscalar(v) else str(v))
flat = {k: v for k, v in card.items() if not isinstance(v, (dict, list))}
display(pd.Series(flat, name=NODE).to_frame()); print("saved", OUT / f"node_{NODE}.json")'''),
]


def build(sel=()):
    """Writes the notebooks whose file name contains one of `sel` (all of them when `sel` is empty). A notebook that is not selected is left as it is."""
    NBDIR.mkdir(exist_ok=True)
    todo = {"07_architecture_overview": ARCH, "08_node_coordinator": COORD, **{f"{9 + i:02d}_node_{o}": org_cells(o) for i, o in enumerate(ORGS)}}
    out = []
    for name, cells in todo.items():
        if not sel or any(s in name for s in sel):
            nb(cells, NBDIR / f"{name}.ipynb"); out.append(NBDIR / f"{name}.ipynb")
    return out


def run(path):
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=7200", str(path)],
                       capture_output=True, text=True)
    print(path.name, "ok" if r.returncode == 0 else "FAILED\n" + r.stderr[-3000:], flush=True)
    return r.returncode


if __name__ == "__main__":
    sel = [a for a in sys.argv[1:] if not a.startswith("--")]
    paths = build(sel); print("written:", ", ".join(p.name for p in paths))
    if "--run" in sys.argv:
        sys.exit(max(run(p) for p in paths))
