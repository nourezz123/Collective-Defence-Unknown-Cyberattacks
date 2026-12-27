"""Architecture drawings for notebook 07 and the report. Every number on a drawing is read from data/ or results/, or counted from the code.

    python -c "from src import diagrams; diagrams.draw_all()"     writes results/figures/arch_*.png

Each function returns a matplotlib figure. Units on every canvas are inches, so a box of width 2 is 2 inches wide."""
import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import config as C

BLUE, RED, AMBER, GREY = "#2f6db5", "#d0202e", "#b5770a", "#9a9da6"
INK, DIM, LINE, SOFT = "#101114", "#5a5d66", "#dcdee4", "#f0f1f5"
PINK, LBLUE, LAMBER, GREEN = "#fbe6e8", "#e4edf8", "#fbf0dc", "#2e7d4f"
FAM_COL = dict(benign="#c9ccd4", dos="#2f6db5", scan="#7aa6dc", password="#d0202e", web="#e98a92", botnet="#8e44ad",
               exploits="#b5770a", fuzzers="#e3b155", generic="#2e7d4f", other="#5a5d66")
FIG = C.RES / "figures"
matplotlib.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "svg.fonttype": "none"})
MONO = {"family": ["Consolas", "DejaVu Sans Mono"]}


# ------------------------------------------------------------------ facts used on the drawings
def facts():
    """Counts read from the data and the code, so that no number on a drawing is typed by hand."""
    import torch
    from .models import Detector
    from .federated import update_bytes
    a = pd.read_csv(C.RES / "audit.csv").set_index("network")
    m = pd.read_csv(C.RES / "partition_manifest.csv")
    flow = json.load(open(C.PROC / "features.json"))["flow"]
    host = [c for c in json.load(open(C.PROC / "orgcache" / "meta.json"))["cols"] if c not in flow]
    det = Detector(len(flow) + len(host))
    n_clf = sum(p.numel() for p in det.clf.parameters()); n_ae = sum(p.numel() for p in det.ae.parameters())
    vec = torch.zeros(n_clf + n_ae)
    F = dict(raw=int(a.rows_raw.sum()), clean=int(a.rows_clean.sum()), attempted=int(a.dropped_attempted.sum()),
             naninf=int(a.dropped_nan_inf.sum()), dup=int(a.dropped_duplicate.sum()), badtime=int(a.dropped_bad_time.sum()),
             raw_cic=int(a.rows_raw["cic"]), raw_unsw=int(a.rows_raw["unsw"]), clean_cic=int(a.rows_clean["cic"]), clean_unsw=int(a.rows_clean["unsw"]),
             n_flow=len(flow), n_host=len(host), n_in=len(flow) + len(host), n_candidates=len(pd.read_csv(C.RES / "feature_range_report.csv")),
             n_clf=n_clf, n_ae=n_ae, n_params=n_clf + n_ae, msg_bytes=len(update_bytes(vec, "A", 0)))
    tr = m[m.split == "train"].pivot_table(index="org", columns="family", values="flows", aggfunc="sum").fillna(0).astype(int)
    te = m[m.split == "test"].pivot_table(index="org", columns="family", values="flows", aggfunc="sum").fillna(0).astype(int)
    F["train"], F["test"] = tr, te
    F["calib"] = m[(m.split == "calib")].groupby("org").flows.sum().to_dict()
    hosts = {}
    for o in C.ORGS:
        p = pd.read_parquet(C.PARTS / f"org_{o}.parquet", columns=["src", "family"])
        hosts[o] = int(p[p.family == "benign"].src.nunique())
    F["hosts"] = hosts
    return F


# ------------------------------------------------------------------ drawing helpers
def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title=None, body=(), fc="white", ec=INK, lw=1.1, tc=None, size=8.4, tsize=9.6, dashed=False, r=0.07,
        align="center", mono_body=False, valign="top", z=2):
    """A rounded box with a bold title and lines of text. (x, y) is the lower-left corner."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=(0, (4, 3)) if dashed else "-", zorder=z))
    tc = tc or (("white" if fc in (INK, BLUE, RED) else INK))
    lines = ([(title, True)] if title else []) + [(b, False) for b in body]
    step = size / 72 * 1.42
    if valign == "top":
        yy = y + h - 0.13 - tsize / 72 * .55
    else:
        tot = (len(lines) - 1) * step
        yy = y + h / 2 + tot / 2
    xx = {"center": x + w / 2, "left": x + 0.1}[align]
    for i, (s, bold) in enumerate(lines):
        kw = dict(fontweight="bold", fontsize=tsize) if bold else dict(fontsize=size, **({"fontfamily": MONO["family"]} if mono_body else {}))
        ax.text(xx, yy, s, ha=align, va="center", color=tc, zorder=z + 1, **kw)
        yy -= (tsize / 72 * 1.5) if bold else step
    return (x, y, w, h)


def bh(n, size=8.4, tsize=9.6, title=True):
    """Height a box needs for a title and n lines of text."""
    step = size / 72 * 1.42
    return 0.13 + (tsize / 72 * 2.05 if title else 0) + max(n - 1, 0) * step + step / 2 + 0.12


def arrow(ax, x1, y1, x2, y2, color=INK, lw=1.2, text=None, tx=None, ty=None, size=8, ls="-", rad=0.0, head=8, tcolor=None, z=4, ha="center"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=z,
                arrowprops=dict(arrowstyle=f"-|>,head_length={head / 20},head_width={head / 34}", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2 if tx is None else tx, (y1 + y2) / 2 + 0.1 if ty is None else ty, text, ha=ha, va="center", fontsize=size,
                color=tcolor or color, zorder=z + 1, bbox=dict(fc="white", ec="none", pad=1.2))


def elbow(ax, pts, color=INK, lw=1.2, ls="-"):
    """A line through several points that ends in an arrow."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=3, solid_capstyle="round")
    arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], color, lw, ls=ls)


def tag(ax, x, y, s, color=DIM, size=7.6, ha="left", weight="normal"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color, fontfamily=MONO["family"], fontweight=weight)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, facecolor="white"); return FIG / f"{name}.png"


NAMES = dict(dos="denial of service", scan="scanning", password="password guessing", web="web attacks", botnet="botnet",
             exploits="exploits", fuzzers="fuzzers", generic="generic", other="other")


# ------------------------------------------------------------------ 1. the whole system
def system(F):
    fig, ax = canvas(12, 5.55)
    box(ax, 4.15, 3.95, 3.7, bh(5, 8.1), "Coordinator (server node)", [
        "holds the 6 public keys and the last round of each member",
        "checks the Ed25519 signature and the round number",
        "tests every update: its size, its harm to normal traffic",
        "combines the accepted updates (FedAvg, weighted by flows)",
        "never sees flows, IP addresses, scaling or thresholds"], fc=INK, size=8.1)
    top = 0.95 + bh(8, 7.6, 9.4)
    for net, x0, orgs, title in (("cic", 0.15, "ABC", "NETWORK 1 · CIC-IDS2017 · 3-7 July 2017"), ("unsw", 6.1, "DEF", "NETWORK 2 · CIC-UNSW-NB15 · 22 Jan-18 Feb 2015")):
        box(ax, x0, 0.8, 5.75, top - 0.65, None, (), fc="#fafafc", ec=GREY, dashed=True, lw=1, z=1)
        tag(ax, x0 + 0.15, 0.62, title, INK, 8, weight="bold")
        for i, o in enumerate(orgs):
            x = x0 + 0.17 + i * 1.86; tr = F["train"].loc[o]
            fams = list(C.ORG_FAMILIES[o])
            body = [f"{F['hosts'][o]} benign hosts", "trains on: " + ", ".join(fams[:2])] + ([f"  {fams[2]}"] if len(fams) > 2 else [""])
            body += [f"train {tr.sum():,} flows", f"calibration {F['calib'][o]:,}", f"test benign {F['test'].loc[o, 'benign']:,}",
                     f"test attacks {F['test'].loc[o].drop('benign').sum():,}", "models: shared + own"]
            box(ax, x, 0.95, 1.72, top - 0.95, f"Organisation {o}", body, fc="white", ec=INK, size=7.6, tsize=9.4)
            cx = x + 0.86; k = ord(o) - 65
            arrow(ax, cx - 0.22, top, 4.85 + k * 0.46, 3.95, RED, 1.3)
            arrow(ax, 5.05 + k * 0.46, 3.95, cx + 0.22, top, INK, 0.9, ls=(0, (3, 2)))
    for x, c, t, l1, l2 in ((1.6, RED, "signed update Δ", f"{F['n_params']:,} numbers, {F['msg_bytes']:,} bytes", "+ 64-byte Ed25519 signature"),
                            (10.4, INK, "shared model g", "same size, sent back to every", "member after every round")):
        ax.text(x, 4.95, t, color=c, fontsize=9.5, fontweight="bold", ha="center"); ax.text(x, 4.7, l1, color=c, fontsize=8.2, ha="center"); ax.text(x, 4.47, l2, color=c, fontsize=8.2, ha="center")
    box(ax, 0.15, 0.04, 5.75, 0.45, None, (), fc=PINK, ec=RED, lw=.8)
    ax.text(0.27, 0.265, "Stays inside: flows, IPs, scaling statistics, calibration data, thresholds, own models, private key", fontsize=7.6, va="center", color=INK)
    box(ax, 6.1, 0.04, 5.75, 0.45, None, (), fc=SOFT, ec=GREY, lw=.8)
    ax.text(6.22, 0.265, "Sharing groups: all six in experiments 1-3 and 5-7; one network in experiment 4 and the final system", fontsize=7.6, va="center")
    return fig


# ------------------------------------------------------------------ 2. data pipeline
def pipeline(F):
    fig, ax = canvas(12, 2.75)
    steps = [
        ("1  Raw flow files", [f"CIC-IDS2017: 5 daily CSV", f"{F['raw_cic']:,} rows", "CIC-UNSW-NB15: 1 CSV", f"{F['raw_unsw']:,} rows"], "src/data.py"),
        ("2  Audit and clean", [f"− {F['attempted']:,} 'attempted'", f"− {F['naninf']:,} NaN or infinite", f"− {F['dup']:,} duplicates", f"= {F['clean']:,} kept"], "src/data.py"),
        ("3  Common features", [f"{F['n_candidates']} columns in both", "not constant, benign", "ranges compatible:", f"{F['n_flow']} flow features kept"], "src/data.py"),
        ("4  Host behaviour", [f"+ {F['n_host']} features:", "5 statistics x 2 windows", "(60 s, 300 s) x per host,", "per host pair; past only"], "src/features.py"),
        ("5  Six organisations", ["benign split by source", "host, then by time", "attacks: early half train,", "late half test"], "src/partitions.py"),
        ("6  Own scaling", ["sign(x) · log(1 + |x|)", "z-score with the member's", "OWN benign mean and std", "clip to ± 10"], "src/models.py"),
        ("7  Model input", [f"{F['n_in']} numbers per flow", "never given to a model:", "IP addresses, source port,", "flow ID, timestamp"], "src/models.py"),
    ]
    w, gap = 1.5, 0.19
    for i, (t, body, code) in enumerate(steps):
        x = 0.12 + i * (w + gap)
        box(ax, x, 0.72, w, bh(4, 7.7, 8.6), t, body, fc=PINK if i == 5 else ("white" if i < 6 else INK), ec=RED if i == 5 else INK, size=7.7, tsize=8.6)
        tag(ax, x + w / 2, 0.55, code, DIM, 7.2, "center")
        if i:
            arrow(ax, x - gap + 0.01, 1.4, x - 0.01, 1.4, INK, 1.2)
    ax.text(0.12, 2.52, "From public datasets to the numbers each member's model sees", fontsize=10.5, fontweight="bold")
    ax.text(0.12, 0.2, "Step 6 is done by each organisation with its own statistics; they are never shared. Steps 1-5 simulate what each organisation's own flow meter would give it.",
            fontsize=7.8, color=DIM)
    return fig


# ------------------------------------------------------------------ 3. how flows are split
def partition(F):
    fig, ax = canvas(12, 4.3)
    ax.text(0.15, 4.05, "How each organisation's flows are split (no flow is used for two purposes; tests are later in time than training)", fontsize=10.5, fontweight="bold")
    x0, W = 2.3, 9.5
    # benign
    ax.text(0.15, 3.45, "Benign flows", fontweight="bold", fontsize=9.2); ax.text(0.15, 3.2, "of one organisation", fontsize=8, color=DIM)
    ax.add_patch(Rectangle((x0, 3.05), W * .6, 0.5, fc=BLUE, ec="white"))
    ax.text(x0 + W * .3, 3.3, "first 60% in time: TRAIN (at most 100,000)", color="white", ha="center", va="center", fontsize=8.6, fontweight="bold")
    for k in range(40):
        ax.add_patch(Rectangle((x0 + W * .6 + k * W * .4 / 40, 3.05), W * .4 / 40, 0.5, fc=AMBER if k % 2 == 0 else GREY, ec="white", lw=.4))
    ax.text(x0 + W * .8, 2.85, "last 40%: 40 blocks, alternating", ha="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((x0 + W * .63, 2.5), 0.16, 0.16, fc=AMBER)); ax.text(x0 + W * .63 + 0.22, 2.58, "calibration (30,000)", fontsize=8, va="center")
    ax.add_patch(Rectangle((x0 + W * .83, 2.5), 0.16, 0.16, fc=GREY)); ax.text(x0 + W * .83 + 0.22, 2.58, "test (30,000)", fontsize=8, va="center")
    ax.text(x0, 2.58, "Benign hosts are dealt to the members of a network in turn (largest first): no two members share a benign host.", fontsize=7.9, color=DIM, va="center")
    # attacks
    ax.text(0.15, 1.85, "Attack flows", fontweight="bold", fontsize=9.2); ax.text(0.15, 1.6, "of one family and sub-type", fontsize=8, color=DIM)
    ax.add_patch(Rectangle((x0, 1.45), W * .5, 0.5, fc=RED, ec="white"))
    ax.add_patch(Rectangle((x0 + W * .5, 1.45), W * .5, 0.5, fc="#7e8590", ec="white"))
    ax.text(x0 + W * .25, 1.7, "early half in time", color="white", ha="center", va="center", fontsize=8.6, fontweight="bold")
    ax.text(x0 + W * .75, 1.7, "late half in time", color="white", ha="center", va="center", fontsize=8.6, fontweight="bold")
    ax.text(x0 + W * .25, 1.2, "TRAIN data of the members that own the family,", ha="center", fontsize=8)
    ax.text(x0 + W * .25, 0.98, "dealt in blocks of 200 flows (at most 20,000 each)", ha="center", fontsize=8)
    ax.text(x0 + W * .25, 0.72, "its first 5,000 flows: the first victim's pool", ha="center", fontsize=8, color=RED)
    ax.text(x0 + W * .75, 1.2, "TEST data of EVERY member of the network,", ha="center", fontsize=8)
    ax.text(x0 + W * .75, 0.98, "dealt in blocks of 200 flows (smaller for small families)", ha="center", fontsize=8)
    ax.text(x0 + W * .75, 0.72, "so every member can be tested on every family", ha="center", fontsize=8)
    ax.text(0.15, 0.25, "Each sub-type (for example DoS Hulk, DDoS, FTP-Patator) is cut at its own median time, so the training and test halves hold the same attack variants. "
            "A hidden family is removed from every member's TRAIN rows only.", fontsize=7.8, color=DIM)
    return fig


# ------------------------------------------------------------------ 4. the two-layer detector (design 1)
def detector(F):
    fig, ax = canvas(12, 4.45)
    ax.text(0.15, 4.25, f"The shared model: one network with two heads ({F['n_params']:,} parameters, the only thing members exchange)", fontsize=10.5, fontweight="bold")
    y1, y2, hb = 3.0, 0.35, 0.8
    box(ax, 0.15, 1.6, 1.35, bh(3, 8), "Flow x", [f"{F['n_in']} numbers", f"{F['n_flow']} flow", f"{F['n_host']} host behaviour"], fc=SOFT, size=8)
    ax.text(1.8, y1 + hb + 0.13, f"LAYER 1 · classifier (MLP) · names known families · {F['n_clf']:,} parameters", fontsize=8.2, color=BLUE, fontweight="bold", fontfamily=MONO["family"])
    ax.text(1.8, y2 + hb + 0.13, f"LAYER 2 · autoencoder · flags the unknown · {F['n_ae']:,} parameters", fontsize=8.2, color=RED, fontweight="bold", fontfamily=MONO["family"])
    L1 = [("Linear", f"{F['n_in']} → 64", "ReLU"), ("Linear", "64 → 32", "ReLU"), ("Linear", "32 → 10", "logits"), ("Softmax", "10 classes", "P(benign)")]
    L2 = [("Linear", f"{F['n_in']} → 32", "ReLU"), ("Linear", "32 → 8", "bottleneck"), ("Linear", "8 → 32", "ReLU"), ("Linear", f"32 → {F['n_in']}", "x̂")]
    for row, y, col, fc in ((L1, y1, BLUE, LBLUE), (L2, y2, RED, PINK)):
        for i, (t, a, b) in enumerate(row):
            x = 1.8 + i * 1.32; box(ax, x, y, 1.12, hb, t, [a, b], fc=fc, ec=col, size=7.8, tsize=8.6)
            if i:
                arrow(ax, x - 0.2, y + hb / 2, x - 0.01, y + hb / 2, col, 1.1)
        arrow(ax, 1.5, 2.05, 1.79, y + hb / 2, INK, 1.1)
    for y, col, t, b in ((y1, BLUE, "Score s1", "1 − P(benign)"), (y2, RED, "Score s2", "mean (x̂ − x)²")):
        box(ax, 7.2, y, 1.6, hb, t, [b], fc="white", ec=col, size=8); arrow(ax, 6.92, y + hb / 2, 7.19, y + hb / 2, col, 1.1)
    for y, t, b in ((y1, "s1 > τ1 ?", "τ1 at α/2 = 0.5%"), (y2, "s2 > τ2 ?", "τ2 at α/2 = 0.5%")):
        box(ax, 9.1, y, 1.35, hb, t, [b], fc="white", ec=INK, size=7.8); arrow(ax, 8.8, y + hb / 2, 9.09, y + hb / 2)
    box(ax, 10.75, 1.6, 1.1, bh(3, 8), "Alert", ["if either", "layer fires", "(OR)"], fc=INK, size=8)
    elbow(ax, [(10.45, y1 + hb / 2), (10.6, y1 + hb / 2), (10.6, 2.2), (10.74, 2.2)]); elbow(ax, [(10.45, y2 + hb / 2), (10.6, y2 + hb / 2), (10.6, 1.9), (10.74, 1.9)])
    box(ax, 1.8, 1.55, 5.12, bh(4, 7.8, 8.6), "Training loss of one flow (both heads at once)", [
        "ℓ = w_y · CE(logits, y)  +  [y = benign] · mean (x̂ − x)²",
        "class weight w_c = √( N / (n_c · classes present) )",
        "Adam, learning rate 2·10⁻³, batch 512, one pass per round",
        "Layer 2 learns only normal traffic: no attack label in its loss"], fc="white", ec=GREY, size=7.8, tsize=8.6)
    box(ax, 7.2, 1.55, 3.25, bh(4, 7.8, 8.6), "Thresholds: conformal calibration", [
        "τ = k-th smallest of n benign scores", "k = ⌈(n + 1)(1 − α)⌉, n = 30,000", "set by each member on its own", "calibration flows, never shared"], fc="white", ec=GREY, size=7.8, tsize=8.6)
    return fig


# ------------------------------------------------------------------ 5. four detector designs
def designs(F):
    fig, ax = canvas(12, 4.0); ax.set_ylim(0.55, 4.55)
    ax.text(0.15, 4.33, "Four detector designs: what each member does with the shared model (all keep a 1% false-alarm budget)", fontsize=10.5, fontweight="bold")
    D = [("Design 1 · OrgDetector", "experiments 1 to 7", ["shared model, Layer 1 and Layer 2", "one threshold per layer", "alert if either fires"],
          [("Layer 1", .5, BLUE), ("Layer 2", .5, RED)], "A report helped one attack only, and members named known attacks worse after sharing."),
         ("Design 2 · Detector2", "experiment 8, first fixes", ["design 1, plus an alarm for the", "attack that was reported:", "logit(reported) − logit(benign)"],
          [("Layer 1", .4, BLUE), ("reported", .1, AMBER), ("Layer 2", .5, RED)], "Naming of known attacks was still behind training alone."),
         ("Design 3 · Detector3", "experiment 8, runs 11-13", ["design 2, plus the member's own", "large model (never shared): it", "raises alarms and names attacks"],
          [("Layer 1", .35, BLUE), ("reported", .1, AMBER), ("own", .05, GREEN), ("Layer 2", .5, RED)], "Each part had its own slice of the budget, so attacks near the threshold (fuzzers) paid for the split."),
         ("Design 4 · EvidenceDetector", "experiment 9, the final system", ["five scores become p-values,", "weighted -log p are added up,", "ONE threshold on the sum"],
          [("one threshold on the summed evidence", 1.0, INK)], "Final: every family gains 21 to 79 points over training alone on average.")]
    w = 2.83
    for i, (t, used, body, bud, why) in enumerate(D):
        x = 0.15 + i * (w + 0.13); last = i == 3
        box(ax, x, 0.62, w, 3.48, None, (), fc=PINK if last else "white", ec=RED if last else INK, lw=1.4 if last else 1.1)
        ax.text(x + 0.12, 3.85, t, fontweight="bold", fontsize=9.6, zorder=5); tag(ax, x + 0.12, 3.6, used.upper(), RED if last else DIM, 7.3)
        for k, b in enumerate(body):
            ax.text(x + 0.12, 3.3 - k * 0.22, b, fontsize=8.2, zorder=5)
        ax.text(x + 0.12, 2.5, "Alarm budget of 1% (false alarms)", fontsize=7.8, color=DIM, zorder=5)
        xx = x + 0.12; bw = w - 0.24
        for name, s, col in bud:
            ax.add_patch(Rectangle((xx, 1.95), bw * s, 0.42, fc=col, ec="white", lw=1, zorder=4))
            big = s >= .3
            if big:
                ax.text(xx + bw * s / 2, 2.16, name, color="white", fontsize=7.8, ha="center", va="center", fontweight="bold", zorder=5)
            ax.text(xx + bw * s / 2, 1.8 if (big or name != "own") else 1.62, (f"{s:.2g}%" if s < 1 else "1%") + ("" if big else f" {name}"), fontsize=7.0, ha="center", va="center", color=DIM, zorder=5)
            xx += bw * s
        ax.text(x + 0.12, 1.45, "Why the next design" if not last else "Result", fontsize=7.8, color=DIM, zorder=5)
        words, line, ly = why.split(), "", 1.2
        for wd in words:
            if len(line + " " + wd) > 40:
                ax.text(x + 0.12, ly, line.strip(), fontsize=8.1, zorder=5); ly -= 0.22; line = ""
            line += " " + wd
        ax.text(x + 0.12, ly, line.strip(), fontsize=8.1, zorder=5)
        if i < 3:
            arrow(ax, x + w + 0.005, 2.16, x + w + 0.125, 2.16, INK, 1.2, head=6)
    return fig


# ------------------------------------------------------------------ 6. the final detector in detail
def evidence(F):
    fig, ax = canvas(12, 4.15)
    ax.text(0.15, 3.95, "Design 4, the final detector of one member: add up the evidence, spend the 1% once", fontsize=10.5, fontweight="bold")
    box(ax, 0.15, 2.05, 2.55, 1.6, "Shared model", ["the last 3 released versions,", "score = mean of the three", "(already sent: no extra", "privacy cost)"], fc=LBLUE, ec=BLUE, size=7.9, valign="center")
    box(ax, 0.15, 0.15, 2.55, 1.6, "Member's own model", ["same two-head network,", "trained alone, 10 passes", "on its own data only;", "never shared"], fc=SOFT, ec=INK, size=7.9, valign="center")
    S = [("shared 1", "logsumexp(attack logits) − benign logit", "1", 3.35), ("shared 2", "reconstruction error", "1", 2.85), ("reported", "logit(reported) − benign logit", "2", 2.35),
         ("own 1", "logsumexp(attack logits) − benign logit", "1", 1.3), ("own 2", "reconstruction error", "1", 0.6)]
    for name, what, wt, y in S:
        box(ax, 3.05, y - 0.22, 3.05, 0.44, None, (), fc="white", ec=AMBER if name == "reported" else GREY, lw=1)
        ax.text(3.15, y + 0.07, name, fontweight="bold", fontsize=8.3, va="center", zorder=5); ax.text(3.15, y - 0.11, what, fontsize=7.3, color=DIM, va="center", zorder=5)
        ax.text(5.98, y, f"w = {wt}", fontsize=8, ha="right", va="center", color=AMBER if wt == "2" else INK, fontweight="bold", zorder=5)
        arrow(ax, 2.7, y, 3.04, y, BLUE if y > 2 else INK, 1)
        arrow(ax, 6.1, y, 6.6, 1.95, GREY, .9)
    hh = bh(4, 7.8)
    box(ax, 6.62, 1.95 - hh / 2, 1.85, hh, "p-value", ["share of benign", "calibration flows", "(half A) that score", "at least as high"], fc="white", size=7.8)
    box(ax, 8.72, 1.95 - hh / 2, 1.55, hh, "Evidence", ["E = Σ w · (−log p)", "", "large E = rare", "for normal traffic"], fc="white", size=7.8)
    box(ax, 10.5, 1.95 - hh / 2, 1.38, hh, "Alert", ["if E > τ", "τ: conformal on", "half B, α = 1%"], fc=INK, size=7.8)
    arrow(ax, 8.47, 1.95, 8.71, 1.95); arrow(ax, 10.27, 1.95, 10.49, 1.95)
    box(ax, 6.62, 0.1, 5.26, bh(2, 7.8, 8.6), "Naming the attack", ["The member's large own model (196 inputs, 256-128-10) gives the family of an alert.",
                                                       "It uses the member's own rank statistics, so it is never shared."], fc=SOFT, ec=GREY, size=7.8, tsize=8.6)
    box(ax, 6.62, 3.6 - bh(2, 7.8, 8.6), 5.26, bh(2, 7.8, 8.6), "Calibration check", ["New calibration flows are refused if more than 1.5 x the expected share lie above",
                                                           "the threshold of older flows no model trained on; the older detector is kept."], fc=SOFT, ec=GREY, size=7.8, tsize=8.6)
    return fig


# ------------------------------------------------------------------ 7. the own model
def own_model(F):
    fig, ax = canvas(12, 2.75)
    ax.text(0.15, 2.52, "The member's own model for naming known attacks (design 3 and design 4): never shared, so it may be larger", fontsize=10.5, fontweight="bold")
    B = [("Scaled flow", [f"{F['n_in']} numbers", "(step 6 of the pipeline)"], SOFT), ("Rank of each value", ["within the member's own", "training data, normal scores,", "clipped to ± 4"], SOFT),
         ("Input", [f"{2 * F['n_in']} numbers", "dropout 0.1"], "white"), ("Linear 256", ["ReLU"], LBLUE), ("Linear 128", ["ReLU"], LBLUE), ("Linear 10", ["softmax:", "family"], LBLUE)]
    xs = [0.15, 0.15, 2.65, 4.45, 6.0, 7.55]
    for i, ((t, body, fc), x) in enumerate(zip(B, xs)):
        y = 1.3 if i != 1 else 0.25
        if i == 0:
            y = 1.3
        box(ax, x, y, 2.15 if i < 2 else 1.4, 0.95 if i < 2 else 1.05, t, body, fc=fc, ec=BLUE if fc == LBLUE else INK, size=7.7, tsize=8.6)
    elbow(ax, [(2.3, 1.77), (2.47, 1.77), (2.47, 1.8), (2.64, 1.8)]); elbow(ax, [(2.3, 0.72), (2.47, 0.72), (2.47, 1.6), (2.64, 1.6)])
    for x in (4.05, 5.85, 7.4):
        arrow(ax, x, 1.82, x + 0.14 if x != 4.05 else 4.44, 1.82)
    box(ax, 9.25, 2.25 - bh(6, 7.7, 8.6), 2.6, bh(6, 7.7, 8.6), "Training", ["AdamW, learning rate 2·10⁻³,", "weight decay 10⁻², cosine decay,", "30 passes, batch 512,", "class-weighted cross-entropy", "Compared with XGBoost", "trained on the same rows"], fc="white", ec=GREY, size=7.7, tsize=8.6)
    return fig


# ------------------------------------------------------------------ 8. one federated round
def fl_round(F):
    fig, ax = canvas(12, 7.7); ax.set_ylim(-1.1, 6.6)
    ax.text(0.15, 6.4, "One federated round r, as it runs in src/federated.py and src/improve.py (members of one network shown)", fontsize=10.5, fontweight="bold")
    lanes = [("Coordinator", 1.55), ("Member A", 4.85), ("Member B", 7.45), ("Member C", 10.05)]
    for n, x in lanes:
        box(ax, x - 0.75, 5.7, 1.5, 0.42, None, (), fc=INK if n == "Coordinator" else "white")
        ax.text(x, 5.91, n, ha="center", va="center", fontweight="bold", color="white" if n == "Coordinator" else INK, fontsize=9, zorder=5)
        ax.plot([x, x], [-1.05, 5.7], color=GREY, lw=1, ls=(0, (3, 3)), zorder=1)
    yc = 5.35
    for _, x in lanes[1:]:
        arrow(ax, 1.55, yc, x - 0.03, yc, INK, 1)
    ax.text(3.2, yc + 0.15, f"1  global model g_r ({F['n_params']:,} numbers)", fontsize=8.2, ha="center", bbox=dict(fc="white", ec="none", pad=1))
    h2, h3, h4 = bh(4, 7.4, 8.2), bh(1, 7.4, 8.2), bh(2, 7.4, 8.2)
    steps = [("2  local training", ["1 pass over its own flows", "+ confirmed report if r > 6", "Adam 2·10⁻³, batch 512", "(or DP-SGD: clip, add noise)"], 5.15 - h2),
             ("3  update", ["Δ = w − g_r"], 5.0 - h2 - h3), ("4  sign", ["σ = Ed25519(private key,", "id ‖ r ‖ Δ)"], 4.85 - h2 - h3 - h4)]
    hs = dict(zip("234", (h2, h3, h4)))
    for t, body, y in steps:
        for _, x in lanes[1:]:
            box(ax, x - 1.1, y, 2.2, hs[t[0]], t, body, fc=LBLUE if t.startswith("2") else "white", ec=BLUE if t.startswith("2") else INK, size=7.4, tsize=8.2)
            if not t.startswith("2"):
                arrow(ax, x, y + hs[t[0]] + 0.14, x, y + hs[t[0]], INK, .9, head=5)
    yy = steps[2][2] - 0.28
    for _, x in lanes[1:]:
        arrow(ax, x - 0.03, yy, 3.02, yy - 0.06, RED, 1.2)
    ax.text(3.9, yy + 0.15, f"5  (Δ, σ): {F['msg_bytes']:,} + 64 bytes", fontsize=8.2, ha="left", color=RED, bbox=dict(fc="white", ec="none", pad=1))
    hc, hg, ha = bh(4, 7.4, 8.2), bh(5, 7.4, 8.2), bh(2, 7.4, 8.2)
    y6 = yy + 0.25 - hc
    cs = [("6  check", ["signature valid with the member's", "public key? round r newer than", "its last accepted round?", "no: dropped (forged, altered, replayed)"], y6, hc),
          ("7  Guard (repaired, final system)", ["drop a member whose update is more", "than 5 x the median size, or that makes", "every other member call its own normal", "flows attacks (cross-entropy > 0.8)", "dropped members stay out"], y6 - 0.15 - hg, hg),
          ("8  aggregate (FedAvg)", ["g_r+1 = g_r + Σ n_m Δ_m / Σ n_m", "n_m = training flows of member m"], y6 - 0.3 - hg - ha, ha)]
    for t, body, y, h in cs:
        box(ax, 0.12, y, 2.9, h, t, body, fc=LBLUE if t.startswith("8") else "white", ec=BLUE if t.startswith("8") else INK, size=7.4, tsize=8.2)
    for i in range(2):
        arrow(ax, 1.55, cs[i][2], 1.55, cs[i + 1][2] + cs[i + 1][3], INK, .9, head=5)
    yb = cs[2][2] + 0.25
    for _, x in lanes[1:]:
        arrow(ax, 3.03, yb, x - 0.03, yb, INK, 1, ls=(0, (3, 2)))
    ax.text(6.4, yb + 0.17, "9  g_r+1 sent to every member; the next round starts", fontsize=8.2, ha="center", bbox=dict(fc="white", ec="none", pad=1))
    return fig


# ------------------------------------------------------------------ 9. rounds and the immunity protocol
def fl_timeline(F):
    fig, ax = canvas(12, 4.1)
    ax.text(0.15, 3.88, f"Ten rounds of federated training ({C.ROUNDS_PRE} before the attack is reported, {C.ROUNDS_POST} after) and the immunity test", fontsize=10.5, fontweight="bold")
    x0, cw = 2.2, 0.92
    rows = [("With the report", 2.95), ("Control arm", 2.3), ("Final system", 1.65)]
    for name, y in rows:
        ax.text(0.15, y + 0.22, name, fontweight="bold", fontsize=8.8, va="center")
    for r in range(10):
        x = x0 + r * cw
        ax.text(x + cw / 2 - 0.04, 3.58, f"round {r + 1}", ha="center", fontsize=7.8, color=DIM)
        pre = r < C.ROUNDS_PRE
        for name, y in rows:
            fc = SOFT if pre else (RED if name == "With the report" else ("#7e8590" if name == "Control arm" else (BLUE if r >= 7 else RED)))
            ax.add_patch(FancyBboxPatch((x, y), cw - 0.08, 0.44, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec="none"))
            txt = "own data" if pre else {"With the report": "+ report", "Control arm": "no report", "Final system": "released" if r >= 7 else "+ report"}[name]
            ax.text(x + cw / 2 - 0.04, y + 0.22, txt, ha="center", va="center", fontsize=7.4, color=INK if pre else "white")
    xr = x0 + C.ROUNDS_PRE * cw - 0.04
    ax.plot([xr, xr], [1.5, 3.5], color=RED, lw=1.6); ax.text(xr, 3.75, "the first victim confirms the attack", color=RED, ha="center", fontsize=8, fontweight="bold")
    ax.text(x0 + 9 * cw + 0.4, 1.4, "the last three released models are used", ha="right", fontsize=7.6, color=BLUE)
    ax.text(0.15, 1.15, "Report: about 200 confirmed flows of the hidden family, spread over the victim's incident, repeated (at most 50 copies) until they are about 10% of its training rows.",
            fontsize=7.8, color=DIM)
    steps = [("Hide", "family removed from every training set"), ("Before", "test the other members"), ("Hit", "one member meets the attack"),
             ("Update", "rounds 7-10, no traffic shared"), ("After", "test the same members again")]
    for i, (t, b) in enumerate(steps):
        x = 0.15 + i * 2.38
        box(ax, x, 0.08, 2.18, 0.8, t, [b], fc=PINK if t == "Hit" else "white", ec=RED if t == "Hit" else INK, size=7.6, tsize=8.8)
        if i:
            arrow(ax, x - 0.19, 0.48, x - 0.01, 0.48)
    return fig


# ------------------------------------------------------------------ 10. inside one organisation (node)
def node_internals(F):
    fig, ax = canvas(12, 6.0)
    ax.text(0.15, 5.78, "Inside one organisation (node): every component, and the only two things that cross its boundary", fontsize=10.5, fontweight="bold")
    box(ax, 0.15, 0.15, 9.55, 5.35, None, (), fc="#fcfcfd", ec=RED, dashed=True, lw=1.2, z=1)
    tag(ax, 0.3, 5.32, "ORGANISATION BOUNDARY: NOTHING INSIDE LEAVES IT", RED, 7.8, weight="bold")
    h1, h2 = bh(2, 7.8, 8.8), bh(3, 7.8, 8.8)
    B = dict(
        meter=(0.35, 4.25, 2.0, h1, "Flow meter", ["CICFlowMeter records", "of its own traffic"], SOFT),
        feat=(2.6, 4.25, 2.0, h1, "Feature builder", [f"{F['n_flow']} flow + {F['n_host']} host features", "windows look back only"], "white"),
        scale=(4.85, 4.25, 2.1, h1, "Scaler", ["own benign mean and std", "signed log, clip ± 10"], PINK),
        split=(7.2, 4.25, 2.15, h1, "Splits", ["train · calibration", "· live / test"], "white"),
        cal=(0.35, 2.3, 2.0, h2, "Thresholds", ["conformal, on its own", "30,000 calibration flows,", "checked before use"], "white"),
        own=(2.6, 2.3, 2.0, h2, "Own models", ["two-head, trained alone;", "large namer (196 inputs);", "never shared"], SOFT),
        train=(4.85, 2.3, 2.1, h2, "Local trainer", ["1 pass per round, Adam,", "or DP-SGD with", "clipping and noise"], LBLUE),
        sign=(7.2, 2.3, 2.15, h2, "Signer", ["Ed25519 private key", "signs id ‖ round ‖ Δ", "(key never leaves)"], PINK),
        det=(0.35, 0.4, 2.0, h2, "Detector", ["shared + own scores", "→ evidence → alert", "1% false alarms"], INK),
        out=(2.6, 0.4, 2.0, h2, "Alert", ["0-100 risk score, label:", "known family /", "suspicious / benign"], "white"),
        rep=(4.85, 0.4, 2.1, h2, "Analyst report", ["confirms alerts; flows", "of a new attack join", "the training data"], "white"),
    )
    for k, (x, y, w, h, t, body, fc) in B.items():
        box(ax, x, y, w, h, t, body, fc=fc, ec=RED if fc == PINK else (BLUE if fc == LBLUE else INK), size=7.8, tsize=8.8)
    yr = 4.25 + h1 / 2
    for x in (2.35, 4.6, 6.95):
        arrow(ax, x, yr, x + 0.24, yr)
    t2 = 2.3 + h2
    elbow(ax, [(7.6, 4.25), (7.6, 4.05), (5.9, 4.05), (5.9, t2)]); ax.text(6.75, 4.12, "train rows", fontsize=7.2, color=DIM, ha="center")
    elbow(ax, [(8.1, 4.25), (8.1, 3.97), (1.35, 3.97), (1.35, t2)]); ax.text(4.2, 4.04, "calibration flows", fontsize=7.2, color=DIM, ha="center")
    elbow(ax, [(8.6, 4.25), (8.6, 3.89), (0.25, 3.89), (0.25, 1.1), (0.34, 1.1)]); ax.text(0.3, 2.05, "live flows", fontsize=7.2, color=DIM, rotation=90, ha="center", va="center", bbox=dict(fc="#fcfcfd", ec="none", pad=1))
    arrow(ax, 1.35, 2.29, 1.35, 0.4 + h2 + 0.01); arrow(ax, 3.0, 2.29, 2.2, 0.4 + h2 + 0.01)
    arrow(ax, 2.35, 0.4 + h2 / 2, 2.59, 0.4 + h2 / 2); arrow(ax, 4.6, 0.4 + h2 / 2, 4.84, 0.4 + h2 / 2)
    arrow(ax, 5.6, 0.4 + h2, 5.6, 2.29); ax.text(5.5, 2.0, "report", fontsize=7.2, color=DIM, ha="right")
    arrow(ax, 6.95, 2.3 + h2 / 2, 7.19, 2.3 + h2 / 2); ax.text(7.07, 2.3 + h2 / 2 + 0.17, "Δ", fontsize=9, ha="center", fontweight="bold")
    box(ax, 10.15, 2.3, 1.7, h2, "Coordinator", ["checks, combines,", "sends back g"], fc=INK, size=7.8, tsize=8.8)
    arrow(ax, 9.35, 2.3 + h2 * .7, 10.14, 2.3 + h2 * .7, RED, 1.6); ax.text(9.75, 2.3 + h2 * .7 + 0.18, "OUT: signed Δ", color=RED, fontsize=7.8, fontweight="bold", ha="center")
    elbow(ax, [(11.0, 2.29), (11.0, 1.95), (6.5, 1.95), (6.5, 2.29)], INK, 1.2, ls=(0, (3, 2)))
    ax.text(10.95, 1.75, "IN: shared model g", fontsize=7.8, fontweight="bold", ha="right")
    ax.text(10.95, 1.53, "→ trainer, and → detector", fontsize=7.4, color=DIM, ha="right")
    elbow(ax, [(6.5, 1.95), (6.5, 1.85), (2.5, 1.85), (2.0, 1.85), (2.0, 0.4 + h2 + 0.01)], INK, 1.0, ls=(0, (3, 2)))
    return fig


# ------------------------------------------------------------------ 11. inside the coordinator
def coordinator(F):
    fig, ax = canvas(12, 2.8)
    ax.text(0.15, 2.58, "Inside the coordinator: what happens to every update it receives", fontsize=10.5, fontweight="bold")
    S = [("Inbox", ["(member, round,", "Δ, signature)"], "white", None),
         ("1 Signature", ["Ed25519 verify with", "the member's public", "key"], "white", "forged or altered"),
         ("2 Round", ["round must be newer", "than the member's", "last accepted round"], "white", "replayed"),
         ("3 Size test", ["‖Δ‖ ≤ 5 x the", "median of this round", "(repaired system)"], "white", "scaled update"),
         ("4 Harm test", ["with Δ applied, others'", "normal flows called", "attacks? CE > 0.8"], "white", "reversed or flipped"),
         ("5 Combine", ["FedAvg weighted by", "flows; also: clip,", "median, Multi-Krum"], LBLUE, None),
         ("6 Release", ["g_r+1 to every", "member; versions", "are kept"], INK, None)]
    w = 1.55
    for i, (t, body, fc, rej) in enumerate(S):
        x = 0.15 + i * (w + 0.15)
        box(ax, x, 1.2, w, bh(3, 7.6, 8.8), t, body, fc=fc, ec=BLUE if fc == LBLUE else INK, size=7.6, tsize=8.8)
        if i:
            arrow(ax, x - 0.14, 1.2 + bh(3, 7.6, 8.8) / 2, x - 0.01, 1.2 + bh(3, 7.6, 8.8) / 2)
        if rej:
            arrow(ax, x + w / 2, 1.19, x + w / 2, 0.72, RED, 1.1)
            ax.text(x + w / 2, 0.55, "dropped:", color=RED, fontsize=7.4, ha="center"); ax.text(x + w / 2, 0.33, rej, color=RED, fontsize=7.6, ha="center", fontweight="bold")
    ax.text(0.15, 0.1, "Steps 1, 2, 5 and 6 run in every experiment. Steps 3 and 4 (the Guard) run in the repaired and final systems; the harm test uses 4,000 normal flows of each member.",
            fontsize=7.6, color=DIM)
    return fig


# ------------------------------------------------------------------ 12. threats and defences
def threats(F):
    fig, ax = canvas(12, 4.6)
    ax.text(0.15, 4.38, "Five attackers, where each one strikes, and the defence that answers it", fontsize=10.5, fontweight="bold")
    T = [("External attacker", "a new attack family", "member's detector", "Layer 2, host behaviour, shared model", "availability, integrity"),
         ("Curious coordinator", "rebuilds flows from updates", "the update Δ", "DP-SGD noise, ε = 3, δ = 10⁻⁵", "confidentiality"),
         ("Impostor", "forges, alters, replays", "the message", "Ed25519 signature + round number", "authenticity, integrity"),
         ("Malicious member", "reversed, 20x, wrong labels", "the shared model", "Guard: size and harm tests; robust average", "integrity"),
         ("Threshold poisoner", "attack flows in calibration", "member's threshold", "check against older trusted flows", "integrity, availability")]
    ax.text(0.2, 3.95, "ATTACKER", fontsize=7.6, color=DIM, fontfamily=MONO["family"]); ax.text(3.3, 3.95, "TARGET", fontsize=7.6, color=DIM, fontfamily=MONO["family"])
    ax.text(6.0, 3.95, "DEFENCE", fontsize=7.6, color=DIM, fontfamily=MONO["family"]); ax.text(10.0, 3.95, "OBJECTIVE", fontsize=7.6, color=DIM, fontfamily=MONO["family"])
    for i, (a, how, tgt, d, obj) in enumerate(T):
        y = 3.2 - i * 0.74
        box(ax, 0.15, y, 2.75, 0.6, None, (), fc=PINK, ec=RED); ax.text(0.27, y + 0.4, a, fontweight="bold", fontsize=8.6, va="center"); ax.text(0.27, y + 0.18, how, fontsize=7.6, va="center", color=DIM)
        box(ax, 3.25, y, 2.3, 0.6, None, (), fc="white", ec=INK); ax.text(4.4, y + 0.3, tgt, fontsize=8.3, va="center", ha="center")
        box(ax, 5.9, y, 3.85, 0.6, None, (), fc=LBLUE, ec=BLUE); ax.text(6.02, y + 0.3, d, fontsize=8.2, va="center")
        ax.text(10.0, y + 0.3, obj, fontsize=8.2, va="center")
        arrow(ax, 2.91, y + 0.3, 3.24, y + 0.3, RED, 1.2); arrow(ax, 5.89, y + 0.3, 5.56, y + 0.3, BLUE, 1.2)
    return fig


# ------------------------------------------------------------------ 13. DP-SGD inside a member
def dp(F):
    from .improve import NOISE_OLD, NOISE_NEW
    fig, ax = canvas(12, 2.45)
    ax.text(0.15, 2.23, "Differential privacy inside a member (DP-SGD): what makes an update unreadable", fontsize=10.5, fontweight="bold")
    S = [("Sample a batch", ["each flow joins with", "probability batch / n"]), ("Gradient per flow", ["g_i for every flow i", "(exact, in one pass)"]),
         ("Clip", ["g_i · min(1, C / ‖g_i‖)", "no flow counts more than C"]), ("Add noise", ["Σ g_i + N(0, σ²C²)", "σ from the RDP accountant"]),
         ("Step", ["divide by the batch,", "Adam step"]), ("Update Δ", ["is (ε, δ)-private for", "each training record"])]
    w = 1.78
    for i, (t, body) in enumerate(S):
        x = 0.15 + i * (w + 0.2)
        box(ax, x, 1.05, w, bh(2, 7.6, 8.8), t, body, fc=LBLUE if i in (2, 3) else "white", ec=BLUE if i in (2, 3) else INK, size=7.6, tsize=8.8)
        if i:
            arrow(ax, x - 0.19, 1.05 + bh(2, 7.6, 8.8) / 2, x - 0.01, 1.05 + bh(2, 7.6, 8.8) / 2)
    ax.text(0.15, 0.7, f"First setting (experiments 5 and 7): ε = {NOISE_OLD['eps']}, C = {NOISE_OLD['clip']:g}, batch {NOISE_OLD['bs']}, learning rate {NOISE_OLD['lr']:g}.", fontsize=8.2)
    ax.text(0.15, 0.45, f"Final setting (experiments 8 and 9): ε = {NOISE_NEW['eps']}, C = {NOISE_NEW['clip']:g}, batch {NOISE_NEW['bs']:,}, learning rate {NOISE_NEW['lr']:g}, the last {NOISE_NEW['last']} released models averaged. δ = 10⁻⁵ in both.",
            fontsize=8.2)
    ax.text(0.15, 0.18, "ε covers all ten rounds of local training of one run. The class weights come from exact label counts, which the accountant does not cover (decision 37).", fontsize=7.6, color=DIM)
    return fig


# ------------------------------------------------------------------ 14. signed message format
def message(F):
    fig, ax = canvas(12, 2.3)
    ax.text(0.15, 2.08, "What a member actually sends in one round: the signed message", fontsize=10.5, fontweight="bold")
    n = F["n_params"] * 4
    parts = [("member id", "1 byte, e.g. 'A'", 1.2, SOFT), ("round", "4 bytes, big-endian", 1.5, SOFT), (f"update Δ: {F['n_params']:,} float32", f"{n:,} bytes, little-endian", 5.2, LBLUE),
             ("signature", "64 bytes, Ed25519", 1.6, PINK)]
    x = 0.15
    for t, b, w, fc in parts:
        box(ax, x, 0.85, w, 0.85, t, [b], fc=fc, ec=RED if fc == PINK else (BLUE if fc == LBLUE else INK), size=7.8, tsize=8.8); x += w + 0.06
    ax.annotate("", xy=(0.15, 0.7), xytext=(8.11, 0.7), arrowprops=dict(arrowstyle="|-|", color=DIM, lw=1))
    ax.text(4.13, 0.5, f"signed bytes: {F['msg_bytes']:,}", ha="center", fontsize=8, color=DIM)
    box(ax, 10.3, 0.85, 1.55, 0.85, "Coordinator", ["verify(pk, sig, bytes)", "and round > last"], fc=INK, size=7.4, tsize=8.6)
    arrow(ax, 9.86, 1.27, 10.29, 1.27, RED, 1.3)
    ax.text(0.15, 0.17, "Changing one bit of the id, the round or any number of Δ makes the signature invalid. Flows, labels and thresholds are not in the message.", fontsize=7.8, color=DIM)
    return fig


# ------------------------------------------------------------------ 15. the six nodes' data
def nodes(F):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.32))
    fams = ["dos", "scan", "password", "web", "botnet", "exploits", "fuzzers", "generic", "other"]
    for ax, tab, title in ((axes[0], F["train"], "Training flows of each organisation (attacks only; plus 100,000 benign each)"),
                           (axes[1], F["test"], "Test attack flows of each organisation (plus 30,000 benign each)")):
        left = np.zeros(len(C.ORGS))
        for f in fams:
            v = np.array([tab.loc[o].get(f, 0) for o in C.ORGS], float)
            ax.barh(C.ORGS[::-1], v[::-1], left=left[::-1], color=FAM_COL[f], label=NAMES[f], height=0.62, edgecolor="white", lw=.5)
            left += v
        for i, o in enumerate(C.ORGS[::-1]):
            ax.text(left[::-1][i] + 400, i, f"{int(left[::-1][i]):,}", va="center", fontsize=8)
        ax.set_title(title, fontsize=9.2, loc="left", fontweight="bold"); ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, left.max() * 1.18); ax.tick_params(labelsize=8.5); ax.grid(axis="x", alpha=.25)
        ax.set_yticks(range(6)); ax.set_yticklabels([f"{o}  ({'net 1' if C.ORG_NETWORK[o] == 'cic' else 'net 2'})" for o in C.ORGS[::-1]])
    axes[1].legend(ncol=5, fontsize=7.8, frameon=False, loc="upper center", bbox_to_anchor=(-0.15, -0.12))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.25)
    return fig


ALL = dict(arch_system=system, arch_pipeline=pipeline, arch_partition=partition, arch_detector=detector, arch_designs=designs, arch_evidence=evidence,
           arch_own_model=own_model, arch_fl_round=fl_round, arch_fl_timeline=fl_timeline, arch_node=node_internals, arch_coordinator=coordinator,
           arch_threats=threats, arch_dp=dp, arch_message=message, arch_nodes=nodes)


def draw_all(show=False):
    F = facts(); out = []
    for name, fn in ALL.items():
        fig = fn(F); out.append(save(fig, name))
        if not show:
            plt.close(fig)
    return out
