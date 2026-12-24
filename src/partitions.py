"""Six organisations from two networks, split by time.
Benign flows: split by source host (separate hosts per organisation), then by time: first 60% = train, last 40% = calibration and test in alternating blocks. Attack flows of each family and sub-type: first half in time = 'early', second half = 'late'.
  early -> training data of the organisations that own the family (also the pool the first victim is drawn from)
  late  -> test data, shared round-robin by ALL organisations of the network (so every member can be tested)."""
import numpy as np
import pandas as pd
import config as C


def _round_robin(n, owners, chunk=200):
    """Hand out consecutive blocks of flows to the organisations in turn. The block shrinks for small families so that
    every organisation gets a share (95 web-attack flows would otherwise all land in organisation A)."""
    owners = np.array(owners, dtype=object)
    chunk = max(1, min(chunk, n // (4 * len(owners))))
    return owners[(np.arange(n) // chunk) % len(owners)]


def _cap(df, cap, seed):
    return df if len(df) <= cap else df.sample(cap, random_state=seed)


def build_partitions(dfs: dict, seed=C.SEED):
    parts = {o: [] for o in C.ORGS}
    hit = []
    for net, df in dfs.items():
        orgs = [o for o in C.ORGS if C.ORG_NETWORK[o] == net]
        ben = df[df.family == "benign"]
        order = ben.groupby("src").size().sort_values(ascending=False).index
        host_org = {h: orgs[i % len(orgs)] for i, h in enumerate(order)}
        ben = ben.assign(_org=ben.src.map(host_org))
        for o in orgs:
            g = ben[ben._org == o].sort_values("ts")
            if len(g) < 100:
                raise ValueError(f"organisation {o} has only {len(g)} benign flows; too few hosts to split")
            a = int(.6 * len(g))
            # the first 60% (in time) trains the model. The last 40% is cut into 40 consecutive blocks that alternate between
            # calibration and test, so both come from the SAME period: a contiguous calibration block can be a different traffic
            # regime from the test block (organisation B: median anomaly score 2.3 vs 0.24), which makes the 1% threshold
            # invalid. Test flows are still later than every training flow, so nothing leaks backwards in time.
            tail = g.iloc[a:]; blk = (np.arange(len(tail)) * 40) // max(len(tail), 1)
            for name, part, cap in (("train", g.iloc[:a], C.CAP["benign_train"]),
                                    ("calib", tail[blk % 2 == 0], C.CAP["benign_calib"]),
                                    ("test", tail[blk % 2 == 1], C.CAP["benign_test"])):
                parts[o].append(_cap(part, cap, seed).drop(columns="_org").assign(split=name))
        for fam, fg in df[df.family != "benign"].groupby("family"):
            # cut every sub-type (e.g. DoS Hulk, DDoS, FTP-Patator) at its own median time, so the early half
            # (training / first-victim pool) and the late half (test) contain the same attack variants
            early_l, late_l = [], []
            for _, g in fg.sort_values("ts").groupby("subtype"):
                cut = len(g) // 2
                early_l.append(g.iloc[:cut]); late_l.append(g.iloc[cut:])
            early = pd.concat(early_l).sort_values("ts"); late = pd.concat(late_l).sort_values("ts")
            owners = [o for o in orgs if fam in C.ORG_FAMILIES[o]]
            if fam == "other" or not owners:
                owners = orgs
            hit.append(early.iloc[:C.CAP["hit_pool"]].assign(network=net))
            for part, tgt, split in ((early, owners, "train"), (late, orgs, "test")):
                if len(part) == 0:
                    continue
                part = part.assign(_org=_round_robin(len(part), tgt))
                for o in tgt:
                    parts[o].append(_cap(part[part._org == o], C.CAP["attack"], seed).drop(columns="_org").assign(split=split))
    parts = {o: pd.concat(v, ignore_index=True) for o, v in parts.items()}
    return parts, pd.concat(hit, ignore_index=True)


def manifest(parts):
    rows = []
    for o, df in parts.items():
        t = df.groupby(["split", "family"]).size().rename("flows").reset_index()
        t.insert(0, "org", o); t.insert(1, "network", C.ORG_NETWORK[o]); rows.append(t)
    return pd.concat(rows, ignore_index=True)


def save_partitions(parts, hit):
    for o, df in parts.items():
        df.to_parquet(C.PARTS / f"org_{o}.parquet", index=False)
    hit.to_parquet(C.PARTS / "hitpool.parquet", index=False)


def load_partitions():
    parts = {o: pd.read_parquet(C.PARTS / f"org_{o}.parquet") for o in C.ORGS}
    return parts, pd.read_parquet(C.PARTS / "hitpool.parquet")
