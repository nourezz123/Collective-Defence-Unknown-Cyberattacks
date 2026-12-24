"""Stages 1-3 of the plan: audit + common features, host behaviour, six organisation partitions."""
import json
import pandas as pd
import config as C
from . import data as D
from .features import add_host_features
from .partitions import build_partitions, manifest, save_partitions


def run_audit(drop_mismatch=True, raw=None):
    cic, a1, ip1 = D.load_network("cic", raw)
    unsw, a2, ip2 = D.load_network("unsw", raw)
    feats, rep = D.common_features(cic, unsw, drop_mismatch)
    keep = C.META + ["sport"] + feats
    D.save_processed(cic[keep], "cic"); D.save_processed(unsw[keep], "unsw")
    audit = pd.DataFrame([a1, a2])
    audit.to_csv(C.RES / "audit.csv", index=False); rep.to_csv(C.RES / "feature_range_report.csv", index=False)
    json.dump(dict(flow=feats), open(C.PROC / "features.json", "w"), indent=1)
    return audit, rep, feats


def run_host_features():
    for net in ("cic", "unsw"):
        df = D.load_processed(net)
        D.save_processed(add_host_features(df), net)


def run_partitions():
    dfs = {n: D.load_processed(n) for n in ("cic", "unsw")}
    parts, hit = build_partitions(dfs)
    save_partitions(parts, hit)
    m = manifest(parts); m.to_csv(C.RES / "partition_manifest.csv", index=False)
    return parts, hit, m
