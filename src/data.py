"""Loading, label normalisation, cleaning and the common feature set for both networks."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import config as C


def parse_ts(s: pd.Series) -> pd.Series:
    """Both datasets write day first (e.g. 03/07/2017). Parsing month first silently gives wrong dates."""
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def canon(label: str, network: str):
    """Map a raw label to (family, subtype). 'X - Attempted' flows carry no payload and are dropped."""
    l = str(label).strip().lower()
    if "attempted" in l:
        return "attempted", l
    if l == "benign":
        return "benign", l
    if network == "cic":
        if l == "portscan":
            return "scan", l
        if l == "ddos" or l.startswith("dos"):
            return "dos", l
        if "patator" in l:
            return "password", l
        if l.startswith("web attack"):
            return "web", l
        if l == "bot":
            return "botnet", l
        return "other", l                       # heartbleed, infiltration
    m = {"exploits": "exploits", "fuzzers": "fuzzers", "reconnaissance": "scan",
         "generic": "generic", "dos": "dos"}
    return m.get(l, "other"), l                 # shellcode, backdoor, analysis, worms


def network_files(network: str, raw: Path = None):
    raw = Path(raw or C.RAW)
    if network == "cic":
        return sorted((raw / "cic_corrected").glob("*.csv"))
    return [raw / "unsw" / "CICFlowMeter_out.csv"]


def load_network(network: str, raw: Path = None, chunksize: int = 500_000):
    """Read one network in chunks. Returns (DataFrame, audit dict, ip table)."""
    files = network_files(network, raw)
    if not files:
        raise FileNotFoundError(f"no CSV files found for {network} under {raw or C.RAW}")
    ip_ids, parts = {}, []
    audit = dict(network=network, rows_raw=0, dropped_attempted=0, dropped_bad_time=0,
                 dropped_nan_inf=0, dropped_duplicate=0)
    for f in files:
        for ch in pd.read_csv(f, chunksize=chunksize, encoding="latin-1", low_memory=False,
                              skipinitialspace=True):
            ch.columns = [c.strip() for c in ch.columns]
            audit["rows_raw"] += len(ch)
            lab = ch["Label"].astype(str).str.strip()
            uniq = lab.unique()
            fam_map = {u: canon(u, network) for u in uniq}
            out = pd.DataFrame(index=ch.index)
            out["family"] = lab.map(lambda u: fam_map[u][0]).astype("category")
            out["subtype"] = lab.map(lambda u: fam_map[u][1]).astype("category")
            ts = parse_ts(ch["Timestamp"])
            out["ts"] = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds()
            for col, name in (("Src IP", "src"), ("Dst IP", "dst")):
                codes, uni = pd.factorize(ch[col].astype(str).str.strip())
                gmap = np.array([ip_ids.setdefault(u, len(ip_ids)) for u in uni], dtype=np.int32)
                out[name] = gmap[codes]
            out["sport"] = pd.to_numeric(ch["Src Port"], errors="coerce")
            feats = [c for c in ch.columns if c not in C.ID_COLS and c != "Label"]
            num = ch[feats].apply(pd.to_numeric, errors="coerce").astype(np.float32)
            out = pd.concat([out, num], axis=1)
            keep = out["family"] != "attempted"
            audit["dropped_attempted"] += int((~keep).sum()); out = out[keep]
            keep = out["ts"].notna()
            audit["dropped_bad_time"] += int((~keep).sum()); out = out[keep]
            num = out[feats].replace([np.inf, -np.inf], np.nan)
            keep = num.notna().all(axis=1)
            audit["dropped_nan_inf"] += int((~keep).sum()); out = out[keep]
            out["family"] = out["family"].astype(str); out["subtype"] = out["subtype"].astype(str)
            parts.append(out)
    df = pd.concat(parts, ignore_index=True)
    key = ["src", "dst", "sport", "Dst Port", "Protocol", "ts", "Flow Duration", "Total Fwd Packet"]
    key = [k for k in key if k in df.columns]
    n0 = len(df); df = df.drop_duplicates(subset=key).reset_index(drop=True)
    audit["dropped_duplicate"] = n0 - len(df)
    audit["rows_clean"] = len(df)
    audit["ts_min"], audit["ts_max"] = str(pd.to_datetime(df.ts.min(), unit="s")), str(pd.to_datetime(df.ts.max(), unit="s"))
    audit.update({f"n_{k}": int(v) for k, v in df.family.value_counts().items()})
    return df, audit, ip_ids


def flow_feature_columns(df: pd.DataFrame):
    return [c for c in df.columns if c not in C.META and c != "sport"]


def common_features(cic: pd.DataFrame, unsw: pd.DataFrame, drop_mismatch=True):
    """Columns present in both datasets, not constant, and (optionally) with compatible benign ranges."""
    cols = [c for c in flow_feature_columns(cic) if c in unsw.columns]
    bc, bu = cic[cic.family == "benign"], unsw[unsw.family == "benign"]
    rows = []
    for c in cols:
        qc = bc[c].quantile([.01, .5, .99]).values
        qu = bu[c].quantile([.01, .5, .99]).values
        const = bool(bc[c].nunique() <= 1 and bu[c].nunique() <= 1)
        mism = bool(not (qc[0] <= qu[1] <= qc[2]) or not (qu[0] <= qc[1] <= qu[2]))
        rows.append(dict(feature=c, cic_q01=qc[0], cic_med=qc[1], cic_q99=qc[2],
                         unsw_q01=qu[0], unsw_med=qu[1], unsw_q99=qu[2], constant=const, range_mismatch=mism))
    rep = pd.DataFrame(rows)
    keep = rep[~rep.constant & (~rep.range_mismatch if drop_mismatch else True)].feature.tolist()
    return keep, rep


def save_processed(df, network):
    df.to_parquet(C.PROC / f"{network}.parquet", index=False)


def load_processed(network):
    return pd.read_parquet(C.PROC / f"{network}.parquet")
