"""Writes small fake CSVs with the SAME columns as your real files, to test the pipeline end to end.
usage: python scripts/make_synthetic.py <data_dir>    (creates <data_dir>/raw/cic_corrected and <data_dir>/raw/unsw)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ['Flow ID','Src IP','Src Port','Dst IP','Dst Port','Protocol','Timestamp','Flow Duration','Total Fwd Packet','Total Bwd packets','Total Length of Fwd Packet','Total Length of Bwd Packet','Fwd Packet Length Max','Fwd Packet Length Min','Fwd Packet Length Mean','Fwd Packet Length Std','Bwd Packet Length Max','Bwd Packet Length Min','Bwd Packet Length Mean','Bwd Packet Length Std','Flow Bytes/s','Flow Packets/s','Flow IAT Mean','Flow IAT Std','Flow IAT Max','Flow IAT Min','Fwd IAT Total','Fwd IAT Mean','Fwd IAT Std','Fwd IAT Max','Fwd IAT Min','Bwd IAT Total','Bwd IAT Mean','Bwd IAT Std','Bwd IAT Max','Bwd IAT Min','Fwd PSH Flags','Bwd PSH Flags','Fwd URG Flags','Bwd URG Flags','Fwd Header Length','Bwd Header Length','Fwd Packets/s','Bwd Packets/s','Packet Length Min','Packet Length Max','Packet Length Mean','Packet Length Std','Packet Length Variance','FIN Flag Count','SYN Flag Count','RST Flag Count','PSH Flag Count','ACK Flag Count','URG Flag Count','CWR Flag Count','ECE Flag Count','Down/Up Ratio','Average Packet Size','Fwd Segment Size Avg','Bwd Segment Size Avg','Fwd Bytes/Bulk Avg','Fwd Packet/Bulk Avg','Fwd Bulk Rate Avg','Bwd Bytes/Bulk Avg','Bwd Packet/Bulk Avg','Bwd Bulk Rate Avg','Subflow Fwd Packets','Subflow Fwd Bytes','Subflow Bwd Packets','Subflow Bwd Bytes','FWD Init Win Bytes','Bwd Init Win Bytes','Fwd Act Data Pkts','Fwd Seg Size Min','Active Mean','Active Std','Active Max','Active Min','Idle Mean','Idle Std','Idle Max','Idle Min','Label']
NUM = [c for c in COLS if c not in ('Flow ID','Src IP','Src Port','Dst IP','Dst Port','Protocol','Timestamp','Label')]
SIG = {}   # family -> (columns multiplied up, columns multiplied down)


def flows(rng, n, label, src, dst, t0, t1, sig_id, ports=None, bwd0=False):
    X = rng.lognormal(3.0, 1.0, (n, len(NUM)))
    if sig_id:
        r = np.random.default_rng(sig_id)
        up = r.choice(len(NUM), 10, replace=False); dn = r.choice(len(NUM), 6, replace=False)
        F = float(__import__("os").environ.get("SIG_FACTOR", 8)); X[:, up] *= F; X[:, dn] /= F
    df = pd.DataFrame(X, columns=NUM)
    if bwd0:
        df["Total Bwd packets"] = 0.0
    df["RST Flag Count"] = (rng.random(n) < (0.6 if bwd0 else 0.05)).astype(float)
    ts = np.sort(rng.uniform(t0, t1, n))
    df["Timestamp"] = pd.to_datetime(ts, unit="s").strftime("%d/%m/%Y %H:%M:%S")
    sip = rng.choice(src, n)
    df["Src IP"] = sip; df["Dst IP"] = rng.choice(dst, n)
    df["Src Port"] = rng.integers(1024, 65535, n)
    df["Dst Port"] = ports if ports is not None else rng.choice([80, 443, 53, 22, 25, 8080], n)
    df["Protocol"] = 6
    df["Flow ID"] = [f"{a}-{b}" for a, b in zip(df["Src IP"], df["Dst IP"])]
    df["Label"] = label
    return df[COLS]


def day(y, m, d, h0=9, h1=17):
    t = lambda h: pd.Timestamp(y, m, d, h).timestamp()
    return t(h0), t(h1)


def main(out):
    rng = np.random.default_rng(7)
    raw = Path(out) / "raw"; (raw / "cic_corrected").mkdir(parents=True, exist_ok=True); (raw / "unsw").mkdir(parents=True, exist_ok=True)
    ben_src = [f"192.168.10.{i}" for i in range(10, 22)]; ben_dst = [f"10.0.{i}.5" for i in range(30)]
    atk, vic = ["172.16.0.1"], ["192.168.10.50"]
    plan = {"Monday": [], "Tuesday": [("FTP-Patator", 1200, 11), ("SSH-Patator", 800, 11), ("FTP-Patator - Attempted", 10, 11)],
            "Wednesday": [("DoS Hulk", 2400, 12), ("DoS slowloris", 500, 12), ("Heartbleed", 8, 13)],
            "Thursday": [("Web Attack - Brute Force", 140, 14), ("Web Attack - XSS", 40, 14), ("Infiltration", 20, 15), ("Web Attack - Brute Force - Attempted", 90, 14)],
            "Friday": [("Bot", 400, 16), ("PortScan", 2500, 17), ("DDoS", 1500, 12)]}
    for i, (d, items) in enumerate(plan.items()):
        t0, t1 = day(2017, 7, 3 + i)
        parts = [flows(rng, 6000, "BENIGN", ben_src, ben_dst, t0, t1, 0)]
        for lab, n, sid in items:
            scan = lab == "PortScan"
            parts.append(flows(rng, n, lab, atk, vic, t0 + 3600, t1 - 3600, sid, ports=rng.integers(1, 65535, n) if scan else None, bwd0=scan or "DoS" in lab))
        pd.concat(parts).sample(frac=1, random_state=1).to_csv(raw / "cic_corrected" / f"{d}-WorkingHours.csv", index=False)
    ub_src = [f"149.171.126.{i}" for i in range(1, 13)]; ua = [f"175.45.176.{i}" for i in range(1, 4)]
    u = []
    for dd, mm in ((22, 1), (17, 2)):
        t0, t1 = day(2015, mm, dd, 8, 20)
        u.append(flows(rng, 25000, "Benign", ub_src, ben_dst, t0, t1, 0))
        for lab, n, sid in (("Exploits", 1500, 21), ("Fuzzers", 1200, 22), ("Reconnaissance", 1000, 17), ("Generic", 400, 23), ("DoS", 300, 12),
                            ("Shellcode", 50, 24), ("Backdoor", 20, 25), ("Analysis", 20, 26), ("Worms", 10, 27)):
            scan = lab == "Reconnaissance"
            u.append(flows(rng, n, lab, ua, ["149.171.126.100"], t0 + 3600, t1 - 3600, sid, ports=rng.integers(1, 65535, n) if scan else None, bwd0=scan or lab == "DoS"))
    pd.concat(u).sample(frac=1, random_state=2).to_csv(raw / "unsw" / "CICFlowMeter_out.csv", index=False)
    print("synthetic data written to", raw)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
