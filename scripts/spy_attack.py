"""Experiment 5, direct gradient-leakage attack: how much of a member's traffic can the coordinator read from ONE gradient step,
for updates computed on 1 to 512 flows, without and with differential privacy.

Run:  python scripts/spy_attack.py password 0      (one family and seed, about one minute)
      python scripts/spy_attack.py merge            (after all nine: writes results/exp5_direct_attack.csv and the demo example)"""
import sys, json, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import config as C

SIZES = {1: 60, 4: 30, 16: 20, 64: 12, 512: 4}          # flows in the update: how many different updates are attacked


def job(hidden, seed):
    from src import experiments as E
    from src.models import get_orgs, dp_sigma
    from src.privacy import leak_from_gradient
    t0, orgs, cols = time.time(), get_orgs(hidden), E.feature_sets()["all"]
    g0, _, _ = E.pretrain(orgs, cols, seed); org = orgs[E.VICTIM[hidden]]       # the same model experiment 5 attacks
    pool = np.asarray(org.Xtr[org.ytr == 0][:2000]); rows, ex = [], dict(features=cols, hidden=hidden, victim=E.VICTIM[hidden], rebuilt={})
    for eps in (None, 8, 3, 1):
        name = "no privacy" if eps is None else f"eps={eps}"
        dp = None if eps is None else dict(clip=1.0, sigma=dp_sigma(eps, len(org.Xtr), C.BS, (C.ROUNDS_PRE + C.ROUNDS_POST) * C.LOCAL_EPOCHS))
        rng = np.random.default_rng(seed)                                       # the same flows for every privacy level
        for n, reps in SIZES.items():
            for i in range(reps):
                ix = np.sort(rng.choice(len(org.Xtr), n, replace=False))
                r = leak_from_gradient(g0, np.asarray(org.Xtr[ix]), org.ytr[ix], pool, dp=dp, seed=i)
                rows.append(dict(hidden=hidden, seed=seed, privacy=name, flows=n, err=r["err"], guess=r["guess"]))
                if n == 1 and i == 0:
                    ex["real"] = r["real"].round(3).tolist(); ex["rebuilt"][name] = r["rebuilt"].round(3).tolist()
    pd.DataFrame(rows).to_csv(C.SHARDS / f"spy_{hidden}_s{seed}.csv", index=False)
    json.dump(ex, open(C.SHARDS / f"spy_{hidden}_s{seed}_example.json", "w"))
    print(hidden, seed, f"{time.time() - t0:.0f}s", flush=True)


def merge():
    d = pd.concat([pd.read_csv(C.SHARDS / f"spy_{h}_s{s}.csv") for h in ("password", "dos", "scan") for s in (0, 1, 2)])
    d["beats_guess"] = d.err < d.guess
    g = d.groupby(["privacy", "flows"]).agg(err=("err", "median"), guess=("guess", "median"), beats_guess=("beats_guess", "mean"), updates=("err", "size")).reset_index()
    g.to_csv(C.RES / "exp5_direct_attack.csv", index=False); print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    merge() if sys.argv[1] == "merge" else job(sys.argv[1], int(sys.argv[2]))
