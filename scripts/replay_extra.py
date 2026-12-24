"""Per-flow replay for the demo: the four attack families that experiment 7 does not cover.

Same function, seed and setting as the password and DoS replays (no privacy noise, honest members, FedAvg, 200 flows, run 1).
Checks that every detection rate equals the one experiment 3 already saved, then writes results/replay_extra.csv.
Run:  python scripts/replay_extra.py      (about 15-30 minutes; resumes if stopped)"""
import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import pandas as pd
import config as C
from src import experiments as E
from src.models import get_orgs

OUT = C.RES / "replay_extra.csv"
KEY = ["rate_before", "rate_control", "rate_after"]


def main():
    # keep the thread count of config.py: another count changes the rounding, and with it the trained model
    cols, hit, e3 = E.feature_sets()["all"], E.load_hit(), pd.read_csv(C.RES / "exp3_immunity.csv")
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["hidden"])
    for h in ("scan", "exploits", "fuzzers", "generic"):
        if h in set(done.hidden):
            continue
        t0, v = time.time(), E.VICTIM[h]
        _, rows, rep = E._exp7_setting(get_orgs(h), cols, hit, h, 0, v, E.BAD[h], None, None, "fedavg", 3, 200, 150)
        a = pd.concat(rows).set_index("org")[KEY]
        b = e3[(e3.hidden == h) & (e3.victim == v) & (e3.hit_n == 200) & (e3.seed == 0)].set_index("org")[KEY]
        gap = (a - b).abs().to_numpy().max()
        print(f"{h}: {time.time() - t0:.0f}s, largest difference from experiment 3: {gap:.4f}", flush=True)
        assert gap < 0.005, "replay does not reproduce experiment 3"
        done = pd.concat([done, *rep], ignore_index=True); done.to_csv(OUT, index=False)
    print("written", OUT, len(done), "rows", flush=True)


if __name__ == "__main__":
    main()
