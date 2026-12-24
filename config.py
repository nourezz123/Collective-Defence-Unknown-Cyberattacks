"""Central settings. Override folders with IDS_DATA_DIR / IDS_RESULTS_DIR, shrink runs with IDS_FAST=1."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("IDS_DATA_DIR", ROOT / "data"))
RAW, PROC, PARTS = DATA / "raw", DATA / "processed", DATA / "partitions"
RES = Path(os.environ.get("IDS_RESULTS_DIR", ROOT / "results"))
for _p in (PROC, PARTS, RES):
    _p.mkdir(parents=True, exist_ok=True)

FAST = os.environ.get("IDS_FAST") == "1"
SEED = 42
BS, LR = 512, 2e-3          # local training batch size / learning rate
THREADS = int(os.environ.get("IDS_THREADS", 2))   # torch threads per worker process
SHARDS = RES / "shards"; SHARDS.mkdir(parents=True, exist_ok=True)
ALPHA = 0.01                 # total false-alarm budget, split 50/50 between Layer 1 and Layer 2
WINDOWS = (60, 300)          # host-behaviour windows in seconds (backward looking only)

# columns that identify a flow; never given to a model
ID_COLS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"]
META = ["ts", "src", "dst", "family", "subtype"]

CLASSES = ["benign", "dos", "scan", "password", "web", "botnet",
           "exploits", "fuzzers", "generic", "other"]          # fixed Layer-1 output space
CIDX = {c: i for i, c in enumerate(CLASSES)}

ORG_NETWORK = {"A": "cic", "B": "cic", "C": "cic", "D": "unsw", "E": "unsw", "F": "unsw"}
ORGS = list(ORG_NETWORK)
ORG_FAMILIES = {                       # attack families in each organisation's own training data
    "A": ["dos", "password"], "B": ["scan", "dos"], "C": ["web", "botnet", "password"],
    "D": ["exploits", "dos"], "E": ["scan", "fuzzers"], "F": ["generic", "exploits", "fuzzers"],
}
# families big enough (after the label corrections) to be a hidden family
HIDDEN_CANDIDATES = ["dos", "scan", "password", "exploits", "fuzzers", "generic"]
CROSS_NETWORK = ["dos", "scan"]        # the only families present in both networks
PRIVACY_HIDDEN = ["password", "dos", "scan"]   # experiments 5 and 6 use three hidden families (proposal section 09)
COMBINED_HIDDEN = ["password", "dos"]               # experiment 7

if FAST:
    CAP = dict(benign_train=6000, benign_calib=2000, benign_test=2000, attack=1500, hit_pool=600)
    ROUNDS_PRE, ROUNDS_POST, LOCAL_EPOCHS, SEEDS, HIT_SIZES = 2, 2, 1, [0], [50]
    PRIVACY_HIDDEN, COMBINED_HIDDEN = ["password"], ["password"]
else:
    CAP = dict(benign_train=100_000, benign_calib=30_000, benign_test=30_000, attack=20_000, hit_pool=5000)
    ROUNDS_PRE, ROUNDS_POST, LOCAL_EPOCHS, SEEDS, HIT_SIZES = 6, 4, 1, [0, 1, 2], [50, 200, 1000]   # 3 seeds (proposal fallback); set IDS_SEEDS=5 for five

VALIDATE = os.environ.get("IDS_VALIDATE") == "1"      # small real-data check of every job type; never used for results
if VALIDATE:
    ROUNDS_PRE, ROUNDS_POST, SEEDS, HIT_SIZES = 2, 1, [0], [200]
SEEDS_HEAVY = SEEDS          # experiments 5-7 use the same seeds as 1-4
if os.environ.get("IDS_SEEDS"):
    SEEDS = list(range(int(os.environ["IDS_SEEDS"])))
    SEEDS_HEAVY = SEEDS

# share of the victim's training set made up by its analyst-confirmed attack flows (repeated copies of the same flows)
HIT_FRAC = float(os.environ.get("IDS_HIT_FRAC", 0.1))
HIT_MAXREP = int(os.environ.get("IDS_HIT_MAXREP", 50))

# Epochs of local fine-tuning before an organisation measures the shared model in the immunity experiments (3-7). 0 = the shared model is
# measured as it is, with the organisation's own thresholds. In the first two full runs this was 1, and the fine-tune on local data (which has
# never seen the hidden family) made the members forget what the update taught them: immunity looked like 0 (decision 27).
FINETUNE = int(os.environ.get("IDS_FINETUNE", 0))
