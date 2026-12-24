"""End-to-end check on SYNTHETIC data (does not need your real files).  usage: python tests/smoke_test.py"""
import os, subprocess, sys, tempfile, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
root = Path(__file__).resolve().parents[1]
tmp = tempfile.mkdtemp()
os.environ.update(IDS_DATA_DIR=f"{tmp}/data", IDS_RESULTS_DIR=f"{tmp}/results", IDS_FAST="1", SIG_FACTOR="2.2")
subprocess.run([sys.executable, str(root / "scripts" / "make_synthetic.py"), f"{tmp}/data"], check=True)
sys.path.insert(0, str(root))
import pandas as pd
from src import pipeline, experiments as E
pipeline.run_audit(); pipeline.run_host_features(); parts, hit, _ = pipeline.run_partitions()
from src.models import get_orgs
fs = E.feature_sets(parts); cols = fs["all"]
orgs = get_orgs(parts=parts, feat_cols=cols)
s, _ = E.exp1_known(orgs, cols); assert (s[s.model.str.startswith("two")].false_alarm < .05).all()
oh = get_orgs("exploits")
base = E.base_state(oh, cols, "exploits", 0)
d = pd.DataFrame(E.immunity_run(base, oh, cols, hit, "exploits", "D", 100, 0)); assert len(d) == 3
sig = E.signature_tests(); assert sig.accepted.tolist() == [True, False, False, False, False]
print("smoke test passed")
