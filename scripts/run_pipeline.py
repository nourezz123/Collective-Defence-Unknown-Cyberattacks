"""Stages 1-3 from the command line: audit -> host features -> partitions.  usage: python scripts/run_pipeline.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pipeline

audit, rep, feats = pipeline.run_audit()
print(audit.T.to_string()); print(len(feats), "common features")
pipeline.run_host_features()
parts, hit, man = pipeline.run_partitions()
print(man.pivot_table(index=["org", "split"], columns="family", values="flows", fill_value=0).astype(int).to_string())
