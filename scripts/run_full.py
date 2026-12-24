"""Full-scale run of every experiment, in parallel and resumable.

  python scripts/run_full.py prepare                       rebuild partitions + the memory-mapped org cache
  python scripts/run_full.py run [--workers 3] [--only exp3,exp6] [--list]
  python scripts/run_full.py status                        which shards are finished

Each job writes its result to results/shards/<job>.* and then a <job>.done marker, so a stopped run resumes where it
left off. Logs: results/logs/<job>.log. The notebooks only collect and judge the shards."""
import sys, os, time, json, traceback, argparse, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import config as C

LOGS = C.RES / "logs"; LOGS.mkdir(exist_ok=True)


def jobs(only=None):
    """Seed-major order: every experiment finishes for seed 0 first (so the notebooks and the demo have complete data
    early), then seed 1, then seed 2. Inside a seed the heaviest jobs go first so the workers stay busy to the end."""
    J = []
    for s in C.SEEDS:
        if s in C.SEEDS_HEAVY:
            J += [("exp6", h, s) for h in C.PRIVACY_HIDDEN]
            J += [("exp5", h, s) for h in C.PRIVACY_HIDDEN]
        J += [("exp3", h, s) for h in C.HIDDEN_CANDIDATES]
        if s in C.SEEDS_HEAVY:
            J += [("exp7", h, s) for h in C.COMBINED_HIDDEN]
            J += [("thr", h, s) for h in C.PRIVACY_HIDDEN]
        J += [("exp2", h, s) for h in C.HIDDEN_CANDIDATES]
        J += [("fed", None, s), ("exp1", None, s)]
        if s == C.SEEDS[0]:
            J.append(("risk", "password", 0))
    J += [("share", h, s) for s in range(5) for h in C.HIDDEN_CANDIDATES]          # experiment 4: always five seeds
    J += [("last1", None, s) for s in (11, 12, 13)] + [("last", h, s) for s in (11, 12, 13) for h in C.HIDDEN_CANDIDATES]      # experiment 8. Rounds 1 and 2 (runs 5-7 and 8-10, older settings) are kept in results/shards/fix*, fin*
    J += [("r4", h, s) for s in (30, 31, 32) for h in C.HIDDEN_CANDIDATES]          # round 4 (src/evidence.py), the final system
    if only:
        J = [j for j in J if j[0] in only]
    return J


def name(j):
    k, h, s = j
    return f"{k}_{h}_s{s}" if h else f"{k}_s{s}"


def run_job(j):
    """Runs in a worker process."""
    import pandas as pd, numpy as np
    k, h, s = j; nm = name(j)
    done = C.SHARDS / f"{nm}.done"
    if done.exists():
        return nm, "skipped", 0
    log = open(LOGS / f"{nm}.log", "w", buffering=1); sys.stdout = log; sys.stderr = log
    t0 = time.time()
    try:
        warnings.filterwarnings("ignore")
        from src import experiments as E
        from src.models import get_orgs
        fs = E.feature_sets(); cols = fs["all"]; hit = E.load_hit()
        out = lambda suffix: C.SHARDS / f"{nm}{suffix}"
        if k == "exp1":
            summ, rec = E.exp1_known(get_orgs(), cols, s)
            summ.to_csv(out("_summary.csv"), index=False); rec.to_csv(out("_recall.csv"), index=False)
        elif k == "fed":
            E.federation_check(get_orgs(), cols, s).to_csv(out(".csv"), index=False)
        elif k == "exp2":
            E.exp2_unseen(get_orgs(h), cols, fs, h, s).to_csv(out(".csv"), index=False)
        elif k == "exp3":
            path = out(".csv")
            rows = pd.read_csv(path).to_dict("records") if path.exists() else []
            done_v = {(r["victim"], r["hit_n"]) for r in rows}

            def emit(new):
                rows.extend(new); pd.DataFrame(rows).to_csv(path, index=False)
                print(f"[{time.time() - t0:.0f}s] saved {len(rows)} rows", flush=True)
            E.exp3_job(get_orgs(h), cols, hit, h, s, done=done_v, emit=emit)
        elif k == "share":
            E.share_job(get_orgs(h), cols, hit, h, s).to_csv(out(".csv"), index=False)
        elif k == "last":
            from src import improve
            res, leak = improve.fix_job(get_orgs(h), cols, hit, h, s)
            res.to_csv(out(".csv"), index=False); leak.to_csv(out("_leak.csv"), index=False)
        elif k == "last1":
            from src import improve
            improve.known_job(get_orgs(), cols, s).to_csv(out(".csv"), index=False)
        elif k == "r4":
            from src.evidence import round4_job
            res, cal, spy = round4_job(get_orgs(h), cols, hit, h, s)
            res.to_csv(out(".csv"), index=False); cal.to_csv(out("_cal.csv"), index=False); spy.to_csv(out("_spy.csv"), index=False)
        elif k == "exp5":
            util, rec, ex = E.exp5_job(get_orgs(h), cols, hit, h, s)
            util.to_csv(out("_util.csv"), index=False); rec.to_csv(out("_rec.csv"), index=False)
            json.dump(ex, open(out("_example.json"), "w"))
        elif k == "exp6":
            E.exp6_job(get_orgs(h), cols, hit, h, s).to_csv(out("_agg.csv"), index=False)
        elif k == "thr":
            E.exp6_threshold_job(get_orgs(h), cols, hit, h, s).to_csv(out(".csv"), index=False)
        elif k == "exp7":
            summ, orows, rep = E.exp7_job(get_orgs(h), cols, hit, h, s)
            summ.to_csv(out("_summary.csv"), index=False); orows.to_csv(out("_orgs.csv"), index=False)
            if len(rep):
                rep.to_csv(out("_replay.csv"), index=False)
        elif k == "risk":
            import torch
            orgs = get_orgs(h)
            res, w, det, X = E.risk_job(orgs, cols, hit, hidden=h, victim=E.VICTIM[h], seed=s)
            res.to_csv(out("_flows.csv"), index=False)
            with torch.no_grad():
                _, rec = det.model(torch.as_tensor(X))
            err = ((rec - torch.as_tensor(X)) ** 2).numpy()
            top = [", ".join(cols[i] for i in np.argsort(-e)[:3]) for e in err]
            expl = res.assign(top_features=top, **{f"err_{q}": np.sort(err, 1)[:, -q] for q in (1, 2, 3)})
            for i in range(3):
                expl[f"top{i + 1}"] = [cols[np.argsort(-e)[i]] for e in err]
            expl.to_csv(C.RES / "risk_samples.csv", index=False)
            json.dump(dict(w=float(w), hidden=h, victim=E.VICTIM[h], features=cols), open(C.RES / "risk_w.json", "w"))
            try:                                                       # SHAP for Layer 1 on a few flows
                import shap
                f = lambda a: torch.softmax(det.model(torch.as_tensor(a.astype("float32")))[0], 1)[:, 0].detach().numpy()
                rng = np.random.default_rng(0)
                bg = X[rng.choice(len(X), 50, replace=False)]
                idx = np.sort(rng.choice(len(X), 40, replace=False))
                sv = shap.KernelExplainer(f, bg).shap_values(X[idx], nsamples=150, silent=True)
                pd.DataFrame(sv, columns=cols).assign(row=idx).to_csv(C.RES / "shap_layer1.csv", index=False)
            except Exception as e:
                print("SHAP skipped:", e)
        done.write_text(f"{time.time() - t0:.0f}s")
        print(f"DONE {nm} in {time.time() - t0:.0f}s", flush=True)
        return nm, "ok", time.time() - t0
    except Exception:
        traceback.print_exc()
        return nm, "FAILED", time.time() - t0


def prepare():
    import gc
    from src.partitions import load_partitions
    from src import pipeline, experiments as E
    from src.models import cache_orgs
    pipeline.run_partitions()
    parts, hit = load_partitions(); fs = E.feature_sets(parts)
    cache_orgs(parts, fs["all"]); del parts; gc.collect()
    print("partitions rebuilt, org cache written,", len(fs["all"]), "features")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "status"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "status" or a.list:
        for j in jobs(only):
            print(("DONE   " if (C.SHARDS / f"{name(j)}.done").exists() else "todo   ") + name(j))
    else:
        import multiprocessing as mp
        todo = [j for j in jobs(only) if not (C.SHARDS / f"{name(j)}.done").exists()]
        print(len(todo), "jobs,", a.workers, "workers x", C.THREADS, "threads", flush=True)
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
            for nm, st, secs in pool.imap_unordered(run_job, todo):
                print(f"{time.strftime('%H:%M:%S')} {st:8s} {nm} ({secs / 60:.1f} min)", flush=True)
