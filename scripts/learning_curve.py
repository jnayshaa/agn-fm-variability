"""Learning curve: accuracy vs number of TRAINING objects, for Ridge / XGBoost / TabPFN (v2).
Question: does TabPFN win when labelled data are scarce (e.g. ~100 AGN with reverberation-mapping masses)?

Usage: python learning_curve.py --baselines 10yr [--feats cls+meta emb+meta] [--target log_tau_obs] [--device cuda]
Writes results/full/learning_curve_{baseline}.parquet : split, baseline, feats, model, n_train, RMSE, NMAD, rho, fit_s, pred_s

Same object-level test sets as regress.py (split s uses rng(s), 20% of objects); training objects are a random
subset of the remaining 80%. Test set never changes with n_train, so the curves are directly comparable.
"""
import argparse, os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regress import load, make_model                       # same data loading and model settings

warnings.filterwarnings("ignore")
AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root
ap = argparse.ArgumentParser()
ap.add_argument("--baselines", nargs="+", default=["10yr"])
ap.add_argument("--feats", nargs="+", default=["cls+meta", "emb+meta"])
ap.add_argument("--models", nargs="+", default=["ridge", "xgb", "tabpfn"])
ap.add_argument("--sizes", nargs="+", type=int, default=[30, 100, 300, 1000, 2400])
ap.add_argument("--target", default="log_tau_obs")
ap.add_argument("--splits", type=int, default=3)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

d = load("full")
groups = {"emb": [c for c in d.columns if c.startswith("emb_")], "meta": [c for c in d.columns if c.startswith("meta_")],
          "z": ["z"], "cls": [c for c in d.columns if c.startswith("cls_")]}
objects = np.sort(d.object_id.unique())
nmad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
rows = []
for split in range(a.splits):
    rng = np.random.default_rng(split)
    test_ids = set(rng.choice(objects, int(0.2 * len(objects)), replace=False))   # identical to regress.py
    sub_rng = np.random.default_rng(100 + split)
    for b in a.baselines:
        db = d[d.baseline == b]
        te = db[db.object_id.isin(test_ids)]
        pool = db[~db.object_id.isin(test_ids)].object_id.values
        order = sub_rng.permutation(pool)                  # nested subsets: 30 objects are inside the 100, etc.
        for n in a.sizes:
            tr = db[db.object_id.isin(order[:min(n, len(order))])]
            for fs in a.feats:
                cols = sum((groups[g] for g in fs.split("+")), [])
                for mname in a.models:
                    m = make_model(mname, a.device)
                    t0 = time.time(); m.fit(tr[cols].values, tr[a.target].values); fit_s = time.time() - t0
                    t0 = time.time(); yp = m.predict(te[cols].values); pred_s = time.time() - t0
                    e = yp - te[a.target].values
                    rows.append(dict(split=split, baseline=b, feats=fs, model=mname, n_train=len(tr),
                                     RMSE=np.sqrt(np.mean(e ** 2)), NMAD=nmad(e), rho=spearmanr(yp, te[a.target])[0],
                                     fit_s=fit_s, pred_s=pred_s))
                    print(f"split {split} {b:5s} n={len(tr):5d} {fs:9s} {mname:6s} RMSE {rows[-1]['RMSE']:.3f} "
                          f"rho {rows[-1]['rho']:.2f} ({fit_s + pred_s:.1f}s)", flush=True)
    pd.DataFrame(rows).to_parquet(AGN / f"results/full/learning_curve_{'_'.join(a.baselines)}.parquet")
print("done", len(rows), "fits")
