"""Predict AGN parameters from light-curve features with Ridge, XGBoost and TabPFN (v2).

Usage: python regress.py full [--feats emb emb+meta] [--models ridge xgb tabpfn] [--splits 3] [--device cuda]
                           [--baselines 1yr --tag _1yr]   (run baselines in parallel, then concat the files)
Reads  embeddings/{run}/{emb}.parquet (--emb, default astromer2), data/sims/{run}/lc.parquet
Writes results/{run}/predictions_{emb}{tag}.parquet : one row per (split, baseline, feats, model, target, object)
       columns y_true, y_pred, fit_s, pred_s

Rules (CLAUDE.md): split by OBJECT, same test objects for every baseline/method; one model per baseline;
targets in log10; meta columns are OBSERVED quantities only (never the true mean mag).
"""
import os
import argparse, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root ($AGN or this file's parent folder)
TARGETS = ["log_tau_obs", "log_sf_inf", "log_mbh"]


def load(run, emb="astromer2"):
    e = pd.read_parquet(AGN / f"embeddings/{run}/{emb}.parquet")   # its columns form the "emb" group
    lc = pd.read_parquet(AGN / f"data/sims/{run}/lc.parquet")
    lc["meta_log_n_obs"] = np.log10(lc.n_obs.clip(lower=1))
    lc["meta_log_span"] = np.log10(lc.span.clip(lower=1))
    lc["meta_median_err"] = lc.mag_err.apply(lambda x: np.median(x) if len(x) else np.nan)
    lc["meta_median_mag"] = lc.mag.apply(lambda x: np.median(x) if len(x) else np.nan)
    lc = lc.drop(columns=["time", "mag", "mag_err"])
    d = e.merge(lc, on=["object_id", "baseline"]).dropna(subset=["emb_000"])
    cls_dir = AGN / f"embeddings/{run}/classical.parquet"            # optional classical features
    if cls_dir.exists():
        d = d.merge(pd.read_parquet(cls_dir).drop(columns=["feat_ms"]), on=["object_id", "baseline"], how="left")
    return d


def make_model(name, device):
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    if name == "xgb":
        return XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.5, n_jobs=8, tree_method="hist")
    if name == "tabpfn":
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        # ignore_pretraining_limits: allow >500 features (AstraCLR is 512-d); no effect on smaller inputs
        return TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=device, ignore_pretraining_limits=True)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="full")
    ap.add_argument("--feats", nargs="+", default=["emb", "emb+meta"])
    ap.add_argument("--models", nargs="+", default=["ridge", "xgb", "tabpfn"])
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--baselines", nargs="+", default=None, help="subset of baselines (to run several in parallel)")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. _1yr")
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--emb", default="astromer2", help="embedding file in embeddings/{run}/ (astromer2, astromer1ztf, ...)")
    a = ap.parse_args()

    d = load(a.run, a.emb)
    emb_cols = [c for c in d.columns if c.startswith("emb_")]
    meta_cols = [c for c in d.columns if c.startswith("meta_")]
    groups = {"emb": emb_cols, "meta": meta_cols, "z": ["z"],      # z = true redshift (stand-in for a spectroscopic z)
              "cls": [c for c in d.columns if c.startswith("cls_")]}   # classical features (classical_features.py)
    feat_sets = {fs: sum((groups[g] for g in fs.split("+")), []) for fs in a.feats}   # e.g. "cls+emb+meta"
    objects = np.sort(d.object_id.unique())
    out = []
    for split in range(a.splits):
        rng = np.random.default_rng(split)
        test_ids = set(rng.choice(objects, int(a.test_frac * len(objects)), replace=False))
        is_test = d.object_id.isin(test_ids).values
        for b in (a.baselines or sorted(d.baseline.unique())):
            sb = (d.baseline == b).values
            tr, te = d[sb & ~is_test], d[sb & is_test]
            for fs in a.feats:
                Xtr, Xte = tr[feat_sets[fs]].values, te[feat_sets[fs]].values
                for mname in a.models:
                    for tgt in a.targets:
                        m = make_model(mname, a.device)
                        t0 = time.time(); m.fit(Xtr, tr[tgt].values); fit_s = time.time() - t0
                        t0 = time.time(); yp = m.predict(Xte); pred_s = time.time() - t0
                        err = yp - te[tgt].values
                        print(f"split {split} {b:5s} {fs:8s} {mname:6s} {tgt:12s} n_tr={len(tr)} "
                              f"bias {np.median(err):+.3f} NMAD {1.4826*np.median(abs(err-np.median(err))):.3f} "
                              f"fit {fit_s:.1f}s pred {1e3*pred_s/len(te):.2f} ms/obj", flush=True)
                        out.append(pd.DataFrame({"split": split, "baseline": b, "feats": fs, "model": mname,
                                                 "target": tgt, "object_id": te.object_id.values,
                                                 "y_true": te[tgt].values, "y_pred": yp,
                                                 "fit_s": fit_s, "pred_s": pred_s, "n_train": len(tr)}))
    res = pd.concat(out, ignore_index=True)
    res["emb_model"] = a.emb
    res.to_parquet(AGN / f"results/{a.run}/predictions_{a.emb}{a.tag}.parquet")
    print("saved", len(res), "predictions")


if __name__ == "__main__":
    main()
