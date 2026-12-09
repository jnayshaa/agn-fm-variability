"""Classical baseline: direct DRW (damped random walk) maximum-likelihood fit to each light curve.

Usage: python fit_drw.py full [chunk] [n_chunks]     e.g. python fit_drw.py full 3 16
Reads  data/sims/{run}/lc.parquet        (all nights, same light curves as Astromer2)
Writes results/{run}/drw_fit/chunkXX.parquet : object_id, baseline, drw_log_tau, drw_log_sf_inf,
       at_tau_cap, fit_ms           (merge with merge_drw.py, or pd.concat)

eztao.ts.drw_fit(t, y, yerr) -> (sigma, tau): celerite GP likelihood, L-BFGS-B from n_opt=10 starts.
Its bounds cap tau <= light-curve span, so tau longer than the data can't be returned
(known DRW-fit bias, Kozlowski 2017). at_tau_cap flags fits within 5% of that cap.
"""
import os
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from eztao.ts import drw_fit

warnings.filterwarnings("ignore")
AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root ($AGN or this file's parent folder)
run = sys.argv[1] if len(sys.argv) > 1 else "prototype"
chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 0
n_chunks = int(sys.argv[3]) if len(sys.argv) > 3 else 1

lc = pd.read_parquet(AGN / f"data/sims/{run}/lc.parquet", columns=["object_id", "baseline", "time", "mag", "mag_err"])
lc = lc.iloc[chunk::n_chunks]                    # every n-th row -> chunks get a fair mix of lengths
np.random.seed(1000 + chunk)                     # drw_fit draws random starting points

rows = []
for r in lc.itertuples():
    t, m, e = np.asarray(r.time), np.asarray(r.mag), np.asarray(r.mag_err)
    out = {"object_id": r.object_id, "baseline": r.baseline,
           "drw_log_tau": np.nan, "drw_log_sf_inf": np.nan, "at_tau_cap": False, "fit_ms": np.nan}
    if len(t) >= 3:
        t0 = time.perf_counter()
        try:
            sigma, tau = drw_fit(t, m - np.mean(m), e)
            out.update(drw_log_tau=np.log10(tau), drw_log_sf_inf=np.log10(np.sqrt(2) * sigma),
                       at_tau_cap=bool(tau > 0.95 * (t[-1] - t[0])))
        except Exception as ex:                 # keep going; failed fits stay NaN
            print("fit failed", r.object_id, r.baseline, type(ex).__name__)
        out["fit_ms"] = 1e3 * (time.perf_counter() - t0)
    rows.append(out)

res = pd.DataFrame(rows)
outdir = AGN / f"results/{run}/drw_fit"; outdir.mkdir(parents=True, exist_ok=True)
res.to_parquet(outdir / f"chunk{chunk:02d}.parquet")
print(f"chunk {chunk}/{n_chunks}: {len(res)} fits, median {res.fit_ms.median():.0f} ms, "
      f"NaN {res.drw_log_tau.isna().sum()}, at tau cap {res.at_tau_cap.sum()}")
