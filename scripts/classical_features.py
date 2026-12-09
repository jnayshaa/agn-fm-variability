"""Classical (hand-made) light-curve features: the control for "does the foundation model add anything?"

Usage: python classical_features.py full [chunk] [n_chunks]      (merge: see run_classical_full.sh)
Reads  data/sims/{run}/lc.parquet
Writes embeddings/{run}/classical/chunkXX.parquet : object_id, baseline, cls_* columns, feat_ms

Features: ~20 standard ones from the light-curve package, plus the noise-subtracted structure function
SF(dt)^2 = <(m_i - m_j)^2> - <e_i^2 + e_j^2> in 7 log-spaced lag bins (1 d ... 10 yr), stored as log10 SF.
For a DRW, SF(dt) = SF_inf sqrt(1 - exp(-dt/tau)): it bends at dt ~ tau, so these columns "see" tau directly.
"""
import os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import light_curve as lcf

warnings.filterwarnings("ignore")
AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root
run = sys.argv[1] if len(sys.argv) > 1 else "prototype"
chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 0
n_chunks = int(sys.argv[3]) if len(sys.argv) > 3 else 1

FEATURES = [lcf.Amplitude(), lcf.StandardDeviation(), lcf.MedianAbsoluteDeviation(), lcf.InterPercentileRange(0.1),
            lcf.Skew(), lcf.Kurtosis(), lcf.Eta(), lcf.EtaE(), lcf.StetsonK(), lcf.ExcessVariance(), lcf.ReducedChi2(),
            lcf.BeyondNStd(1.0), lcf.LinearTrend(), lcf.MaximumSlope(), lcf.Cusum(), lcf.MeanVariance(),
            lcf.WeightedMean(), lcf.Duration(), lcf.ObservationCount()]
EXTRACTOR = lcf.Extractor(*FEATURES)
NAMES = ["cls_" + n for n in EXTRACTOR.names]
LAG_EDGES = np.logspace(0, np.log10(3653), 8)          # 1 d ... 10 yr, 7 bins
SF_NAMES = [f"cls_logSF_{lo:.0f}-{hi:.0f}d" for lo, hi in zip(LAG_EDGES[:-1], LAG_EDGES[1:])]


def standard_features(t, m, e):
    try:
        return EXTRACTOR(t, m, e, sorted=True, check=False)
    except Exception:                                   # too few points for some feature: compute one by one
        out = []
        for f in FEATURES:
            try:
                out += list(np.atleast_1d(f(t, m, e, sorted=True, check=False)))
            except Exception:
                out += [np.nan] * len(f.names)
        return np.array(out, dtype=float)


def structure_function(t, m, e):
    i, j = np.triu_indices(len(t), 1)
    dt, dm2, ee = t[j] - t[i], (m[j] - m[i]) ** 2, e[i] ** 2 + e[j] ** 2
    idx = np.digitize(dt, LAG_EDGES)
    out = []
    for k in range(1, len(LAG_EDGES)):
        s = idx == k
        sf2 = dm2[s].mean() - ee[s].mean() if s.sum() >= 5 else np.nan
        out.append(0.5 * np.log10(sf2) if sf2 > 0 else np.nan)   # log10 SF; NaN if noise-dominated / no pairs
    return out


lc = pd.read_parquet(AGN / f"data/sims/{run}/lc.parquet", columns=["object_id", "baseline", "time", "mag", "mag_err"])
lc = lc.iloc[chunk::n_chunks]
rows = []
for r in lc.itertuples():
    t, m, e = (np.asarray(x, dtype=float) for x in (r.time, r.mag, r.mag_err))
    t0 = time.perf_counter()
    if len(t) >= 3:
        vals = list(standard_features(t, m, e)) + structure_function(t, m, e)
    else:
        vals = [np.nan] * (len(NAMES) + len(SF_NAMES))
    rows.append([r.object_id, r.baseline] + vals + [1e3 * (time.perf_counter() - t0)])
out = pd.DataFrame(rows, columns=["object_id", "baseline"] + NAMES + SF_NAMES + ["feat_ms"])
out = out.replace([np.inf, -np.inf], np.nan)
d = AGN / f"embeddings/{run}/classical"; d.mkdir(parents=True, exist_ok=True)
out.to_parquet(d / f"chunk{chunk:02d}.parquet")
print(f"chunk {chunk}/{n_chunks}: {len(out)} light curves, {len(NAMES) + len(SF_NAMES)} features, "
      f"median {out.feat_ms.median():.1f} ms, rows with any NaN: {out.drop(columns='feat_ms').isna().any(axis=1).sum()}")
