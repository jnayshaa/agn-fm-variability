"""Embed every (object, baseline) light curve with a light_curve.embed model.

Usage: source $AGN/env.sh && python $AGN/scripts/embed.py full --model astromer1ztf [--lc lc] [--out NAME]
Reads  data/sims/{run}/{lc}.parquet           (default lc = all nights, no quality cut)
Writes embeddings/{run}/{out}.parquet         (default out = model name): object_id, baseline, emb_000..emb_255, embed_ms

Models (all single band, magnitudes, 200-point windows, 256-d output). Light curves longer than one window are
split into non-overlapping 200-point windows and the window embeddings averaged (library default).
Output "mean" = mean over valid time steps -> one 256-d vector per light curve.
  astromer2     : Astromer 2, pretrained mostly on MACHO (stars)
  astromer1ztf  : Astromer 1 retrained on ZTF DR20 g-band for the QZO quasar catalog (Nakoneczny+2025).
                  CAVEAT: we feed r-band magnitudes and LSST cadence. Weights license: GPL-3.0.
  astromer1     : original Astromer 1 (MACHO)
Identical preprocessing for every Astromer model, so differences come from the model alone.

Chronos-Bolt (amazon/chronos-bolt-tiny, general time-series forecaster, never saw astronomy; Apache-2.0; 256-d).
It takes evenly spaced values only (no timestamps) and z-scores each series internally (amplitude is removed).
Output = mean of the encoder patch embeddings (16 values per patch) over patches that contain data; [REG] dropped.
  chronos_bolt_seq  : StarEmbed-style (Li+2026): magnitudes in time order, timestamps ignored, but ALL points kept
                      (StarEmbed kept the last 64 only).
  chronos_bolt_grid : time-aware: nightly mags averaged into GRID_DAYS-day bins from the first night, empty bins = NaN
                      (Chronos treats NaN as missing), so gaps and the time axis are real.

AstraCLR (Majumder+2026; contrastive transformer pretrained on ZTF DR16 g,r,i jointly, with errors; MIT; 512-d).
We feed r only (band_groups={"r": 1}; the g and i slots stay zero-padded) -- CAVEAT: pretrained on g,r,i jointly.
It subtracts MJD 58000 internally and saw MJD 58194-59951, so we add ASTRA_T0 = 58194 to our times (which start at 0).
The r slot holds 350 points; its built-in window averaging fails with one band, so we handle long curves ourselves:
  astraclr       : non-overlapping 350-point windows, embeddings averaged (same idea as Astromer's 200-point windows)
  astraclr_thin  : evenly thinned to 350 points (keeps the full 10-yr lag range, halves the sampling)
"""
import argparse, os, time
from pathlib import Path
import numpy as np, pandas as pd

MODELS = ["astromer2", "astromer1ztf", "astromer1", "chronos_bolt_seq", "chronos_bolt_grid", "astraclr", "astraclr_thin"]
ASTRA_T0, ASTRA_N = 58194.0, 350
GRID_DAYS = 3.0
AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="?", default="prototype")
ap.add_argument("--model", default="astromer2", choices=MODELS)
ap.add_argument("--device", default="cpu", help="chronos only: cpu or cuda")
ap.add_argument("--part", default=None, help="k/n: embed every n-th row starting at k (parallel parts; merge after)")
ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads per process")
ap.add_argument("--lc", default="lc", help="light-curve table name in data/sims/{run}/")
ap.add_argument("--out", default=None, help="output name (default: the model name)")
a = ap.parse_args()

lc = pd.read_parquet(AGN / f"data/sims/{a.run}/{a.lc}.parquet", columns=["object_id", "baseline", "time", "mag", "mag_err"])
if a.part:
    k, n = map(int, a.part.split("/")); lc = lc.iloc[k::n]
embs, ms = [], []
t_all = time.time()
if a.model.startswith("astromer"):
    import onnxruntime as ort
    from light_curve import embed as lce
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1   # default grabs every core -> 20x slower
    cls = {"astromer2": lce.Astromer2, "astromer1ztf": lce.Astromer1ZTF, "astromer1": lce.Astromer1}[a.model]
    model = cls.from_hf(output="mean", ort_session_kwargs={"sess_options": so})   # weights from HF_HOME cache
    for r in lc.itertuples():
        t0 = time.perf_counter()
        if len(r.time) >= 2:
            e = model(np.asarray(r.time), np.asarray(r.mag)).reshape(-1)   # (1,1,1,256) -> (256,)
        else:
            e = np.full(256, np.nan)                                       # nothing to embed
        ms.append(1e3 * (time.perf_counter() - t0)); embs.append(e)
elif a.model.startswith("astraclr"):
    import onnxruntime as ort
    from light_curve.embed import AstraCLR
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    model = AstraCLR.from_hf(band_groups={"r": 1}, reduction="beginning", ort_session_kwargs={"sess_options": so})
    for r in lc.itertuples():
        t0 = time.perf_counter()
        t, m, e_ = (np.asarray(r.time, np.float64) + ASTRA_T0, np.asarray(r.mag, np.float32), np.asarray(r.mag_err, np.float32))
        if len(t) < 2:
            e = np.full(512, np.nan)
        else:
            if len(t) <= ASTRA_N:
                pieces = [slice(None)]
            elif a.model == "astraclr":
                pieces = [slice(i, i + ASTRA_N) for i in range(0, len(t), ASTRA_N)]
            else:
                pieces = [np.unique(np.linspace(0, len(t) - 1, ASTRA_N).round().astype(int))]
            e = np.mean([model(t[p], m[p], e_[p], np.array(["r"] * len(t[p]))).reshape(-1) for p in pieces], axis=0)
        ms.append(1e3 * (time.perf_counter() - t0)); embs.append(e)
else:
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(8)
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-tiny", device_map=a.device, torch_dtype=torch.float32)
    P = pipe.model.config.chronos_config["input_patch_size"]

    def series(t, m):
        t, m = np.asarray(t, float), np.asarray(m, float)
        if a.model == "chronos_bolt_seq":
            return m
        k = np.floor((t - t.min()) / GRID_DAYS).astype(int)
        g = np.full(k.max() + 1, np.nan)
        g[:] = pd.Series(m).groupby(k).mean().reindex(range(k.max() + 1)).values
        return g

    B = 64
    rows = list(lc.itertuples())
    for i in range(0, len(rows), B):
        t0 = time.perf_counter()
        xs = [series(r.time, r.mag) for r in rows[i:i + B]]
        L = int(np.ceil(max(len(x) for x in xs) / P) * P)
        X = np.full((len(xs), L), np.nan)
        for j, x in enumerate(xs):
            X[j, L - len(x):] = x                                          # left-pad with NaN
        with torch.no_grad():
            E, _ = pipe.embed(torch.tensor(X, dtype=torch.float32))      # (b, L/P + 1, 256); last token = [REG]
        E = E[:, :-1].float().cpu().numpy()
        valid = ~np.isnan(X).reshape(len(xs), -1, P).all(axis=2)          # patch has >= 1 value
        e = (E * valid[..., None]).sum(1) / valid.sum(1, keepdims=True)
        e[np.array([np.sum(~np.isnan(x)) < 2 for x in xs])] = np.nan
        dt = 1e3 * (time.perf_counter() - t0) / len(xs)
        embs += list(e); ms += [dt] * len(xs)
emb = pd.DataFrame(np.vstack(embs), columns=[f"emb_{i:03d}" for i in range(embs[0].size)])
out = pd.concat([lc[["object_id", "baseline"]].reset_index(drop=True), emb], axis=1)
out["embed_ms"] = ms
name = (a.out or a.model) + (f"_part{a.part.split('/')[0]}" if a.part else "")
(AGN / f"embeddings/{a.run}").mkdir(parents=True, exist_ok=True)
out.to_parquet(AGN / f"embeddings/{a.run}/{name}.parquet")
print(f"[{a.model}] {len(out)} light curves embedded in {time.time()-t_all:.1f}s; median {np.median(ms):.1f} ms/lc; "
      f"dim {emb.shape[1]}; NaN rows: {emb.isna().any(axis=1).sum()} -> embeddings/{a.run}/{name}.parquet")
