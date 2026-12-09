"""Simulate LSST-like AGN (DRW) light curves with LightCurveLynx + EzTaoX.

Usage:  source $AGN/env.sh && python $AGN/scripts/simulate_agn.py --n 20 --out data/sims/prototype/
        chunked: --n 250 --seed 1003 --offset 750 --out data/sims/full/chunks/chunk03_

Steps
 1. Cadences: r-band visits from OpSim v5.3.7; 5 DDF centres + WFD positions.
 2. True parameters per object (the answer key): M_BH, z, SF_inf, mean mag -> tau_obs.
 3. LightCurveLynx simulate_lightcurves with EzTaoXWrapperModel(ekq.Exp) = DRW
    (kernel k(dt) = sigma^2 exp(-dt/tau), sigma = SF_inf/sqrt(2), in mag), LSST noise.
 4. flux -> mag, average visits within each night.
 5. Cut copies at each baseline, measured from the object's first r-band night.
Outputs (prefix --out, relative to $AGN):
  {out}params.parquet  one row per object (true parameters)
  {out}lc.parquet         one row per (object, baseline): time/mag/mag_err lists + true params
"""
import os
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import jax.numpy as jnp
from eztaox.kernels import quasisep as ekq
from lightcurvelynx.obstable.opsim import OpSim
from lightcurvelynx.survey_info import SurveyInfo
from lightcurvelynx.math_nodes.given_sampler import TableSampler
from lightcurvelynx.models.eztaox_models import EzTaoXWrapperModel
from lightcurvelynx.simulate import simulate_lightcurves

AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root ($AGN or this file's parent folder)
OPSIM = AGN / "data/opsim/baseline_v5.3.7_10yrs.db"
DDF = {"COSMOS": (150.1, 2.18), "XMM-LSS": (35.57, -4.82), "ECDFS": (52.98, -28.12),
       "ELAIS-S1": (9.45, -44.02), "EDFS_a": (58.9, -49.32)}
BASELINES = {"DDF": {"3mo": 91, "1yr": 365, "5yr": 1826, "10yr": 3653},
             "WFD": {"1yr": 365, "5yr": 1826, "10yr": 3653}}
MIN_NIGHTS = 10          # fewer nights than this -> measurable=False
FOV_DEG = 1.75           # LSST field radius
SYS_FLOOR = 0.005        # mag, Ivezic+2019 systematic floor, added per night


def unit_vec(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def pick_wfd_positions(visits, rng, n_cand=400, min_visits=120):
    """Random sky points with a normal WFD r-band visit count, >5 deg from any DDF."""
    v = unit_vec(visits["ra"].values, visits["dec"].values)
    ra = rng.uniform(0, 360, n_cand)
    dec = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(-65)), np.sin(np.radians(5)), n_cand)))
    c = unit_vec(ra, dec)
    n_vis = ((v @ c.T) > np.cos(np.radians(FOV_DEG))).sum(0)
    d = unit_vec(*np.array(list(DDF.values())).T)
    far = (c @ d.T).max(1) < np.cos(np.radians(5))
    ok = (n_vis >= min_visits) & far
    return pd.DataFrame({"ra": ra[ok], "dec": dec[ok], "n_r_visits": n_vis[ok]})


def draw_params(n, wfd_pos, rng):
    """The answer key. Relations from CLAUDE.md (Burke+2021 tau-M, MacLeod+2010 lambda scaling)."""
    p = pd.DataFrame({"object_id": np.arange(n)})
    p["field_type"] = rng.choice(["DDF", "WFD"], n)
    ddf_names = list(DDF)
    p["field"], p["ra"], p["dec"] = "WFD", 0.0, 0.0
    for i in range(n):
        if p.at[i, "field_type"] == "DDF":
            name = ddf_names[rng.integers(len(ddf_names))]
            ra, dec = DDF[name]; jit = 1.0          # stay well inside the 1.75 deg field
        else:
            row = wfd_pos.iloc[rng.integers(len(wfd_pos))]
            name, ra, dec, jit = "WFD", row.ra, row.dec, 0.5
        r_off, ang = jit * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        p.loc[i, ["field", "ra", "dec"]] = name, ra + r_off * np.cos(ang) / np.cos(np.radians(dec)), dec + r_off * np.sin(ang)
    p["log_mbh"] = rng.uniform(5, 10, n)
    p["z"] = rng.uniform(0.1, 3, n)
    p["log_sf_inf"] = rng.uniform(np.log10(0.05), np.log10(0.5), n)       # mag
    p["mean_mag"] = rng.uniform(19, 24, n)                                # r band
    log_tau_2500 = np.log10(107) + 0.38 * (p.log_mbh - 8) + rng.normal(0, 0.1, n)
    lam_rest = 6200 / (1 + p.z)                                           # r band, Angstrom
    p["log_tau_rest"] = log_tau_2500 + 0.17 * np.log10(lam_rest / 2500)
    p["log_tau_obs"] = p.log_tau_rest + np.log10(1 + p.z)                # time dilation
    p["sigma"] = 10 ** p.log_sf_inf / np.sqrt(2)                          # DRW sigma (mag)
    p["seed"] = rng.integers(0, 2**31 - 1, n)
    return p


def to_nightly_mag(lc):
    """flux (nJy) -> AB mag; weighted mean of visits in the same night."""
    lc = lc[(lc["filter"] == "r") & (lc["flux"] > 0)]
    mag = 31.4 - 2.5 * np.log10(lc["flux"].values)
    err = 2.5 / np.log(10) * lc["fluxerr"].values / lc["flux"].values
    night = np.floor(lc["mjd"].values - 0.5)        # night boundary at local morning in Chile
    d = pd.DataFrame({"t": lc["mjd"].values, "m": mag, "w": 1 / err**2, "night": night})
    d["mw"], d["tw"] = d.m * d.w, d.t * d.w
    g = d.groupby("night")[["mw", "tw", "w"]].sum()
    err_night = np.sqrt(1 / g.w + SYS_FLOOR**2)     # averaging doesn't beat systematics
    return (g.tw / g.w).values, (g.mw / g.w).values, err_night.values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offset", type=int, default=0, help="first object_id (for chunked runs)")
    ap.add_argument("--out", default="data/sims/prototype/", help="output path prefix, relative to $AGN")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    t = time.time()
    obstable = OpSim.from_db(OPSIM, sql_query="SELECT * FROM observations WHERE band='r'")
    survey_info = SurveyInfo(obstable, survey_name="LSST")
    wfd_pos = pick_wfd_positions(obstable._table, np.random.default_rng(0))   # same positions in every chunk
    print(f"OpSim r-band visits: {len(obstable)}; WFD positions: {len(wfd_pos)}  ({time.time()-t:.0f}s)")

    p = draw_params(a.n, wfd_pos, rng)
    p["object_id"] += a.offset
    tbl = TableSampler({"ra": p.ra.values, "dec": p.dec.values, "mean_mag": p.mean_mag.values,
                        "ln_tau": np.log(10 ** p.log_tau_obs.values), "ln_sigma": np.log(p.sigma.values),
                        "seed": p.seed.values}, in_order=True, node_label="truth")
    model = EzTaoXWrapperModel(
        ekq.Exp(scale=jnp.array(100.0), sigma=jnp.array(0.1)),   # values replaced by log_kernel_param
        log_kernel_param=[tbl.ln_tau, tbl.ln_sigma],             # natural log of (tau_obs [d], sigma [mag])
        log_amp_scale=[0.0], band_list=["r"], baseline_mags={"r": tbl.mean_mag},
        ra=tbl.ra, dec=tbl.dec, t0=0.0, seed_param=tbl.seed, node_label="agn")

    t = time.time()
    sims = simulate_lightcurves(model=model, num_samples=a.n, survey_info=survey_info,
                                param_cols=["truth.ln_tau", "truth.ln_sigma"], rng=rng)
    dt = time.time() - t
    print(f"simulate_lightcurves: {a.n} objects in {dt:.1f}s = {dt/a.n:.2f} s/object")

    rows = []
    for i, s in enumerate(sims.itertuples()):
        # sanity: the parameters LightCurveLynx used must be ours, in our order
        assert np.isclose(sims["truth_ln_tau"].iloc[i], np.log(10 ** p.log_tau_obs.iloc[i]))
        tt, mm, ee = to_nightly_mag(s.lightcurve)
        if len(tt) == 0:
            continue
        t0 = tt.min()
        for name, L in BASELINES[p.field_type.iloc[i]].items():
            k = tt < t0 + L
            rows.append({"object_id": p.object_id.iloc[i], "baseline": name, "baseline_days": L, "n_obs": int(k.sum()),
                         "span": float(np.ptp(tt[k])) if k.any() else 0.0,
                         "measurable": bool(k.sum() >= MIN_NIGHTS),
                         "time": (tt[k] - t0).tolist(), "mag": mm[k].tolist(), "mag_err": ee[k].tolist()})
    lc = pd.DataFrame(rows).merge(p.drop(columns="seed"), on="object_id")
    lc["tau_over_baseline"] = 10 ** lc.log_tau_obs / lc.baseline_days

    out = str(AGN / a.out)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    p.to_parquet(out + "params.parquet")
    lc.to_parquet(out + "lc.parquet")
    print(f"saved {len(p)} objects, {len(lc)} (object, baseline) rows -> {out}*.parquet")
    print(lc.groupby(["field_type", "baseline"]).n_obs.describe()[["count", "min", "50%", "max"]])


if __name__ == "__main__":
    main()
