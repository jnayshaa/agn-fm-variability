"""Sanity-check figure for a simulation run.  Usage: python check_sims.py prototype   (or: full)
Panels: (a,b) one DDF and one WFD object at every baseline, (c) structure function vs DRW theory,
(d) error vs magnitude vs Ivezic+2019, (e) light-curve rms vs input sigma (tau << 10 yr only)."""
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root ($AGN or this file's parent folder)
run = sys.argv[1] if len(sys.argv) > 1 else "prototype"
lc = pd.read_parquet(AGN / f"data/sims/{run}/lc.parquet")
full = lc[lc.baseline == "10yr"].reset_index(drop=True)
colors = {"3mo": "C3", "1yr": "C1", "5yr": "C2", "10yr": "C0"}

fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
# (a, b) example light curves: the 10-yr curve, with each shorter cut marked
for k, ft in enumerate(["DDF", "WFD"]):
    a = ax[0, k]
    o = full[full.field_type == ft].sort_values("log_tau_obs").iloc[len(full[full.field_type == ft]) // 2]
    a.errorbar(o.time, o.mag, o.mag_err, fmt=".", ms=3, lw=0.5, color="0.3")
    for b, L in lc[lc.object_id == o.object_id][["baseline", "baseline_days"]].values:
        if b != "10yr":
            a.axvline(L, color=colors[b], ls="--", label=f"{b} cut")
    a.invert_yaxis(); a.set_xlabel("days since first r night"); a.set_ylabel("r mag"); a.legend(fontsize=8)
    a.set_title(f"{ft} ({o.field}): tau_obs={10**o.log_tau_obs:.0f} d, SF_inf={10**o.log_sf_inf:.2f}, "
                f"r={o.mean_mag:.1f}, N={o.n_obs}", fontsize=9)

# (c) structure function / DRW theory, vs dt/tau  (noise subtracted, ensemble of objects)
a = ax[0, 2]; ratios = []
for o in full.sample(min(len(full), 200), random_state=0).itertuples():   # 200 objects is plenty
    t, m, e = np.array(o.time), np.array(o.mag), np.array(o.mag_err)
    i, j = np.triu_indices(len(t), 1)
    tau, sf = 10 ** o.log_tau_obs, 10 ** o.log_sf_inf
    x = np.abs(t[j] - t[i]) / tau
    bins = np.logspace(-2, 1.5, 15)
    idx = np.digitize(x, bins)
    for b in range(1, len(bins)):
        s = idx == b
        if s.sum() > 30:
            sf2 = np.mean((m[j][s] - m[i][s]) ** 2) - np.mean(e[i][s] ** 2 + e[j][s] ** 2)
            th2 = sf ** 2 * (1 - np.exp(-np.sqrt(bins[b - 1] * bins[b])))
            ratios.append((np.sqrt(bins[b - 1] * bins[b]), sf2 / th2))
r = np.array(ratios)
a.scatter(r[:, 0], r[:, 1], s=8, alpha=0.5)
for lo, hi in zip(np.logspace(-2, 1.25, 8)[:-1], np.logspace(-2, 1.25, 8)[1:]):
    s = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if s.sum() > 3:
        a.plot(np.sqrt(lo * hi), np.median(r[s, 1]), "ko")
a.axhline(1, color="r"); a.set_xscale("log"); a.set_ylim(-1, 3)
a.set_xlabel("dt / tau_obs"); a.set_ylabel("SF^2 measured / SF^2 theory")
a.set_title("(c) structure function vs DRW theory (black = median; want ~1)", fontsize=9)

# (d) error vs magnitude (WFD: ~1 visit per night, so close to single-visit errors)
a = ax[1, 0]
w = full[full.field_type == "WFD"]
a.scatter(np.concatenate(w.mag.values), np.concatenate(w.mag_err.values), s=2, alpha=0.3, label="WFD nights")
d = full[full.field_type == "DDF"]
a.scatter(np.concatenate(d.mag.values), np.concatenate(d.mag_err.values), s=2, alpha=0.3, label="DDF nights (averaged)")
mm = np.linspace(18.5, 25, 100); x = 10 ** (0.4 * (mm - 24.2)); g = 0.039
a.plot(mm, np.sqrt(0.005**2 + (0.04 - g) * x + g * x**2), "k", label="Ivezic+19, m5=24.2")
a.set_yscale("log"); a.set_xlabel("r mag"); a.set_ylabel("mag_err"); a.legend(fontsize=8)
a.set_title("(d) photometric errors", fontsize=9)

# (e) rms of 10-yr light curve vs input sigma, only where tau << 10 yr (otherwise rms < sigma, expected)
a = ax[1, 1]
s = full[10 ** full.log_tau_obs < 365]
rms = [np.sqrt(max(np.var(m) - np.mean(np.array(e) ** 2), 0)) for m, e in zip(s.mag, s.mag_err)]
sig = 10 ** s.log_sf_inf / np.sqrt(2)
a.scatter(sig, rms, c=s.log_tau_obs, cmap="viridis"); a.plot([0.02, 0.4], [0.02, 0.4], "r")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("input sigma = SF_inf/sqrt2 (mag)")
a.set_ylabel("measured rms (noise removed)"); a.set_title("(e) amplitude check, tau_obs<1 yr (want on red line)", fontsize=9)

# (f) coverage of the key axis
a = ax[1, 2]
for b in ["3mo", "1yr", "5yr", "10yr"]:
    s = lc[lc.baseline == b]
    if len(s):
        a.hist(np.log10(s.tau_over_baseline), bins=15, histtype="step", color=colors[b], label=b)
a.axvline(0, color="k", ls=":"); a.set_xlabel("log10(tau_obs / baseline)"); a.legend(fontsize=8)
a.set_title("(f) coverage of the key axis", fontsize=9)

fig.tight_layout()
out = AGN / f"results/{run}/checks.png"; fig.savefig(out, dpi=110); print("saved", out)
print("tau_obs range [d]:", np.round(10 ** lc.log_tau_obs.min()), "-", np.round(10 ** lc.log_tau_obs.max()))
