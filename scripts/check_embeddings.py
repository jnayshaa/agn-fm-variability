"""Quick look: does the Astromer2 embedding vary with tau, or only with brightness / number of points?
Usage: python check_embeddings.py full [astromer2] [lc]  -> results/{run}/{emb}_pca.png + correlation table
(Columns are standardised first, as we will do for Ridge.)"""
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))   # repo root ($AGN or this file's parent folder)
run = sys.argv[1] if len(sys.argv) > 1 else "prototype"
emb_name = sys.argv[2] if len(sys.argv) > 2 else "astromer2"
lc_name = sys.argv[3] if len(sys.argv) > 3 else "lc"
e = pd.read_parquet(AGN / f"embeddings/{run}/{emb_name}.parquet")
lc = pd.read_parquet(AGN / f"data/sims/{run}/{lc_name}.parquet").drop(columns=["time", "mag", "mag_err"])
d = e.merge(lc, on=["object_id", "baseline"]).dropna(subset=["emb_000"])
X = d.filter(like="emb_").values
X = (X - X.mean(0)) / X.std(0)
U, S, Vt = np.linalg.svd(X, full_matrices=False)
pcs = U[:, :5] * S[:5]
print("variance in first 5 PCs:", np.round(S[:5] ** 2 / (S ** 2).sum(), 3))

# |Spearman rho| between each PC and each physical / observational quantity
qty = {"log_tau_obs": d.log_tau_obs, "log_sf_inf": d.log_sf_inf, "mean_mag": d.mean_mag,
       "log_n_obs": np.log10(d.n_obs), "log_tau/baseline": np.log10(d.tau_over_baseline)}
tab = pd.DataFrame({k: [abs(spearmanr(pcs[:, i], v)[0]) for i in range(5)] for k, v in qty.items()},
                   index=[f"PC{i+1}" for i in range(5)]).round(2)
print("|Spearman rho| (all baselines pooled):\n", tab)

order = [b for b in ["3mo", "1yr", "5yr", "10yr"] if b in set(d.baseline)]
fig, ax = plt.subplots(2, len(order), figsize=(4.2 * len(order), 7.5), squeeze=False)
for k, b in enumerate(order):
    s = (d.baseline == b).values
    for row, (col, lab) in enumerate([("log_tau_obs", "log tau_obs"), ("mean_mag", "mean r mag")]):
        sc = ax[row, k].scatter(pcs[s, 0], pcs[s, 1], c=d[col][s], s=4, cmap="viridis")
        ax[row, k].set_title(f"{b}  (N={s.sum()})  color: {lab}", fontsize=9)
        ax[row, k].set_xlabel("PC1"); ax[row, k].set_ylabel("PC2"); plt.colorbar(sc, ax=ax[row, k])
fig.tight_layout()
out = AGN / f"results/{run}/{emb_name}_pca.png"; fig.savefig(out, dpi=110); print("saved", out)
