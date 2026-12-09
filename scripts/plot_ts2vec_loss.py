"""Plot TS2Vec loss curves: python scripts/plot_ts2vec_loss.py short [long ...] -> results/full/ts2vec_loss.png"""
import os, sys
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))
fig, ax = plt.subplots(figsize=(8, 4.2))
for tag, c in zip(sys.argv[1:] or ["short"], ["#257de0", "#f47230", "#00b894"]):
    d = pd.read_csv(AGN / f"results/full/ts2vec_loss_{tag}.csv")
    ax.plot(d.step, d.train_loss, color=c, lw=1.5, alpha=0.6, label=f"{tag}: train (mean of 100 steps)")
    v = d.dropna(subset=["val_loss"])
    ax.plot(v.step, v.val_loss, "o-", color=c, ms=5, lw=2, mec="white", label=f"{tag}: held-out pretraining rows")
ax.set_yscale("log"); ax.set_xlabel("training step (batch of 64 light curves)"); ax.set_ylabel("hierarchical contrastive loss")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="0.92"); ax.legend(fontsize=8, frameon=False)
ax.set_title("TS2Vec self-supervised training on 10,000 simulated AGN (pretraining set only)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(AGN / "results/full/ts2vec_loss.png", dpi=130); print("saved results/full/ts2vec_loss.png")
