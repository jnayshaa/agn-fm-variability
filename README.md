# Do light-curve foundation models encode AGN variability physics?

Hack-week project (SkAI × LINCC Frameworks, *Deploying Foundation Models on the Rubin Alert Stream*, Dec 2026).

**Question.** From the embedding of an LSST-like light curve, can a tabular foundation model (TabPFN) recover the
damped-random-walk (DRW) timescale τ, the variability amplitude SF∞ and the black-hole mass M_BH, and how does that
compare with a direct DRW fit and with simple hand-made light-curve features? The key axis is τ_obs / baseline: can
Rubin's first months or year already measure τ (and hence M_BH)?

**Full results page: <https://jnayshaa.github.io/agn-fm-variability/>**: figures, an interactive results explorer,
all tables, and every caveat (source: [`docs/index.html`](docs/index.html), a single self-contained file that also works offline).

## Bottom line (log τ_obs on held-out simulated AGN, 10-yr light curves, TabPFN)

| input | RMSE (dex) |
|---|---|
| 28 classical light-curve features + meta | **0.27** |
| Chronos-Bolt embedding (general time-series model) + meta | 0.30 |
| direct DRW likelihood fit (no training) | 0.30 |
| SELDON RoPE-transformer embedding (SELDON's config, trained by us for 15 min on 10,000 separate simulated AGN) + meta | 0.33 |
| Astromer2 embedding (pretrained on stars) + meta | 0.35 |
| TS2Vec embedding (trained by us, self-supervised, on the same 10,000 AGN) + meta | 0.35 |
| Astromer1ZTF embedding (pretrained on ZTF quasars) + meta | 0.41 |
| guess the mean | 0.57 |

- Classical features + meta beat every embedding, for τ, SF∞ and M_BH, at every baseline; adding an embedding to them
  changes the error by ≤ 0.01 dex.
- Which foundation model is used matters more than what it was trained on (quasar pretraining was the worst).
- SELDON's RoPE transformer (attention over observation times), trained 15 min on simulated AGN, is the best embedding
  at 3 mo – 5 yr and has the best SF∞ of any embedding, but is still below the classical features.
- TabPFN is the best regressor (vs XGBoost and Ridge) and needs ~3× fewer labelled AGN.
- At 3 months – 1 year (single band), no method recovers τ or M_BH usefully.

## Pipeline

```
Rubin OpSim v5.3.7 (r-band visits) → LightCurveLynx + EzTaoX DRW simulation, LSST noise → nightly averages, baseline cuts
   → features per light curve (Astromer2 / Astromer1ZTF / Chronos-Bolt / TS2Vec / SELDON-RoPE embeddings, or 28 classical features)
   → TabPFN / XGBoost / Ridge  → τ, SF∞, M_BH          (compared with a direct DRW fit with eztao)
```

Simulations: 3,000 AGN (10,540 light curves at 3 mo / 1 / 5 / 10 yr) for all tests, plus 10,000 separate AGN used only
to train TS2Vec and SELDON-RoPE. Priors: log M_BH ~ U(5, 10), z ~ U(0.1, 3), SF∞ log-uniform 0.05–0.5 mag, r ~ U(19, 24);
τ from the Burke+2021 τ–M relation (0.1 dex scatter) with λ^0.17 and (1+z) scaling. Details in `docs/index.html`, section 2.

## Layout

```
env.sh              source first: loads site.sh, the venv and caches (no secrets)
site.example.sh     template for machine-specific settings → copy to site.sh (git-ignored)
requirements.txt    Python packages (Python 3.12)
scripts/            simulate_agn.py, embed.py, classical_features.py, fit_drw.py, regress.py, learning_curve.py,
                    ts2vec.py, seldon.py (+ seldon_rope.py, SELDON's code), make_report.py, checks, and the run_*.sbatch / *.sh job scripts
notebooks/          02_drw_fit.ipynb: DRW-fit inspection
results/full/       figures (data products are not in git)
docs/index.html     the results page (built by scripts/make_report.py)
```

`data/`, `embeddings/`, `logs/`, `models/` and `results/**/*.parquet` are not in git; the scripts regenerate them.

## Reproduce

1. `cp site.example.sh site.sh` and edit it (Python module, venv path, cache folder, Slurm account / partition);
   create a Python 3.12 venv and `pip install -r requirements.txt`.
2. Download the OpSim database
   `https://s3df.slac.stanford.edu/data/rubin/sim-data/sims_featureScheduler_runs5.3/baseline/baseline_v5.3.7_10yrs.db`
   into `data/opsim/`.
3. Optional TabPFN API key (only for TabPFN ≥ 2.5; the v2 model used here needs none): put it in
   `~/.config/agnfm/tabpfn_token` (`chmod 600`). Never commit it.
4. `source env.sh`, then run the steps listed in `docs/index.html`, section 5 (simulate → embed / classical features /
   DRW fit → regress → learning curve → TS2Vec → `python scripts/make_report.py`).

TS2Vec runs in a separate venv with `hyrax==0.13.3` (installing Hyrax into the main venv changes pandas / nested-pandas).

## Caveats

Simulated pure-DRW light curves, single band (r), true redshift used for M_BH, and regressors trained and tested on the
same simulated population. Embedding models receive inputs that differ from their training data (bands, survey, time
range). See `docs/index.html`, section 6.

## License

MIT (see `LICENSE`). Model weights downloaded by the scripts keep their own licenses (e.g. Astromer1ZTF weights are GPL-3.0).
`scripts/seldon_rope.py` is copied from SELDON (skai-institute/seldon v1.3.0) and stays under its BSD-3-Clause license, reproduced in that file.
