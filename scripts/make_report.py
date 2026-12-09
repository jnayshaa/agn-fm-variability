"""Build docs/index.html: a self-contained project page (figures embedded, no internet needed).

Usage: source env.sh && python scripts/make_report.py
Re-run any time results change. Sections fill in from whatever exists:
  data/sims/full/{params,lc}.parquet, results/full/drw_fit.parquet,
  results/full/predictions_astromer2.parquet (optional), embeddings/full/astromer2.parquet.
"""
import base64, io, json, os, html
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))
FULL = AGN / "data/sims/full"
ORDER = ["3mo", "1yr", "5yr", "10yr"]
BCOL = {"3mo": "#d62728", "1yr": "#ff7f0e", "5yr": "#2ca02c", "10yr": "#1f77b4"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
nmad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def fig_to_b64(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def file_b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode() if Path(p).exists() else None


def img(b64, caption=""):
    if b64 is None:
        return '<p class="todo">Figure not available yet.</p>'
    return f'<figure><img src="data:image/png;base64,{b64}"><figcaption>{caption}</figcaption></figure>'


def table(df, fmt="{:.2f}"):
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{fmt.format(v) if isinstance(v, (float, np.floating)) else html.escape(str(v))}</td>"
                                     for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


# ----------------------------------------------------------------------------- load
params = pd.read_parquet(FULL / "params.parquet")
lc = pd.read_parquet(FULL / "lc.parquet")
meta = lc.drop(columns=["time", "mag", "mag_err"])
drw = pd.read_parquet(AGN / "results/full/drw_fit.parquet").merge(meta, on=["object_id", "baseline"])
emb = pd.read_parquet(AGN / "embeddings/full/astromer2.parquet", columns=["object_id", "baseline", "embed_ms"])
pred_path = AGN / "results/full/predictions_astromer2.parquet"
pred = pd.read_parquet(pred_path) if pred_path.exists() else None
cls_path = AGN / "results/full/predictions_astromer2_cls.parquet"      # classical-feature runs
if pred is not None and cls_path.exists():
    pred = pd.concat([pred, pd.read_parquet(cls_path)], ignore_index=True)
cls_feat_path = AGN / "embeddings/full/classical.parquet"


def drw_log_mbh(log_tau_obs, z):
    """Invert the simulation's tau-M relation (Burke+21 + MacLeod lambda scaling), using the TRUE z."""
    lam = 6200 / (1 + z)
    log_tau_2500 = log_tau_obs - np.log10(1 + z) - 0.17 * np.log10(lam / 2500)
    return 8 + (log_tau_2500 - np.log10(107)) / 0.38


drw["drw_log_mbh"] = drw_log_mbh(drw.drw_log_tau, drw.z)

# ----------------------------------------------------------------------------- figures
F = {}
# parameter distributions
fig, ax = plt.subplots(1, 5, figsize=(16, 2.8))
for a, (c, lab) in zip(ax, [("log_mbh", "log M_BH [M☉]"), ("z", "redshift z"), ("log_sf_inf", "log SF∞ [mag]"),
                            ("mean_mag", "mean r mag"), ("log_tau_obs", "log τ_obs [days]")]):
    a.hist(params[c], bins=30, color="#4c72b0", alpha=0.85); a.set_xlabel(lab); a.set_yticks([])
F["params"] = fig_to_b64(fig)

# cadence: nights per baseline
fig, ax = plt.subplots(figsize=(8, 3.2))
pos, labels = 0, []
for ft, col in [("DDF", "#8172b2"), ("WFD", "#55a868")]:
    for b in ORDER:
        s = meta[(meta.field_type == ft) & (meta.baseline == b)].n_obs
        if len(s):
            ax.boxplot(s, positions=[pos], widths=0.6, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=col, alpha=0.6)); labels.append(f"{ft}\n{b}"); pos += 1
ax.set_xticks(range(pos)); ax.set_xticklabels(labels); ax.set_yscale("log"); ax.set_ylabel("r-band nights per light curve")
ax.axhline(10, color="k", ls=":", lw=1); ax.text(pos - 0.5, 11, "10 nights", ha="right", fontsize=8)
F["cadence"] = fig_to_b64(fig)

# DRW fit vs truth
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6), sharex=True, sharey=True)
for a, b in zip(ax, ORDER):
    s = drw[(drw.baseline == b)].dropna(subset=["drw_log_tau"])
    a.scatter(s.log_tau_obs, s.drw_log_tau, c=np.log10(s.tau_over_baseline), s=2, cmap="coolwarm", vmin=-2, vmax=1)
    a.plot([0.5, 3.7], [0.5, 3.7], "k", lw=1); a.axhline(np.log10(s.baseline_days.iloc[0]), color="0.5", ls="--", lw=1)
    d = s.drw_log_tau - s.log_tau_obs
    a.set_title(f"{b}: bias {np.median(d):+.2f}, NMAD {nmad(d):.2f} dex", fontsize=9); a.set_xlabel("true log τ_obs")
ax[0].set_ylabel("DRW-fit log τ")
F["drw"] = fig_to_b64(fig)

# main result: error vs tau/baseline for every method
methods = {}   # name -> DataFrame(object_id, baseline, x, err)
dd = drw.dropna(subset=["drw_log_tau"])
methods["Direct DRW fit"] = pd.DataFrame({"baseline": dd.baseline, "x": np.log10(dd.tau_over_baseline),
                                          "err": dd.drw_log_tau - dd.log_tau_obs})
if pred is not None:
    p = pred[pred.target == "log_tau_obs"].merge(meta[["object_id", "baseline", "tau_over_baseline"]], on=["object_id", "baseline"])
    for (m, fs), s in p.groupby(["model", "feats"]):
        if fs == "emb+meta" or (m == "tabpfn" and fs == "cls+meta"):
            src = "classical features+meta" if fs.startswith("cls") else f"Astromer2 {fs}"
            name = {"tabpfn": "TabPFN", "xgb": "XGBoost", "ridge": "Ridge"}[m] + f" ({src})"
            methods[name] = pd.DataFrame({"baseline": s.baseline, "x": np.log10(s.tau_over_baseline), "err": s.y_pred - s.y_true})
MCOL = {n: ("#000000" if n.startswith("Direct") else "#ff7f0e" if "classical" in n else
            "#1f77b4" if n.startswith("TabPFN") else "#2ca02c" if n.startswith("XGB") else "#d62728") for n in methods}
bins = np.linspace(-2.6, 1.4, 15); xc = 0.5 * (bins[1:] + bins[:-1])
fig, ax = plt.subplots(2, 4, figsize=(17, 7), sharex=True, sharey="row")
for k, b in enumerate(ORDER):
    for name, dfm in methods.items():
        s = dfm[dfm.baseline == b]; idx = np.digitize(s.x, bins)
        med = [np.median(s.err[idx == i]) if (idx == i).sum() > 15 else np.nan for i in range(1, len(bins))]
        sc = [nmad(s.err[idx == i].values) if (idx == i).sum() > 15 else np.nan for i in range(1, len(bins))]
        ls = "--" if name.startswith("Direct") else "-"
        ax[0, k].plot(xc, med, ls, marker="o", ms=3, color=MCOL[name], label=name)
        ax[1, k].plot(xc, sc, ls, marker="o", ms=3, color=MCOL[name])
    ax[0, k].axhline(0, color="0.5", lw=1); ax[0, k].set_title(b)
    for r in (0, 1): ax[r, k].axvline(0, color="0.5", ls=":", lw=1)
    ax[1, k].set_xlabel("log(τ_obs / baseline)")
ax[0, 0].set_ylabel("median Δ log τ (pred − true)"); ax[1, 0].set_ylabel("scatter (NMAD, dex)")
ax[0, 0].legend(fontsize=8, loc="lower left")
F["main"] = fig_to_b64(fig)

# ----------------------------------------------------------------------------- tables
drw_tab = drw.dropna(subset=["drw_log_tau"]).assign(dt=lambda x: x.drw_log_tau - x.log_tau_obs,
                                                     ds=lambda x: x.drw_log_sf_inf - x.log_sf_inf)
drw_tab = drw_tab.groupby(["field_type", "baseline"]).agg(
    n=("dt", "size"), tau_bias=("dt", "median"), tau_NMAD=("dt", nmad),
    SF_bias=("ds", "median"), SF_NMAD=("ds", nmad), ms_per_fit=("fit_ms", "median")).reset_index()
drw_tab["baseline"] = pd.Categorical(drw_tab.baseline, ORDER); drw_tab = drw_tab.sort_values(["field_type", "baseline"])

TNAME = {"log_tau_obs": "log τ_obs", "log_sf_inf": "log SF∞", "log_mbh": "log M_BH"}
MNAME = {"tabpfn": "TabPFN", "xgb": "XGBoost", "ridge": "Ridge"}
FNAME = {"emb": "embedding", "emb+meta": "embedding+meta", "cls+meta": "classical+meta", "cls+emb+meta": "classical+embedding+meta"}


def details(df, label="show table"):
    return f"<details><summary>{label}</summary>{table(df)}</details>"


res_tab_html = '<p class="todo">Regression results are not available yet.</p>'
cls_html = ""
if pred is not None:
    rows = []
    for (b, m, fs, t), g in pred.groupby(["baseline", "model", "feats", "target"]):
        e = g.y_pred - g.y_true
        rows.append(dict(baseline=b, method=f"{MNAME[m]} · {FNAME.get(fs, fs)}", model=m, feats=fs, target=t,
                         NMAD=nmad(e.values), RMSE=np.sqrt(np.mean(e ** 2))))
    for b, g in drw.dropna(subset=["drw_log_tau"]).groupby("baseline"):
        for t, col in [("log_tau_obs", "drw_log_tau"), ("log_sf_inf", "drw_log_sf_inf"), ("log_mbh", "drw_log_mbh")]:
            e = g[col] - g[t]
            rows.append(dict(baseline=b, method="Direct DRW fit (+ true z for M)", model="drw", feats="lc", target=t,
                             NMAD=nmad(e.values), RMSE=np.sqrt(np.mean(e ** 2))))
    R = pd.DataFrame(rows)
    method_order = ["Direct DRW fit (+ true z for M)"] + [f"{MNAME[m]} · {FNAME[fs]}" for fs in FNAME for m in ["ridge", "xgb", "tabpfn"]]
    method_order = [m for m in method_order if m in set(R.method)]

    # (1) heatmap of NMAD: rows = method, columns = baseline, one panel per target
    fig, ax = plt.subplots(1, 3, figsize=(17, 0.42 * len(method_order) + 1.6))
    for a, t in zip(ax, TNAME):
        M = R[R.target == t].pivot_table(index="method", columns="baseline", values="NMAD").reindex(index=method_order, columns=ORDER)
        im = a.imshow(M.values, cmap="viridis_r", aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                if np.isfinite(v):
                    a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                           color="white" if v > np.nanpercentile(M.values, 60) else "black")
        a.set_xticks(range(4)); a.set_xticklabels(ORDER); a.set_title(f"{TNAME[t]}: scatter (NMAD, dex)", fontsize=10)
        a.set_yticks(range(len(method_order))); a.set_yticklabels(method_order if a is ax[0] else [], fontsize=8)
        for y in [0.5, 3.5, 6.5, 9.5]:
            a.axhline(y, color="white", lw=2)
    F["nmad"] = fig_to_b64(fig)
    piv = R.pivot_table(index=["target", "method"], columns="baseline", values="NMAD")[ORDER].round(2).reset_index()
    res_tab_html = ("<h4>Scatter (NMAD, dex) on held-out objects</h4>"
                    + img(F["nmad"], "Yellow = small scatter (good), dark purple = large scatter. Rows grouped by input: direct fit | embedding | embedding+meta | "
                          "classical+meta | classical+embedding+meta. Remember the caveat above: low scatter at short baselines is partly "
                          "the regressors pulling predictions toward the training-set average.")
                    + details(piv, "show NMAD table"))

    # (2) classical features vs embedding: grouped RMSE bars
    if cls_path.exists():
        bars = [("Direct DRW fit (+ true z for M)", "#000000"), ("Ridge · embedding+meta", "#f4a3a3"),
                ("TabPFN · embedding+meta", "#9ecae1"), ("Ridge · classical+meta", "#d62728"),
                ("TabPFN · classical+meta", "#1f77b4"), ("TabPFN · classical+embedding+meta", "#6a3d9a")]
        bars = [(n, c) for n, c in bars if n in set(R.method)]
        prior = {t: params[t].std() for t in TNAME}
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
        w = 0.8 / len(bars)
        for a, t in zip(ax, TNAME):
            top = 1.35 * prior[t]
            for k, (n, c) in enumerate(bars):
                v = R[(R.target == t) & (R.method == n)].set_index("baseline").RMSE.reindex(ORDER).values
                x = np.arange(4) + (k - (len(bars) - 1) / 2) * w
                a.bar(x, np.minimum(v, top), w, color=c, label=n)
                for xi, vi in zip(x, v):
                    if np.isfinite(vi) and vi > top:
                        a.text(xi, top * 0.97, f"{vi:.1f}↑", ha="center", va="top", fontsize=7, color="white", rotation=90)
            a.axhline(prior[t], color="0.4", ls="--", lw=1); a.text(3.45, prior[t] * 1.01, "guess the mean", ha="right", va="bottom", fontsize=8, color="0.4")
            a.set_ylim(0, top); a.set_xticks(range(4)); a.set_xticklabels(ORDER); a.set_title(f"{TNAME[t]}: RMSE (dex, lower is better)", fontsize=10)
        ax[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
        F["cls"] = fig_to_b64(fig)
        pv = R[R.feats.isin(["lc", "emb+meta", "cls+meta", "cls+emb+meta"])].pivot_table(
            index=["target", "method"], columns="baseline", values="RMSE")[ORDER].round(2).reset_index()

        # list of the classical features
        FEAT_DESC = {
            "amplitude": "half of (max − min) magnitude", "standard_deviation": "standard deviation of the magnitudes",
            "median_absolute_deviation": "median absolute deviation from the median (robust spread)",
            "inter_percentile_range_10": "difference between the 90th and 10th percentile magnitudes",
            "skew": "skewness of the magnitude distribution", "kurtosis": "excess kurtosis (tailedness) of the magnitudes",
            "eta": "von Neumann η: mean squared successive difference / variance (smooth vs jumpy)",
            "eta_e": "η generalised for uneven time sampling",
            "stetson_K": "Stetson K: robust kurtosis of error-normalised residuals",
            "excess_variance": "variance in excess of the photometric errors, normalised by the mean²",
            "chi2": "reduced χ² of a constant-magnitude model (how variable vs errors)",
            "beyond_1_std": "fraction of points more than 1σ from the weighted mean",
            "linear_trend": "slope of a linear fit to mag(t)", "linear_trend_sigma": "uncertainty of that slope",
            "linear_trend_noise": "scatter about the linear fit",
            "maximum_slope": "largest |Δmag/Δt| between consecutive points",
            "cusum": "range of the cumulative sum of deviations (long-term wandering)",
            "mean_variance": "standard deviation / mean (coefficient of variation)",
            "weighted_mean": "error-weighted mean magnitude", "duration": "time span of the light curve",
            "observation_count": "number of (nightly) points"}
        frows = [(c.replace("cls_", ""), FEAT_DESC.get(c.replace("cls_", ""), "")) for c in
                 pd.read_parquet(cls_feat_path).columns if c.startswith("cls_") and not c.startswith("cls_logSF")]
        frows += [(f"logSF {lo:.0f}–{hi:.0f} d", "log10 structure function in this lag bin: √(⟨Δm²⟩ − ⟨σ_i²+σ_j²⟩); "
                   "for a DRW it rises as √(1−e^(−Δt/τ)) and flattens at SF∞, so the bend marks τ")
                  for lo, hi in zip(np.logspace(0, np.log10(3653), 8)[:-1], np.logspace(0, np.log10(3653), 8)[1:])]
        feat_html = table(pd.DataFrame(frows, columns=["feature", "what it measures"]))

        cls_html = ("<h3>Control: classical features vs the foundation-model embedding</h3>"
                    f"<p>Same regressors on {len(frows)} hand-made features instead of the 256-d Astromer2 embedding. "
                    "RMSE on held-out objects; dashed line = always predicting the training-set mean.</p>"
                    + img(F["cls"], "Light bars: embedding. Dark bars: classical features. Purple: both together. "
                          "Clipped bars show their value (↑). Classical ≥ embedding everywhere; adding the embedding to the "
                          "classical features changes nothing.")
                    + details(pv, "show RMSE table")
                    + f"<details><summary>show the {len(frows)} classical features</summary>"
                      "<p>The first 21 come from the <code>light-curve</code> package (computed on the nightly r-band magnitudes and "
                      "errors); the 7 structure-function columns are computed in <code>scripts/classical_features.py</code>. "
                      "Together with the meta columns (log n_obs, log span, median error, median mag) they form the "
                      "<b>classical+meta</b> input.</p>" + feat_html + "</details>"
                    + "<div class='box'><b>Takeaway.</b> Classical features match or beat the Astromer2 embedding for every target, "
                      "model and baseline, and adding the embedding to them changes nothing. TabPFN gains most from the compact, "
                      "informative classical features: with 10 yr, TabPFN on classical features reaches the direct DRW fit for τ "
                      "and beats DRW fit + z for M_BH, without being given z.</div>")


EXPL = None
TS2VEC_TAKEAWAY = ("<div class='box'><b>Takeaway.</b> A small (276k-parameter) model trained for 30 min on simulated AGN, with no labels, "
    "is about as good as Astromer2 (10 yr, TabPFN + meta: RMSE 0.35 vs 0.35) with a 4× smaller embedding (64-d), and better than "
    "Chronos-Bolt on short light curves (3 mo: 0.50 vs 0.56), probably because it sees the time gaps and the errors. It is still "
    "below the classical features at every baseline (10 yr: 0.35 vs 0.27). <b>Longer training lowered the contrastive loss "
    "(0.28 → 0.10) but did not improve τ</b>: the 5-min model is as good or slightly better (10 yr 0.344, 5 yr 0.413 vs 0.438). "
    "The self-supervised objective (tell light curves apart, match overlapping crops) is not aligned with the physics we want; "
    "more training sharpens features that do not carry τ. Shown above: the 30-min model; 5-min model in "
    "<code>predictions_ts2vec_short.parquet</code>.</div>")
SELDON_TAKEAWAY = ("<div class='box'><b>Takeaway.</b> Trained for 15 min on simulated AGN with no labels, SELDON's RoPE encoder "
    "is <b>the best embedding we tested at 3 mo, 1 yr and 5 yr</b> (TabPFN + meta: 0.475 / 0.485 / 0.369, vs Astromer2 0.481 / 0.490 / 0.386, "
    "TS2Vec 0.496 / 0.521 / 0.438, Chronos 0.559 / 0.543 / 0.380); the lead over Astromer2 at 3 mo and 1 yr (~0.005 dex) is within the "
    "split-to-split scatter, at 5 yr it is clear. At 10 yr it is second to Chronos-Bolt (0.33 vs 0.30; Astromer2 and TS2Vec 0.35). "
    "It has the <b>best SF∞ of any embedding</b> (10 yr: 0.10; classical 0.09), as expected since it keeps the amplitude, and the second-best "
    "M_BH (0.91; Chronos 0.84). Its 6-number variational latent alone is as good at 3 mo–5 yr (0.47 / 0.49 / 0.37) but not at 10 yr (0.39) "
    "(<code>predictions_seldon_z.parquet</code>). Time-aware attention (RoPE on observation times) plus amplitude-preserving input is the "
    "most promising design we tried, but it is <b>still below the classical features</b> for every parameter and baseline "
    "(10 yr τ 0.33 vs 0.27, M_BH 0.91 vs 0.76).</div>")
CHRONOS_TAKEAWAY = ("<div class='box'><b>Takeaway.</b> Chronos-Bolt is the <i>best</i> of the three foundation-model embeddings on "
    "long baselines and the <i>worst</i> on short ones. At 10 yr (TabPFN + meta) its RMSE is 0.30 vs 0.35 for Astromer2 and 0.41 for "
    "Astromer1ZTF, and its NMAD (0.24) approaches the classical features (0.21). At 3 months and 1 yr it is close to guessing the mean "
    "(0.56 vs 0.57): with only ~16–22 points the 16-point patches have almost nothing to read, and it cannot use the amplitude. "
    "A model that never saw astronomy beating two astronomy-trained models suggests that how the light curve is presented matters "
    "as much as the pretraining data. Making it time-aware (3-day grid) did <i>not</i> help: seq and grid agree within ~0.02 dex. "
    "Adding Chronos to the classical features gives at most a ~0.01 dex gain at 5–10 yr (TabPFN 0.263 vs 0.270), at the "
    "level of the split-to-split scatter, so classical features remain the best (and cheapest) input.</div>")
# other embedding models vs Astromer2 (tau only, TabPFN + XGBoost)
EMODELS = {  # name -> (label, colour for "+meta" bar)
    "astromer2": ("Astromer2", "#9ecae1"), "astromer1ztf": ("Astromer1ZTF", "#fdae6b"),
    "chronos_bolt_seq": ("Chronos-Bolt (seq)", "#c7e9c0"), "chronos_bolt_grid": ("Chronos-Bolt (grid)", "#31a354"),
    "ts2vec": ("TS2Vec (trained on sim. AGN)", "#e24d8b"),
    "seldon": ("SELDON-RoPE (trained on sim. AGN)", "#ffd45c")}
cmp_html = ""
others = {e: AGN / f"results/full/predictions_{e}.parquet" for e in EMODELS if e != "astromer2"}
others = {e: p for e, p in others.items() if p.exists()}
if pred is not None and others:
    pa = pred[pred.feats.isin(["emb", "emb+meta", "cls+meta", "cls+emb+meta"])].copy()
    pa["emb_model"] = "astromer2"
    pc = pd.concat([pa] + [pd.read_parquet(p).assign(emb_model=e) for e, p in others.items()], ignore_index=True)
    pc = pc[(pc.target == "log_tau_obs") & pc.model.isin(["tabpfn", "xgb"])]
    lab = {"emb": "{} embedding", "emb+meta": "{} embedding+meta", "cls+emb+meta": "classical+{}+meta"}
    pc["input"] = [("classical+meta" if fs == "cls+meta" else lab[fs].format(EMODELS[em][0]))
                   for fs, em in zip(pc.feats, pc.emb_model)]
    C = pc.assign(e=pc.y_pred - pc.y_true).groupby(["model", "input", "baseline"]).e.agg(
        NMAD=lambda x: nmad(x.values), RMSE=lambda x: np.sqrt(np.mean(x ** 2))).reset_index()
    have = ["astromer2"] + list(others)
    bars = [(f"{EMODELS[e][0]} embedding+meta", EMODELS[e][1]) for e in have] + [("classical+meta", "#1f77b4")]
    fig, ax = plt.subplots(2, 2, figsize=(15, 7.5), sharex=True)
    w = 0.8 / len(bars)
    for col, m in enumerate(["tabpfn", "xgb"]):
        for row, k in enumerate(["RMSE", "NMAD"]):
            a = ax[row, col]
            for i, (n, c) in enumerate(bars):
                v = C[(C.model == m) & (C.input == n)].set_index("baseline")[k].reindex(ORDER).values
                a.bar(np.arange(4) + (i - (len(bars) - 1) / 2) * w, v, w, color=c, label=n, edgecolor="0.3", lw=0.4)
            if k == "RMSE":
                a.axhline(params.log_tau_obs.std(), color="0.4", ls="--", lw=1)
            a.set_ylim(0, 0.75); a.set_xticks(range(4)); a.set_xticklabels(ORDER)
            a.set_title(f"{MNAME[m]}: {k} of log τ_obs (dex, lower is better)", fontsize=10)
    ax[1, 0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=len(bars))
    F["cmp"] = fig_to_b64(fig)
    tabs = "".join(details(C.pivot_table(index=["model", "input"], columns="baseline", values=k)[ORDER].round(3).reset_index(),
                           f"show {k} table (all inputs, incl. embedding-only and classical+embedding)") for k in ["NMAD", "RMSE"])
    def ems(e):
        return pd.read_parquet(AGN / f"embeddings/full/{e}.parquet", columns=["embed_ms"]).embed_ms.median()
    def pca(e, cap):
        p = AGN / f"results/full/{e}_pca.png"
        return img(file_b64(p), cap) if p.exists() else ""
    # ---- "at a glance": one record per (regressor, input, baseline) with split-to-split spread
    COL = {"classical": "#257de0", "astromer2": "#f47230", "astromer1ztf": "#6a4ce2",
           "chronos_bolt_seq": "#00b894", "chronos_bolt_grid": "#008a17", "ts2vec": "#e24d8b", "seldon": "#c99700", "combo": "#9cc3f0", "drw": "#555555"}
    def kind(fs, em):
        if fs == "cls+meta": return "main", "classical"
        if fs == "cls+emb+meta": return "combo", "combo"
        return ("main" if fs == "emb+meta" else "embonly"), em
    rows_x = []
    for (m, inp, b, fs, em), g in pc.groupby(["model", "input", "baseline", "feats", "emb_model"]):
        e = g.y_pred - g.y_true
        per = g.assign(e=e).groupby("split").e
        k, ck = kind(fs, em)
        rows_x.append(dict(model=m, input=inp, baseline=b, kind=k, color=COL[ck],
                           RMSE=float(np.sqrt(np.mean(e ** 2))), NMAD=float(nmad(e.values)),
                           RMSE_sd=float(per.apply(lambda x: np.sqrt(np.mean(x ** 2))).std()),
                           NMAD_sd=float(per.apply(lambda x: nmad(x.values)).std()), n=int(g.object_id.nunique())))
    rows_x = pd.DataFrame(rows_x).drop_duplicates(["model", "input", "baseline"])
    # direct DRW fit and "guess the mean" on the same test objects (no training, so identical for both regressors)
    ref = pc[(pc.input == "classical+meta") & (pc.model == "tabpfn")][["split", "baseline", "object_id", "y_true"]]
    dj = ref.merge(drw[["object_id", "baseline", "drw_log_tau"]], on=["object_id", "baseline"], how="left")
    guess = {}
    for b, g in dj.groupby("baseline"):
        e = (g.drw_log_tau - g.y_true).dropna(); per = (g.drw_log_tau - g.y_true).groupby(g.split)
        gm = g.groupby("split").y_true.apply(lambda y: np.sqrt(np.mean((y - y.mean()) ** 2)))
        guess[b] = dict(RMSE=float(gm.mean()), NMAD=float(g.groupby("split").y_true.apply(lambda y: nmad((y - y.median()).values)).mean()))
        for m in ["tabpfn", "xgb"]:
            rows_x = pd.concat([rows_x, pd.DataFrame([dict(model=m, input="direct DRW fit (no training)", baseline=b, kind="drw",
                color=COL["drw"], RMSE=float(np.sqrt(np.mean(e ** 2))), NMAD=float(nmad(e.values)),
                RMSE_sd=float(per.apply(lambda x: np.sqrt(np.mean(x.dropna() ** 2))).std()),
                NMAD_sd=float(per.apply(lambda x: nmad(x.dropna().values)).std()), n=int(g.object_id.nunique()))])])
    EXPL = dict(rows=rows_x.round(4).to_dict("records"), guess=guess, order=ORDER)

    # headline: error vs baseline, classical + meta vs each embedding + meta (TabPFN)
    HL = [("classical+meta", "Classical features", COL["classical"], 3.2),
          ("Chronos-Bolt (seq) embedding+meta", "Chronos-Bolt", COL["chronos_bolt_seq"], 1.8),
          ("Astromer2 embedding+meta", "Astromer2", COL["astromer2"], 1.8),
          ("Astromer1ZTF embedding+meta", "Astromer1ZTF", COL["astromer1ztf"], 1.8),
          ("TS2Vec (trained on sim. AGN) embedding+meta", "TS2Vec", COL["ts2vec"], 1.8),
          ("SELDON-RoPE (trained on sim. AGN) embedding+meta", "SELDON-RoPE", COL["seldon"], 1.8)]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
    fig.subplots_adjust(wspace=0.42, top=0.84)
    fig.suptitle("Classical features (blue) beat every foundation-model embedding, at every baseline", x=0.06, ha="left",
                 fontsize=13.5, fontweight="bold")
    x = np.arange(4)
    for a, k in zip(ax, ["RMSE", "NMAD"]):
        gy = [guess[b][k] for b in ORDER]
        a.plot(x, gy, color="0.6", ls=(0, (4, 3)), lw=1.5)
        a.text(3.0, gy[-1] + 0.012, "guess the mean", color="0.45", fontsize=9, va="bottom", ha="right")
        ends = []
        for inp, name, c, lw in HL:
            r = rows_x[(rows_x.model == "tabpfn") & (rows_x.input == inp)].set_index("baseline").reindex(ORDER)
            if r[k].isna().all(): continue
            a.plot(x, r[k], color=c, lw=lw, marker="o", ms=7 if lw > 2 else 5.5, mec="white", mew=1.5, zorder=4 if lw > 2 else 3)
            ends.append([r[k].iloc[-1], name, c, lw])
        ends.sort(key=lambda t: t[0])
        for i in range(1, len(ends)):                      # keep end labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.022)
        for yv, name, c, lw in ends:
            a.text(3.08, yv, name, color="#191919", fontsize=9.5, fontweight="bold" if lw > 2 else "normal", va="center")
            a.plot([3.0, 3.06], [yv, yv], color=c, lw=2.5)
        a.set_xticks(x); a.set_xticklabels(["3 months", "1 year", "5 years", "10 years"])
        a.set_xlim(-0.2, 4.0); a.set_ylim(0.15, 0.74)
        a.grid(axis="y", color="0.92"); a.spines[["top", "right"]].set_visible(False)
        a.set_xlabel("light-curve baseline"); a.set_ylabel(f"{k} of log τ_obs (dex)  ↓ better")
        a.set_title({"RMSE": "Typical error (RMSE)", "NMAD": "Scatter of the bulk (NMAD)"}[k], loc="left", fontsize=11)
    F["headline"] = fig_to_b64(fig)

    cmp_html = ("<h3>Other embedding models</h3>"
                "<p>Same light curves, baselines, object-level splits and seeds as above; only the embedding model changes "
                "(<code>scripts/embed.py --model NAME</code>). Target log τ_obs; TabPFN and XGBoost. The bars show each embedding "
                "+ meta; the tables also list embedding-only and classical + embedding + meta.</p>"
                + img(F["cmp"], "log τ_obs on held-out objects, TabPFN (left) and XGBoost (right). Dashed: guessing the mean (RMSE). "
                      "Dark blue: classical features + meta, for reference.") + tabs)
    if "astromer1ztf" in others:
        cmp_html += ("<h4>Astromer1ZTF: does quasar pretraining help?</h4>"
                     "<p><code>Astromer1ZTF</code> is Astromer 1 retrained on ZTF DR20 g-band light curves for the QZO <i>quasar</i> "
                     "catalog (Nakoneczny et al. 2025), whereas Astromer2 was pretrained mostly on MACHO stars "
                     f"({ems('astromer1ztf'):.1f} ms per light curve).</p>"
                     + pca("astromer1ztf", "Astromer1ZTF PCA. Unlike Astromer2, PC1 does not follow brightness (|ρ|=0.01 vs 0.40); "
                           "it follows the number of points (0.54), τ/baseline (0.51) and SF∞ (0.45). τ itself is weak in the top 5 PCs (≤0.18).")
                     + "<div class='box'><b>Takeaway.</b> The quasar-trained Astromer1ZTF is <i>worse</i> than Astromer2 for τ at every "
                       "baseline and for both regressors (e.g. 10 yr, TabPFN + meta: RMSE 0.41 vs 0.35), and adding it to the classical "
                       "features changes nothing (0.274 vs 0.270). Quasar pretraining did not help here. Caveat: the model saw ZTF "
                       "g-band at ZTF cadence; we feed LSST r-band at LSST cadence.</div>")
    if {"chronos_bolt_seq", "chronos_bolt_grid"} & set(others):
        cmp_html += ("<h4>Chronos-Bolt: a general time-series foundation model</h4>"
                     "<p><code>amazon/chronos-bolt-tiny</code> is a forecasting model trained on ordinary (non-astronomy) time series; "
                     "in the StarEmbed benchmark (Li et al. 2026) Chronos embeddings were the best foundation-model embeddings for "
                     "ZTF variable stars, though still behind hand-crafted features for classification. Chronos needs evenly spaced "
                     "values, so we try two inputs:</p><ul>"
                     f"<li><b>seq</b> (StarEmbed recipe): magnitudes in time order, timestamps ignored, all points kept "
                     f"({ems('chronos_bolt_seq'):.1f} ms per light curve on a GPU).</li>"
                     f"<li><b>grid</b> (time-aware): nightly magnitudes averaged into 3-day bins, empty bins left as missing "
                     f"({ems('chronos_bolt_grid'):.1f} ms per light curve).</li></ul>"
                     "<p>Embedding = mean of the encoder patch embeddings over patches with data. Chronos rescales each series to "
                     "mean 0, spread 1, so the embedding cannot see the variability amplitude.</p>"
                     + pca("chronos_bolt_seq", "Chronos-Bolt (seq) PCA: PC1 is almost purely the number of points (|ρ|=0.97); "
                           "τ is ≤0.12 in the top 5 PCs.")
                     + pca("chronos_bolt_grid", "Chronos-Bolt (grid) PCA: PC1 follows the number of points (0.70) and τ/baseline (0.62); "
                           "τ itself is ≤0.16 in the top 5 PCs.")
                     + CHRONOS_TAKEAWAY)
    if "ts2vec" in others:
        lossp = AGN / "results/full/ts2vec_loss.png"
        cmp_html += ("<h4>TS2Vec: a model trained on our own simulated AGN</h4>"
                     "<p>Instead of a pretrained model, we trained Hyrax's TS2Vec (Yue et al. 2022; self-supervised contrastive "
                     "learning, a dilated convolutional encoder; <code>hyrax.models.hyrax_ts2vec</code>) from scratch on a "
                     "<b>separate</b> set of 10,000 newly simulated AGN (same priors and OpSim cadence, different seeds; 34,983 light "
                     "curves over all baselines). No labels are used in training. Input per observation: flux (nJy, from the "
                     "magnitudes) and its error, normalised per object by median and MAD, plus log(1 + time gap); all points kept "
                     "(max_sequence_length 768 ≥ 742 nights); 64-d output, max-pooled over time. Hyrax's model code is used "
                     "unchanged; we fed it from our parquet files with a small training loop rather than Hyrax's <code>train</code> "
                     f"verb. Embedding the 10,540 test light curves takes {ems('ts2vec'):.2f} ms each on a GPU.</p>"
                     + (img(file_b64(lossp), "Training loss (log scale) for the 5-min (blue) and 30-min (orange) runs; same random seed, so the 5-min run is identical to the first 5 min of the 30-min run and lies under it. Held-out = 512 pretraining light curves not used for training. Training loss is higher because training randomly masks points.")
                        if lossp.exists() else "")
                     + pca("ts2vec", "TS2Vec PCA (30-min model, test set). No single top PC tracks τ (|ρ| ≤ 0.18); PC1 follows the number of points (0.42).")
                     + TS2VEC_TAKEAWAY)
    if "seldon" in others:
        cmp_html += ("<h4>SELDON-RoPE: SELDON's rotary-time transformer, trained on our simulated AGN</h4>"
                     "<p>SELDON (SkAI Institute, <code>skai-institute/seldon</code> v1.3.0, BSD-3) is a variational autoencoder built for "
                     "supernovae. Its newest encoder is a <b>RoPE set transformer</b>: every observation attends to every other, and "
                     "rotary position embeddings rotate each observation's query/key by an angle set by its <i>time</i>, so attention "
                     "depends on the time separation of two observations: a natural fit for irregular sampling, with no grid. "
                     "No pretrained SELDON weights are public, so (as for TS2Vec) we trained it ourselves on the same 10,000 pretraining "
                     "AGN, then used <b>only the encoder</b> to embed the test set.</p>"
                     "<ul><li><b>SELDON's code, unchanged</b> (<code>scripts/seldon_rope.py</code>): <code>RopeSetTransformer</code> "
                     "and its preprocessing (time in years; flux → sign·log10(1+|flux/10|), SNANA zero point 27.5, error on the same "
                     "scale). Unlike Chronos, nothing is rescaled per light curve, so the amplitude stays visible.</li>"
                     "<li><b>Our scaffolding</b> (<code>scripts/seldon.py</code>): each night's (time, flux, error) → one linear "
                     "layer (SELDON's 40-band filter embedding dropped: single band); a 6-number variational latent as in SELDON. "
                     "SELDON's supernova spectrum decoder and class/energy model do not apply to one-band, one-class AGN, so training "
                     "uses a small MLP decoder: the encoder sees a random 75% of ≤256 points and the decoder must rebuild all of "
                     "them (Gaussian likelihood + KL). <b>The decoder is discarded</b>; it only teaches the encoder.</li>"
                     "<li><b>Embedding</b> = transformer output mean-pooled over all points of each test light curve. "
                     f"{ems('seldon'):.2f} ms per light curve on a GPU.</li>"
                     "<li><b>Shown here: SELDON's own size</b> (ModularSELDON.yaml: 256-d, 6 layers, 8 heads; 2.8M encoder "
                     "parameters), trained for 15 min on one GPU (76 passes over the pretraining set; held-out loss 2.08 → ≈ −2.1). "
                     "A small version (128-d, 4 layers, 4 heads, 5 min; <code>predictions_seldon_short*.parquet</code>) reached the "
                     "same held-out loss but was worse for every parameter (τ 10 yr 0.37 vs 0.33; M_BH 10 yr 1.00 vs 0.91): "
                     "as for TS2Vec, the reconstruction loss does not predict τ skill, and the gain comes from the larger model.</li></ul>"
                     + SELDON_TAKEAWAY)

# black-hole mass: with / without z, no-embedding control, DRW fit + z
mbh_html = '<p class="todo">M_BH-with-z results not available yet.</p>'
pz_path = AGN / "results/full/predictions_astromer2_z.parquet"
if pred is not None and pz_path.exists():
    from scipy.stats import spearmanr
    pm = pd.concat([pred[(pred.target == "log_mbh") & (pred.feats == "emb+meta")], pd.read_parquet(pz_path)])
    rows = []
    for (m, fs, b), g in pm.groupby(["model", "feats", "baseline"]):
        e = g.y_pred - g.y_true
        rows.append(("TabPFN" if m == "tabpfn" else "XGBoost" if m == "xgb" else "Ridge", fs, b,
                     np.sqrt(np.mean(e ** 2)), spearmanr(g.y_pred, g.y_true)[0]))
    for b, g in drw.dropna(subset=["drw_log_mbh"]).groupby("baseline"):
        e = g.drw_log_mbh - g.log_mbh
        rows.append(("direct DRW fit", "invert τ–M relation, true z", b, np.sqrt(np.mean(e ** 2)), spearmanr(g.drw_log_mbh, g.log_mbh)[0]))
    r = pd.DataFrame(rows, columns=["method", "inputs", "baseline", "RMSE", "rho"])
    out_cols = {}
    for k in ["RMSE", "rho"]:
        pv = r.pivot_table(index=["method", "inputs"], columns="baseline", values=k)[ORDER]
        for b in ORDER: out_cols[f"{k} {b}"] = pv[b]
    mt = pd.DataFrame(out_cols).round(2).reset_index()
    mbh_html = ("<h3>Black-hole mass</h3><p>log M_BH on held-out objects. <b>meta+z</b> is a control with no embedding. "
                f"Guessing the mean gives RMSE {params.log_mbh.std():.2f}; the simulated τ–M scatter (0.1 dex) sets a floor of "
                "≈0.26 dex. Because τ ∝ M<sup>0.38</sup>, an error δ in log τ becomes ≈2.6δ in log M.</p>" + table(mt) +
                "<p><b>Reading:</b> all mass information comes from the light curve (meta+z alone ≈ guessing the mean). "
                "Adding z barely helps because the τ error dominates. With 10 yr, DRW fit + z is best; at 3 mo–1 yr no method "
                "recovers M_BH usefully from a single r-band light curve.</p>")

# ----------------------------------------------------------------------------- every test in one place (all targets)
all_html = ""
if pred is not None:
    ENAME = {"astromer2": "Astromer2", "astromer1ztf": "Astromer1ZTF", "chronos_bolt_seq": "Chronos-Bolt (seq)",
             "chronos_bolt_grid": "Chronos-Bolt (grid)", "ts2vec": "TS2Vec",
             "seldon": "SELDON-RoPE"}
    ECOL = {"classical": "#257de0", "astromer2": "#f47230", "astromer1ztf": "#6a4ce2", "chronos_bolt_seq": "#00b894",
            "chronos_bolt_grid": "#008a17", "ts2vec": "#e24d8b", "seldon": "#c99700", "combo": "#9cc3f0", "drw": "#555555", "control": "#b0b0b0"}
    parts = [pred.assign(emb_model="astromer2")]
    if pz_path.exists():
        parts.append(pd.read_parquet(pz_path).assign(emb_model="astromer2"))
    for e in ENAME:
        if e == "astromer2": continue
        for tag in ["", "_sfm"]:
            p = AGN / f"results/full/predictions_{e}{tag}.parquet"
            if p.exists(): parts.append(pd.read_parquet(p).assign(emb_model=e))
    A = pd.concat(parts, ignore_index=True)
    A = A.drop_duplicates(["split", "baseline", "feats", "model", "target", "object_id", "emb_model"])
    def label(fs, em):
        E = ENAME[em]
        return {"cls+meta": ("classical features + meta", "main", "classical"),
                "meta+z": ("meta + z only (control, no light-curve shape)", "extra", "control"),
                "emb": (f"{E} embedding only", "extra", em), "emb+meta": (f"{E} + meta", "main", em),
                "emb+meta+z": (f"{E} + meta + true z", "extra", em),
                "cls+emb+meta": (f"classical + {E} + meta", "extra", "combo")}[fs]
    A = A[~((A.feats.isin(["cls+meta", "meta+z"])) & (A.emb_model != "astromer2"))]
    recs = []
    for (m, fs, em, t, b), g in A.groupby(["model", "feats", "emb_model", "target", "baseline"]):
        e = g.y_pred - g.y_true; per = g.assign(e=e).groupby("split").e
        inp, kind_, ck = label(fs, em)
        recs.append(dict(model=m, input=inp, kind=kind_, color=ECOL[ck], target=t, baseline=b, em=em, fs=fs,
                         RMSE=float(np.sqrt(np.mean(e ** 2))), NMAD=float(nmad(e.values)), bias=float(np.median(e)),
                         RMSE_sd=float(per.apply(lambda x: np.sqrt(np.mean(x ** 2))).std()),
                         NMAD_sd=float(per.apply(lambda x: nmad(x.values)).std()), n=int(g.object_id.nunique())))
    # direct DRW fit (no training) on the same test objects; M_BH = invert the tau-M relation with the true z
    dcol = {"log_tau_obs": ("drw_log_tau", "direct DRW fit (no training)"),
            "log_sf_inf": ("drw_log_sf_inf", "direct DRW fit (no training)"),
            "log_mbh": ("drw_log_mbh", "direct DRW fit + true z (no training)")}
    guess_all = {}
    for t, (c, nm) in dcol.items():
        ref = A[(A.feats == "cls+meta") & (A.model == "tabpfn") & (A.target == t)][["split", "baseline", "object_id", "y_true"]]
        if c not in drw: continue
        dj = ref.merge(drw[["object_id", "baseline", c]], on=["object_id", "baseline"], how="left")
        guess_all[t] = {}
        for b, g in dj.groupby("baseline"):
            e = (g[c] - g.y_true); per = e.groupby(g.split)
            guess_all[t][b] = dict(RMSE=float(g.groupby("split").y_true.apply(lambda y: np.sqrt(np.mean((y - y.mean()) ** 2))).mean()),
                                   NMAD=float(g.groupby("split").y_true.apply(lambda y: nmad((y - y.median()).values)).mean()))
            e = e.dropna()
            for m in ["tabpfn", "xgb", "ridge"]:
                recs.append(dict(model=m, input=nm, kind="drw", color=ECOL["drw"], target=t, baseline=b,
                                 RMSE=float(np.sqrt(np.mean(e ** 2))), NMAD=float(nmad(e.values)), bias=float(np.median(e)),
                                 RMSE_sd=float(per.apply(lambda x: np.sqrt(np.mean(x.dropna() ** 2))).std()),
                                 NMAD_sd=float(per.apply(lambda x: nmad(x.dropna().values)).std()), n=int(g.object_id.nunique())))
    ALL = pd.DataFrame(recs)
    EXPL = dict(rows=ALL.drop(columns=["em", "fs"]).round(4).to_dict("records"), guess=guess_all, order=ORDER)
    # grouped tables, one per parameter: one block per input (sorted by its best 10-yr RMSE), one row per regressor
    RORD = {"tabpfn": 0, "xgb": 1, "ridge": 2}
    tabs = ""
    for t in ["log_tau_obs", "log_sf_inf", "log_mbh"]:
        T = ALL[(ALL.target == t) & ~((ALL.kind == "drw") & (ALL.model != "tabpfn"))].copy()
        T["regressor"] = np.where(T.kind == "drw", "none (direct fit)", T.model.map(MNAME))
        groups = T.groupby("input").apply(lambda g: g[g.baseline == "10yr"].RMSE.min()).sort_values()
        trained = T[T.kind != "drw"]
        bestR = {b: trained[trained.baseline == b].RMSE.min() for b in ORDER}
        bestN = {b: trained[trained.baseline == b].NMAD.min() for b in ORDER}
        head = ("<tr><th rowspan=2>input</th><th rowspan=2>regressor</th>" + "".join(f"<th colspan=2>{b}</th>" for b in ORDER) +
                "</tr><tr>" + "<th>RMSE</th><th>NMAD</th>" * len(ORDER) + "</tr>")
        body = ""
        TYPE_ORDER = ["classical", "drw", "astromer2", "astromer1ztf", "chronos_bolt_seq", "chronos_bolt_grid", "ts2vec", "seldon"]
        def tkey(g):
            k = g.kind.iloc[0]; fs = g.fs.iloc[0] if k != "drw" else ""
            base = "classical" if fs == "cls+meta" else "drw" if k == "drw" else g.em.iloc[0]
            sub = {"cls+meta": 0, "": 0, "emb+meta": 0, "emb": 1, "emb+meta+z": 2, "cls+emb+meta": 3, "meta+z": 9}.get(fs, 5)
            return (TYPE_ORDER.index(base) if base in TYPE_ORDER else 8) * 10 + sub + (90 if fs == "meta+z" else 0)
        for gi, inp in enumerate(groups.index):
            g = T[T.input == inp]
            tr_ = g[g.kind != "drw"] if (g.kind != "drw").any() else g
            attrs = " ".join(f"data-rmse-{b}='{g[g.baseline == b].RMSE.min():.4f}' data-nmad-{b}='{g[g.baseline == b].NMAD.min():.4f}'"
                             for b in ORDER) + f" data-type='{tkey(g)}'"
            regs = sorted(g.regressor.unique(), key=lambda r: RORD.get(r.lower().replace("xgboost", "xgb"), 9))
            bg = "#f6f9fd" if gi % 2 == 0 else "#ffffff"
            for ri, rg in enumerate(regs):
                gg = g[g.regressor == rg].set_index("baseline")
                cells = ""
                for b in ORDER:
                    for k, best in (("RMSE", bestR), ("NMAD", bestN)):
                        v = gg[k].get(b, np.nan)
                        txt = "–" if pd.isna(v) else f"{v:.2f}"
                        bold = (not pd.isna(v)) and abs(v - best[b]) < 5e-4 and g.kind.iloc[0] != "drw"
                        cells += f"<td style='text-align:right'>{'<b>' if bold else ''}{txt}{'</b>' if bold else ''}</td>"
                first = (f"<td rowspan={len(regs)} style='font-weight:600;border-top:2px solid #ccc'>{inp}</td>" if ri == 0 else "")
                top = " style='border-top:2px solid #ccc'" if ri == 0 else ""
                body += (f"<tbody class='grp' {attrs}>" if ri == 0 else "") + f"<tr style='background:{bg}'>{first}<td{top}>{rg}</td>{cells}</tr>"
            body += "</tbody>"
        g0 = guess_all.get(t, {})
        gl = " · ".join(f"{b}: RMSE {g0[b]['RMSE']:.2f}" for b in ORDER if b in g0)
        tabs += (f"<details{' open' if t == 'log_tau_obs' else ''}><summary><b>{TNAME[t]}</b>: every input, each regressor "
                 f"(dex; bold = best trained result in that column)</summary>"
                 f"<table class='sortable'><thead>{head}</thead>{body}</table><p style='font-size:0.85em;color:#666'>Spread of the true values = guessing the mean: "
                 f"{gl}</p></details>")
    # predicted vs true (10 yr, held-out objects of split 0): classical + meta vs the best embedding + meta, TabPFN
    sc = ALL[(ALL.model == "tabpfn") & (ALL.baseline == "10yr") & (ALL.kind == "main") & (ALL.fs == "emb+meta")]
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.6))
    for c, t in enumerate(["log_tau_obs", "log_sf_inf", "log_mbh"]):
        bestE = sc[sc.target == t].sort_values("RMSE").iloc[0]
        for r_, (fs, em, name, col) in enumerate([("cls+meta", "astromer2", "classical features + meta", ECOL["classical"]),
                                                  ("emb+meta", bestE.em, f"best embedding: {ENAME[bestE.em]} + meta", ECOL[bestE.em])]):
            g = A[(A.model == "tabpfn") & (A.target == t) & (A.baseline == "10yr") & (A.feats == fs) & (A.emb_model == em) & (A.split == 0)]
            a = ax[r_, c]
            lo, hi = np.percentile(np.r_[g.y_true, g.y_pred], [0.5, 99.5]); pad = 0.05 * (hi - lo); lo, hi = lo - pad, hi + pad
            a.plot([lo, hi], [lo, hi], color="0.3", lw=1, ls="--", zorder=1)
            a.scatter(g.y_true, g.y_pred, s=9, color=col, alpha=0.55, lw=0, zorder=2)
            e = g.y_pred - g.y_true; sd = g.y_true.std()
            a.text(0.03, 0.97, f"RMSE {np.sqrt(np.mean(e**2)):.2f}  NMAD {nmad(e.values):.2f}\nR² {1 - np.mean(e**2)/sd**2:.2f}  (n={len(g)})",
                   transform=a.transAxes, va="top", fontsize=9)
            a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
            a.set_xlabel(f"true {TNAME[t]} (simulation input)", fontsize=9); a.set_ylabel(f"predicted {TNAME[t]}", fontsize=9)
            a.set_title(name, fontsize=9.5, loc="left", color="#191919")
            a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Predicted vs true at 10 yr (TabPFN, held-out AGN of one split). Dashed = perfect recovery.", x=0.02, ha="left", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    F["pvt"] = fig_to_b64(fig)
    sort_ctl = ("<div class='xp-ctl' style='margin:8px 0'><b>Sort the tables below by</b> "
                "<select id='srt-k'><option value='rmse'>best RMSE</option><option value='nmad'>best NMAD</option>"
                "<option value='type'>type of input</option></select> at "
                "<select id='srt-b'>" + "".join(f"<option value='{b}'{' selected' if b == '10yr' else ''}>{b}</option>" for b in ORDER) +
                "</select> <span style='color:#666'>(best = lowest over that input's regressors; lower is better)</span></div>")
    tabs = sort_ctl + tabs
    tabs = img(F["pvt"], "Each point is one test AGN; its true value is what we put into the simulation. Top: classical features; bottom: the best embedding for that parameter. "
               "Points flatten toward the middle (slope < 1) where the light curve carries little information: the regressor falls back toward the average.") + tabs
    all_html = ("<h3>Every test in one place</h3>"
                "<div class='box'><b>How to read the numbers.</b> All errors are in <b>dex</b> (log<sub>10</sub> units): "
                "0.1 dex ≈ 26 %, 0.3 dex ≈ a factor of 2, 1 dex = a factor of 10. Error = predicted − true, on AGN the regressor never saw."
                "<ul style='margin:4px 0'><li><b>RMSE</b> (root-mean-square error): the typical size of the error, including the "
                "big misses (squaring makes outliers count a lot).</li>"
                "<li><b>NMAD</b> (normalised median absolute deviation, 1.4826 × median |error − median error|): the scatter of the "
                "<i>bulk</i> of objects, ignoring outliers and any overall offset; equals the standard deviation for Gaussian errors.</li>"
                "<li><b>Guess the mean</b>: predicting the training-set average for every AGN. Anything near it has learned nothing.</li>"
                "<li>Regressors pull predictions toward the mean, so at short baselines a low NMAD can come from that shrinkage "
                "rather than skill; RMSE and the bias plots above show it.</li></ul></div>"
                "<p>What was tested: every embedding model × TabPFN and XGBoost (Astromer2 and classical features also with Ridge), "
                "for τ, SF∞ and M_BH. SF∞ and M_BH use embedding + meta only. The slider panel at the top of section 4 "
                "shows the same numbers, with a parameter switch.</p>"
                "<p><b>Reading:</b> classical features + meta are best for all three parameters at 5–10 yr. "
                "<b>SF∞</b> (amplitude) is the easiest parameter (10 yr: 0.09 dex) and Chronos-Bolt is the worst embedding for it "
                "(0.19–0.23 dex), as expected, because Chronos rescales every light curve and so cannot see the amplitude. "
                "<b>M_BH</b> follows τ (M ∝ τ<sup>1/0.38</sup> amplifies τ errors ≈2.6×): Chronos is the best embedding at 10 yr "
                "(0.84 dex) but still behind classical features (0.76); the DRW fit + true z only becomes competitive at 10 yr (0.82). "
                "At 3 mo–1 yr nothing recovers M_BH usefully (≥1.2 dex).</p>" + tabs)

# runtime
rt = [("Direct DRW fit (eztao, 1 CPU core)", f"{drw.fit_ms.median():.0f} ms / light curve")]
rt.append(("Astromer2 embedding (onnxruntime, 4 CPU threads)", f"{emb.embed_ms.median():.0f} ms / light curve"))
for _e, _n in [("chronos_bolt_seq", "Chronos-Bolt seq"), ("chronos_bolt_grid", "Chronos-Bolt grid")]:
    if (AGN / f"embeddings/full/{_e}.parquet").exists():
        rt.append((f"{_n} embedding (PyTorch, 1 GPU, batches of 64)",
                   f"{pd.read_parquet(AGN / f'embeddings/full/{_e}.parquet', columns=['embed_ms']).embed_ms.median():.1f} ms / light curve"))
z1_emb = AGN / "embeddings/full/astromer1ztf.parquet"
if z1_emb.exists():
    rt.append(("Astromer1ZTF embedding (onnxruntime, 4 CPU threads)",
               f"{pd.read_parquet(z1_emb, columns=['embed_ms']).embed_ms.median():.1f} ms / light curve"))
if cls_feat_path.exists():
    rt.append(("Classical features (light-curve package + structure function)",
               f"{pd.read_parquet(cls_feat_path, columns=['feat_ms']).feat_ms.median():.1f} ms / light curve"))
if pred is not None:
    for m, s in pred.groupby("model"):
        per = (s.groupby(["split", "baseline", "feats", "target"]).apply(lambda g: g.pred_s.iloc[0] / len(g))).median()
        fit = s.groupby(["split", "baseline", "feats", "target"]).fit_s.first().median()
        rt.append((f"{m}: predict (after a one-off fit of {fit:.0f} s on ~2400 objects)", f"{1e3 * per:.2f} ms / object"))
rt_html = table(pd.DataFrame(rt, columns=["step", "time"]))

# ----------------------------------------------------------------------------- light-curve browser data
rng = np.random.default_rng(1)
p10 = params.copy()
if pred is not None:   # prefer objects with predictions (test set of split 0)
    p10 = p10[p10.object_id.isin(pred[(pred.split == 0)].object_id.unique())]
pick = []
for ft in ["DDF", "WFD"]:
    s = p10[p10.field_type == ft].sort_values("log_tau_obs")
    pick += list(s.object_id.iloc[np.linspace(0, len(s) - 1, 20).astype(int)])
objs = []
for oid in pick:
    pr = params[params.object_id == oid].iloc[0]
    full = lc[(lc.object_id == oid) & (lc.baseline == "10yr")].iloc[0]
    o = {"id": int(oid), "field": pr.field, "type": pr.field_type, "z": round(pr.z, 2), "logM": round(pr.log_mbh, 2),
         "tau": round(10 ** pr.log_tau_obs, 1), "sf": round(10 ** pr.log_sf_inf, 3), "mag": round(pr.mean_mag, 2),
         "t": np.round(full.time, 1).tolist(), "m": np.round(full.mag, 3).tolist(), "e": np.round(full.mag_err, 3).tolist(),
         "b": {}}
    for r in lc[lc.object_id == oid].itertuples():
        f = drw[(drw.object_id == oid) & (drw.baseline == r.baseline)]
        entry = {"days": int(r.baseline_days), "n": int(r.n_obs),
                 "drw": None if f.empty or np.isnan(f.drw_log_tau.iloc[0]) else round(10 ** f.drw_log_tau.iloc[0], 1)}
        if pred is not None:
            q = pred[(pred.object_id == oid) & (pred.baseline == r.baseline) & (pred.split == 0) &
                     (pred.target == "log_tau_obs") & (pred.feats == "emb+meta")]
            for m in ["tabpfn", "xgb", "ridge"]:
                qq = q[q.model == m]
                entry[m] = None if qq.empty else round(10 ** qq.y_pred.iloc[0], 1)
        o["b"][r.baseline] = entry
    objs.append(o)

# ----------------------------------------------------------------------------- page
counts = meta.groupby("field_type").object_id.nunique().to_dict()
XP_HTML = r"""<h3>Results at a glance</h3>
<p>Move the slider to change the light-curve length. Bars are sorted best (top) to worst; shorter = better.
Hover a bar for its split-to-split spread.</p>
<div class="xp">
  <div class="xp-ctl">
    <label class="xp-slider">baseline <input type="range" id="xp-b" min="0" max="3" step="1" value="3"><b id="xp-bl"></b></label>
    <span class="xp-seg" id="xp-metric"><button data-v="RMSE" class="on">RMSE</button><button data-v="NMAD">NMAD</button></span>
    <span class="xp-seg" id="xp-target"><button data-v="log_tau_obs" class="on">τ</button><button data-v="log_sf_inf">SF∞</button><button data-v="log_mbh">M_BH</button></span>
    <span class="xp-seg" id="xp-model"><button data-v="tabpfn" class="on">TabPFN</button><button data-v="xgb">XGBoost</button><button data-v="ridge">Ridge</button></span>
    <label><input type="checkbox" id="xp-all"> also show embedding-only, classical + embedding, + z and the no-light-curve control</label>
  </div>
  <p id="xp-say" class="xp-say"></p>
  <svg id="xp-svg" width="100%"></svg>
  <div class="xp-key"><span style="background:#257de0"></span>classical + meta <span style="background:#f47230"></span>Astromer2
  <span style="background:#6a4ce2"></span>Astromer1ZTF <span style="background:#00b894"></span>Chronos-Bolt seq
  <span style="background:#008a17"></span>Chronos-Bolt grid <span style="background:#e24d8b"></span>TS2Vec <span style="background:#c99700"></span>SELDON-RoPE <span style="background:#9cc3f0"></span>classical + embedding + meta
  <span style="background:#555"></span>direct DRW fit &nbsp; <i style="border-top:2px dashed #999;width:18px;display:inline-block;vertical-align:middle"></i> guess the mean</div>
  <div id="xp-tip" class="xp-tip"></div>
</div>
"""
XP_JS = r"""
(function(){
const D = __XP__; if (!D) return;
const BL = {"3mo":"3 months","1yr":"1 year","5yr":"5 years","10yr":"10 years"};
let st = {b:3, metric:"RMSE", model:"tabpfn", all:false, target:"log_tau_obs"};
const TN = {"log_tau_obs":"log τ_obs","log_sf_inf":"log SF∞","log_mbh":"log M_BH"};
const svg = document.getElementById('xp-svg'), tip = document.getElementById('xp-tip');
const NS = "http://www.w3.org/2000/svg";
function el(t, a, p){ const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
function seg(id, key){ document.querySelectorAll('#'+id+' button').forEach(btn => btn.onclick = () => {
  document.querySelectorAll('#'+id+' button').forEach(x => x.classList.remove('on')); btn.classList.add('on'); st[key] = btn.dataset.v; draw(); }); }
seg('xp-metric','metric'); seg('xp-model','model'); seg('xp-target','target');
document.getElementById('xp-b').oninput = e => { st.b = +e.target.value; draw(); };
document.getElementById('xp-all').onchange = e => { st.all = e.target.checked; draw(); };
function draw(){
  const b = D.order[st.b], k = st.metric;
  document.getElementById('xp-bl').textContent = BL[b];
  let rows = D.rows.filter(r => r.target === st.target && r.baseline === b && r.model === st.model && (st.all || r.kind === 'main' || r.kind === 'drw'));
  if (!rows.length) { svg.innerHTML = ''; document.getElementById('xp-say').textContent = 'No results for this combination.'; return; }
  rows.sort((p, q) => p[k] - q[k]);
  const CL = 'classical features + meta';
  const cls = rows.find(r => r.input === CL);
  const emb = rows.filter(r => r.kind === 'main' && r.input !== CL);
  const best = emb.reduce((p, q) => q[k] < p[k] ? q : p, emb[0]);
  const nWorse = emb.filter(r => r[k] > cls[k]).length;
  const RN = {tabpfn:'TabPFN', xgb:'XGBoost', ridge:'Ridge'}[st.model];
  document.getElementById('xp-say').innerHTML = (cls && best) ? `${TN[st.target]}, ${BL[b]}, ${RN}: <b>classical + meta ${k} ${cls[k].toFixed(3)} dex</b>. `
    + `Best embedding: ${best.input.replace(' + meta','')} ${best[k].toFixed(3)} (<b>${best[k] >= cls[k] ? '+' : ''}${(best[k]-cls[k]).toFixed(3)}</b> dex). `
    + `${nWorse} of ${emb.length} embeddings are worse than classical features.` : `${TN[st.target]}, ${BL[b]}, ${RN}.`;
  const W = svg.clientWidth || 860, L = 330, R = 70, H = 26, top = 8, gq = ((D.guess[st.target] || {})[D.order[st.b]] || {})[k] || 1, xmax = Math.max(1.0, Math.min(Math.max(...rows.map(r => r[k])), 1.5 * gq)) * 1.02;
  const hgt = top + rows.length * H + 30; svg.setAttribute('height', hgt); svg.innerHTML = '';
  const X = v => L + (W - L - R) * Math.min(v, xmax) / xmax;
  Array.from({length: 40}, (_, i) => i * (xmax > 1.6 ? 0.5 : 0.2)).filter(t => t <= xmax).forEach(t => {
    el('line', {x1:X(t), x2:X(t), y1:top, y2:top + rows.length*H, stroke:'#eee'}, svg);
    el('text', {x:X(t), y:top + rows.length*H + 16, 'text-anchor':'middle', 'font-size':11, fill:'#666'}, svg).textContent = t.toFixed(1); });
  el('text', {x:L + (W-L-R)/2, y:hgt - 2, 'text-anchor':'middle', 'font-size':11, fill:'#666'}, svg).textContent = k + ' of ' + TN[st.target] + ' (dex), shorter is better';
  rows.forEach((r, i) => {
    const y = top + i*H, isC = r.input === CL;
    if (isC) el('rect', {x:0, y:y, width:W, height:H, fill:'#eef5fd'}, svg);
    const lab = el('text', {x:L - 8, y:y + H/2 + 4, 'text-anchor':'end', 'font-size':12.5, fill:'#191919', 'font-weight': isC ? 700 : 400}, svg);
    lab.textContent = r.input;
    const w = Math.max(2, X(r[k]) - L), bar = el('path', {d:`M${L},${y+5}h${w-4}a4,4 0 0 1 4,4v${H-18}a4,4 0 0 1 -4,4h${-(w-4)}z`, fill:r.color, opacity: r.kind === 'extra' ? 0.55 : 1}, svg);
    el('text', {x:X(r[k]) + 6, y:y + H/2 + 4, 'font-size':12, fill:'#191919', 'font-weight': isC ? 700 : 400}, svg).textContent = r[k] >= xmax ? '>' + xmax.toFixed(1) : r[k].toFixed(3);
    const hit = el('rect', {x:0, y:y, width:W, height:H, fill:'transparent'}, svg);
    hit.onmousemove = ev => { tip.style.display = 'block'; tip.style.left = (ev.offsetX + 14) + 'px'; tip.style.top = (ev.offsetY + 10) + 'px';
      tip.innerHTML = `<b>${r.input}</b><br>RMSE ${r.RMSE.toFixed(3)} ± ${r.RMSE_sd.toFixed(3)}<br>NMAD ${r.NMAD.toFixed(3)} ± ${r.NMAD_sd.toFixed(3)}<br><span style="color:#666">± = std over 3 random splits · ${r.n} AGN tested</span>`; bar.setAttribute('stroke', '#191919'); };
    hit.onmouseleave = () => { tip.style.display = 'none'; bar.removeAttribute('stroke'); };
  });
  const g = (D.guess[st.target] || {})[b] ? D.guess[st.target][b][k] : 99;
  if (g <= xmax) { el('line', {x1:X(g), x2:X(g), y1:top - 4, y2:top + rows.length*H, stroke:'#999', 'stroke-width':2, 'stroke-dasharray':'5 4'}, svg);
    el('text', {x:X(g) + 4, y:top + rows.length*H - 4, 'font-size':10.5, fill:'#666'}, svg).textContent = 'guess the mean'; }
}
window.addEventListener('resize', draw); draw();
})();
"""
SORT_JS = r"""
(function(){
const k = document.getElementById('srt-k'), b = document.getElementById('srt-b'); if (!k) return;
function go(){
  const key = k.value === 'type' ? 'type' : k.value + '-' + b.value;
  b.disabled = k.value === 'type';
  document.querySelectorAll('table.sortable').forEach(t => {
    const gs = Array.from(t.querySelectorAll('tbody.grp'));
    gs.sort((p, q) => (+p.getAttribute('data-' + key)) - (+q.getAttribute('data-' + key)));
    gs.forEach((g, i) => { t.appendChild(g); g.querySelectorAll('tr').forEach(r => r.style.background = i % 2 ? '#ffffff' : '#f6f9fd'); });
  });
}
k.onchange = go; b.onchange = go; go();
})();
"""
XP_CSS = """
.xp{position:relative;border:1px solid #e3e3e3;border-radius:8px;padding:12px 14px;margin:10px 0 18px;background:#fff}
.xp-ctl{display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:0.92em}
.xp-slider input{vertical-align:middle;width:180px;margin:0 8px}
.xp-seg button{border:1px solid #c9c9c9;background:#fff;padding:3px 10px;cursor:pointer;font:inherit}
.xp-seg button:first-child{border-radius:5px 0 0 5px}.xp-seg button:last-child{border-radius:0 5px 5px 0}.xp-seg button+button{border-left:none}
.xp-seg button.on{background:#257de0;color:#fff;border-color:#257de0}
.xp-say{font-size:1.02em;margin:10px 0 4px}
.xp-key{font-size:0.82em;color:#444;margin-top:4px}.xp-key span{display:inline-block;width:11px;height:11px;border-radius:2px;margin:0 4px 0 10px;vertical-align:-1px}
.xp-tip{position:absolute;display:none;pointer-events:none;background:#fff;border:1px solid #ccc;border-radius:6px;padding:6px 9px;font-size:0.85em;box-shadow:0 2px 8px rgba(0,0,0,.12)}
"""
CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1150px;margin:0 auto;padding:24px;color:#222;line-height:1.5}
h1{margin-bottom:0} .sub{color:#666;margin-top:4px} h2{border-bottom:2px solid #eee;padding-bottom:4px;margin-top:40px}
figure{margin:12px 0} figure img{max-width:100%} figcaption{color:#555;font-size:0.9em}
table{border-collapse:collapse;font-size:0.9em;margin:8px 0} th,td{border:1px solid #ddd;padding:4px 8px;text-align:right}
th{background:#f6f6f6} td:first-child,th:first-child{text-align:left}
code,pre{background:#f6f8fa;border-radius:4px} code{padding:1px 4px} pre{padding:10px;overflow-x:auto;font-size:0.85em}
.box{background:#f6f8fa;border-left:4px solid #4c72b0;padding:10px 14px;margin:12px 0}
.todo{color:#a33;font-style:italic} .flow{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:12px 0}
.flow div{background:#eef3fb;border:1px solid #c9d6ee;border-radius:6px;padding:6px 10px;font-size:0.9em}
.flow span{color:#888} #lcplot{width:100%;height:330px;border:1px solid #eee} select{font-size:1em;padding:3px}
details{margin:6px 0 14px} summary{cursor:pointer;color:#4c72b0}
"""
JS = """
const OBJS = __DATA__; const BCOL = {"3mo":"#d62728","1yr":"#ff7f0e","5yr":"#2ca02c","10yr":"#1f77b4"};
const sel = document.getElementById('objsel');
OBJS.forEach((o,i)=>{const op=document.createElement('option'); op.value=i;
  op.text=`#${o.id}  ${o.type} (${o.field})  τ_obs=${o.tau} d  r=${o.mag}`; sel.appendChild(op);});
function draw(){
  const o = OBJS[sel.value], svg = document.getElementById('lcplot'); const W = svg.clientWidth, H = 330, P = 45;
  const tmax = Math.max(...o.t), lo = Math.min(...o.m.map((m,i)=>m-o.e[i])), hi = Math.max(...o.m.map((m,i)=>m+o.e[i]));
  const X = t => P + (W-2*P)*t/tmax, Y = m => P/2 + (H-1.5*P)*(m-lo)/(hi-lo);
  let s = '';
  for (const b in o.b) { if (b==='10yr') continue; const x = X(o.b[b].days);
    s += `<line x1="${x}" x2="${x}" y1="10" y2="${H-P}" stroke="${BCOL[b]}" stroke-dasharray="5,4"/>`+
         `<text x="${x+3}" y="20" fill="${BCOL[b]}" font-size="11">${b}</text>`; }
  o.t.forEach((t,i)=>{ const x=X(t), y=Y(o.m[i]);
    s += `<line x1="${x}" x2="${x}" y1="${Y(o.m[i]-o.e[i])}" y2="${Y(o.m[i]+o.e[i])}" stroke="#bbb"/><circle cx="${x}" cy="${y}" r="1.8" fill="#333"/>`; });
  s += `<line x1="${P}" x2="${W-P}" y1="${H-P}" y2="${H-P}" stroke="#888"/><text x="${W/2}" y="${H-12}" font-size="12" text-anchor="middle">days since first r-band night</text>`;
  s += `<text x="12" y="${H/2}" font-size="12" transform="rotate(-90 12 ${H/2})" text-anchor="middle">r mag (brighter ↑)</text>`;
  [0, tmax/2, tmax].forEach(t=>{ s += `<text x="${X(t)}" y="${H-P+14}" font-size="10" text-anchor="middle">${Math.round(t)}</text>`; });
  [lo, (lo+hi)/2, hi].forEach(m=>{ s += `<text x="${P-4}" y="${Y(m)+3}" font-size="10" text-anchor="end">${m.toFixed(2)}</text>`; });
  svg.innerHTML = s;
  let t = `<p><b>Truth:</b> τ_obs = <b>${o.tau} d</b>, SF∞ = ${o.sf} mag, log M_BH = ${o.logM}, z = ${o.z}, mean r = ${o.mag}</p>`+
          `<table><tr><th>baseline</th><th>nights</th><th>τ/baseline</th><th>DRW fit τ [d]</th><th>TabPFN τ [d]</th><th>XGBoost τ [d]</th><th>Ridge τ [d]</th></tr>`;
  ["3mo","1yr","5yr","10yr"].forEach(b=>{ const e=o.b[b]; if(!e) return; const f=v=>v===undefined||v===null?'–':v;
    t += `<tr><td style="color:${BCOL[b]}">${b}</td><td>${e.n}</td><td>${(o.tau/e.days).toFixed(2)}</td><td>${f(e.drw)}</td><td>${f(e.tabpfn)}</td><td>${f(e.xgb)}</td><td>${f(e.ridge)}</td></tr>`; });
  document.getElementById('lcinfo').innerHTML = t + '</table><p style="font-size:0.85em;color:#666">Model predictions: Astromer2 embedding + meta columns, split 0 (this object was in the held-out test set).</p>';
}
sel.onchange = draw; window.onresize = draw; draw();
"""

page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Do light-curve foundation models encode AGN variability physics?</title><style>{CSS}{XP_CSS}</style></head><body>
<h1>Do light-curve foundation-model embeddings encode AGN variability physics?</h1>
<p class="sub">SkAI × LINCC Frameworks hack week “Deploying Foundation Models on the Rubin Alert Stream”, Chicago, Dec 2026</p>

<div class="box"><b>Question.</b> From the embedding of an LSST-like light curve, can a tabular foundation model (TabPFN) recover the
damped-random-walk (DRW) timescale τ, the variability amplitude SF∞ and the black-hole mass, and how does that compare with a
classical direct DRW fit? For a DRW, τ (the bend) and SF∞ (the amplitude) fully define the power spectrum.<br>
<b>Key axis:</b> τ_obs / baseline. <b>Science hook:</b> can Rubin's first months or year already measure τ, and hence M_BH, for low-mass AGN?</div>

<div class="box"><b>Bottom line</b> (log τ_obs on held-out AGN; details in section 4)
<ul style="margin:6px 0 0 0">
<li><b>Embeddings carry some τ information, but less than 28 hand-made statistics.</b> Of three pretrained light-curve models and one
two models we trained ourselves on simulated AGN (TS2Vec; SELDON's RoPE transformer), none beats classical features + meta; adding an embedding to the classical
features changes the error by ≤0.01 dex.</li>
<li><b>Which foundation model matters more than what it was trained on.</b> At 10 yr (TabPFN, RMSE): general-purpose Chronos-Bolt 0.30,
SELDON-RoPE trained on our simulated AGN 0.33, star-trained Astromer2 0.35, TS2Vec trained on our simulated AGN 0.35, quasar-trained Astromer1ZTF 0.41; classical features 0.27.
Chronos fails on short (3 mo, 1 yr) light curves. Training TS2Vec longer lowered its loss but did not improve τ.
SELDON's RoPE transformer (time-aware attention), trained 15 min on simulated AGN, is the best embedding at 3 mo–5 yr and has the best SF∞ of any embedding.</li>
<li><b>TabPFN ≈ XGBoost ≈ Ridge on embeddings</b> (the input, not the regressor, is the bottleneck), but TabPFN needs ~3× fewer labelled AGN.</li>
<li><b>Short baselines are hard for every method:</b> when τ_obs is longer than the light curve, regressors shrink toward the mean and the
direct DRW fit is biased low.</li>
</ul></div>
{img(F['headline'], 'All inputs fed to the same regressor (TabPFN) and scored on the same held-out AGN. The blue line (classical features + meta) is lowest at every baseline; every foundation-model embedding sits above it. Explore every combination in section 4, “Results at a glance”.') if 'headline' in F else ''}

<h2>1. Pipeline</h2>
<div class="flow"><div>Rubin OpSim v5.3.7<br>real visit times + depths</div><span>→</span>
<div>LightCurveLynx + EzTaoX<br>DRW (ekq.Exp), LSST noise</div><span>→</span>
<div>nightly average,<br>baseline cuts</div><span>→</span>
<div>features per light curve<br>pretrained: Astromer2 · Astromer1ZTF · Chronos-Bolt<br>trained by us: TS2Vec (64-d) · SELDON-RoPE (256-d)<br>or 28 classical features</div><span>→</span>
<div>TabPFN / XGBoost / Ridge<br>→ τ, SF∞, M_BH</div></div>
<div class="flow"><div>same light curves</div><span>→</span><div>direct DRW fit (eztao, celerite GP)</div><span>→</span><div>τ, SF∞ (classical baseline)</div></div>
<div class="flow"><div>10,000 <i>separate</i> simulated AGN<br>(same recipe, new seeds)</div><span>→</span><div>Hyrax TS2Vec (contrastive)<br>SELDON-RoPE (reconstruction; decoder discarded)<br>no labels</div><span>→</span><div>trained encoder → embeds the 3000 test AGN</div></div>

<h2>2. Simulations</h2>
<p><b>{len(params)} AGN</b> ({counts.get('DDF', 0)} in the 5 deep-drilling fields, {counts.get('WFD', 0)} at random WFD positions; DDF is
over-sampled on purpose so short baselines have enough data). Each AGN is simulated once over 10 years and then cut into copies of
the <i>same</i> AGN at shorter baselines, so accuracy changes come from the baseline alone. {len(lc)} (object, baseline) light curves in total.</p>
<ul>
<li><b>Answer key:</b> log M_BH ~ U(5, 10); z ~ U(0.1, 3); SF∞ log-uniform 0.05–0.5 mag; mean r ~ U(19, 24).
τ<sub>rest</sub>(2500 Å) = 107 d (M/10⁸)<sup>0.38</sup> (Burke+2021) with 0.1 dex scatter, × (λ<sub>rest</sub>/2500 Å)<sup>0.17</sup>
(MacLeod+2010), λ<sub>rest</sub> = 6200 Å/(1+z); τ<sub>obs</sub> = τ<sub>rest</sub>(1+z).</li>
<li><b>Sky positions:</b> 50 % of AGN in the 5 deep-drilling fields (COSMOS, XMM-LSS, ECDFS, ELAIS-S1, EDFS; random offset ≤ 1°),
50 % at 337 WFD positions (random points with ≥ 120 r-band visits, > 5° from any DDF; offset ≤ 0.5°). Each AGN gets every r-band visit
of the OpSim run that covers its position.</li>
<li><b>Variability:</b> DRW = EzTaoX <code>ekq.Exp</code> kernel, k(Δt) = σ² e<sup>−Δt/τ</sup>, σ = SF∞/√2 (mag), via
LightCurveLynx <code>EzTaoXWrapperModel</code>. (We did <i>not</i> use LightCurveLynx's built-in <code>AGN</code> model: v0.8.3 draws
uniform instead of Gaussian steps and scales τ linearly with wavelength.)</li>
<li><b>Noise and magnitude errors:</b> r band, OpSim <code>baseline_v5.3.7_10yrs</code>. LightCurveLynx's LSST noise model
(<code>SurveyInfo(survey_name="LSST")</code>) gives each visit a flux error from that visit's observing conditions, and Gaussian noise of
that size is added to the flux (nJy; visits with flux ≤ 0 dropped). Then mag = 31.4 − 2.5 log<sub>10</sub>(flux) and
mag_err = 1.0857 × flux_err / flux.</li>
<li><b>Nightly averaging:</b> visits in the same night are combined with an inverse-variance weighted mean; the nightly error is
√(1/Σw + 0.005²): a <b>0.005 mag systematic floor</b> (Ivezić+2019) added in quadrature, so averaging many visits cannot beat
systematics. No quality cut on faint points.</li>
<li><b>Baselines</b> from each object's first r-band night: DDF 3 mo / 1 / 5 / 10 yr, WFD 1 / 5 / 10 yr. Fewer than 10 nights → flagged not measurable.</li>
</ul>
<table><tr><th>set</th><th>used for</th><th>AGN</th><th>DDF / WFD</th><th>light curves</th><th>random seeds</th><th>simulation time</th></tr>
<tr><td>test set (<code>data/sims/full</code>)</td><td>every regression (split 80/20 by object, 3 times), DRW fits, all embeddings</td><td>3,000</td><td>1,540 / 1,460</td><td>10,540</td><td>1000–1011</td><td>~3 min (12 parallel chunks)</td></tr>
<tr><td>pretraining set (<code>data/sims/pretrain</code>)</td><td>training TS2Vec and SELDON-RoPE only, never in a regression; no shared objects</td><td>10,000</td><td>4,983 / 5,017</td><td>34,983</td><td>2000–2039</td><td>~15 min (40 parallel chunks)</td></tr>
</table>
<p style="font-size:0.9em">Both sets use the identical recipe; their parameter distributions agree to ≤ 0.02 (e.g. log τ_obs 2.22 ± 0.57 in both).
Simulation speed ≈ 1 s per AGN (JAX recompiles the EzTaoX model per object), hence the parallel chunks.</p>
{img(F['params'], 'True parameter distributions (the answer key).')}
{img(F['cadence'], 'Nights per light curve. WFD after 1 year has a median of ~8 r-band nights: too few for any method.')}

<h3>Explore the light curves</h3>
<p>Pick an AGN: the full 10-yr light curve, the cuts used for shorter baselines, and what each method recovered.</p>
<select id="objsel"></select>
<svg id="lcplot"></svg><div id="lcinfo"></div>

<h3>Checks</h3>
{img(file_b64(AGN / 'results/full/checks.png'), 'Simulation checks: (c) measured/theoretical structure function ≈ 1 at all lags, (d) errors follow Ivezić+2019, (e) light-curve rms = input σ, (f) coverage of τ/baseline.')}

<h2>3. Embeddings</h2>
<p>Astromer2 (<code>Astromer2.from_hf(output="mean")</code>): single band, magnitudes only (errors are not used), 200-point windows
averaged. PCA of the standardised embeddings, colored by true τ (top) and brightness (bottom):</p>
{img(file_b64(AGN / 'results/full/astromer2_pca.png'), 'PC1 correlates with mean magnitude (|ρ|=0.40) and τ (0.33); PC2 with SF∞ (0.62). Faint AGN and short-τ AGN overlap: noise looks like fast variability.')}
<p>Astromer2 is the main model in this page. Two more were tried with the identical pipeline (section 4, “Other embedding models”):
<b>Astromer1ZTF</b> (Astromer 1 retrained on ZTF quasars) and <b>Chronos-Bolt</b> (a general time-series forecaster, the best
foundation model in the StarEmbed benchmark of ZTF variable stars). As a non-learned control we also use 28 classical features.</p>

<h2>4. Results</h2>
{XP_HTML if EXPL else ''}
<h3>Direct DRW fit (classical baseline)</h3>
{img(F['drw'], 'DRW-fit vs true log τ_obs. Dashed: the fit cannot return τ longer than the light curve.')}
{table(drw_tab)}
<h3>Main result: error in log τ vs τ_obs/baseline</h3>
{img(F['main'], 'Top: median bias; bottom: scatter. Dashed black = direct DRW fit; solid = regressors on Astromer2 embeddings (held-out objects, 3 random object-level splits).')}
{res_tab_html}
{cls_html}
{cmp_html}
<h3>Learning curve: how many labelled AGN does each regressor need?</h3>
{img(file_b64(AGN / 'results/full/learning_curve.png'), 'RMSE in log τ_obs vs number of training AGN (mean ± std over 3 splits; same test set at every size). Dotted: guessing the mean. TabPFN is best at almost every size; its lead is largest with few training objects: at 10 yr, TabPFN with 100 AGN matches XGBoost with ~300 and beats Ridge with 2400.')}
{mbh_html}
{all_html}
<h3>Runtime</h3>
{rt_html}

<h2>5. Where everything is and how it was made</h2>
<pre>
agn_fm/
├── env.sh                 source first: loads site.sh, venv, caches (no secrets)
├── site.example.sh        template for machine-specific settings → copy to site.sh
├── requirements.txt       packages installed in the venv
├── scripts/
│   ├── simulate_agn.py    1. draw parameters, LightCurveLynx+EzTaoX simulation, nightly mags, baseline cuts
│   ├── run_sims_full.sbatch   12 parallel chunks × 250 AGN → merge_chunks.py → check_sims.py
│   ├── embed.py           2. embedding per light curve, --model astromer2|astromer1ztf|chronos_bolt_seq|chronos_bolt_grid   (run_embed_full.sbatch)
│   ├── classical_features.py  28 hand-made features   (run_classical_full.sh)
│   ├── learning_curve.py  accuracy vs number of training AGN   (run_learning_curve.sh)
│   ├── run_pretrain_sims_and_astraclr.sbatch  10,000-AGN pretraining set (+ AstraCLR side test)
│   ├── ts2vec.py          Hyrax TS2Vec: train on the pretraining set, embed the test set (run_ts2vec.sbatch; separate Hyrax venv)
│   ├── plot_ts2vec_loss.py    TS2Vec loss curve
│   ├── seldon.py          SELDON-RoPE encoder: train on the pretraining set, embed the test set with the encoder only (run_seldon.sbatch)
│   ├── seldon_rope.py     SELDON's RopeSetTransformer + preprocessor, copied verbatim (BSD-3)
│   ├── check_embeddings.py    PCA + correlation table
│   ├── fit_drw.py         3. direct DRW fit per light curve        (run_drw_full.sbatch, 16 parallel)
│   ├── regress.py         4. Ridge / XGBoost / TabPFN v2           (run_regress_parallel.sh)
│   ├── make_report.py     5. this page
│   └── check_tabpfn_key.py    verify the TabPFN key without printing it
├── notebooks/02_drw_fit.ipynb DRW-fit inspection
├── data/        (not in git) opsim/ OpSim db, sims/{{prototype,full,pretrain}}/ params + light curves
├── models/      (not in git) trained TS2Vec and SELDON-RoPE encoder weights
├── embeddings/  (not in git) {{prototype,full}}/{{astromer2,astromer1ztf,chronos_bolt_seq,chronos_bolt_grid,classical}}.parquet
├── results/     figures; drw_fit.parquet, predictions_{{embedding}}{{tag}}.parquet, learning_curve_*.parquet (not in git)
├── logs/        (not in git) Slurm + per-baseline regression logs
└── docs/index.html        this page
</pre>
<p><b>Reproduce</b> (seeds fixed; OpSim from
<code>https://s3df.slac.stanford.edu/data/rubin/sim-data/sims_featureScheduler_runs5.3/baseline/baseline_v5.3.7_10yrs.db</code>
→ <code>data/opsim/</code>):</p>
<pre>source env.sh
sbatch scripts/run_sims_full.sbatch          # 3000 AGN, ~3 min
sbatch scripts/run_embed_full.sbatch         # Astromer2, ~4 min
sbatch --export=ALL,MODEL="astromer1ztf chronos_bolt_seq chronos_bolt_grid" scripts/run_embed_full.sbatch   # other models, ~3 min
bash scripts/run_classical_full.sh           # 28 classical features
sbatch scripts/run_drw_full.sbatch           # DRW fits, ~1 min
srun --gpus-per-node=1 --cpus-per-task=64 --mem=128g --time=01:30:00 bash scripts/run_regress_parallel.sh   # Astromer2, all targets
#   other embeddings (τ only), inside the same kind of allocation, ~2 min each:
#   EMB=chronos_bolt_seq bash scripts/run_regress_parallel.sh "" --models tabpfn xgb --targets log_tau_obs --feats emb emb+meta cls+emb+meta
bash scripts/run_learning_curve.sh
sbatch scripts/run_pretrain_sims_and_astraclr.sbatch           # 10,000 pretraining AGN, ~15-20 min
sbatch --time=00:45:00 --export=ALL,ARGS="train --minutes 30 --tag long" scripts/run_ts2vec.sbatch   # TS2Vec, 30 min, 1 GPU
sbatch --export=ALL,ARGS="embed --tag long --out ts2vec" scripts/run_ts2vec.sbatch
#   then: EMB=ts2vec bash scripts/run_regress_parallel.sh "" --models tabpfn xgb --targets log_tau_obs --feats emb emb+meta
python scripts/seldon.py train --minutes 15 --tag long          # SELDON-RoPE, SELDON's config (256-d, 6 layers, 8 heads), 1 GPU
python scripts/seldon.py embed --tag long --out seldon           # encoder only -> seldon (+ seldon_z)
#   then: EMB=seldon bash scripts/run_regress_parallel.sh "" --models tabpfn xgb --targets log_tau_obs --feats emb emb+meta
#         EMB=seldon bash scripts/run_regress_parallel.sh _sfm --models tabpfn xgb --targets log_sf_inf log_mbh --feats emb+meta
#   small version: train --minutes 5 --tag short --d_model 128 --layers 4 --heads 4; embed --tag short --out seldon_short
python scripts/make_report.py</pre>

<h2>6. Caveats and next steps</h2>
<ul>
<li>TabPFN <b>v2</b> (no account needed); TabPFN 3.5 is a one-line switch once its API key works.</li>
<li>M_BH: tested with the true z as an extra column (stand-in for a spectroscopic z); it helps little because the τ error, amplified ≈2.6× into log M, dominates.</li>
<li>Single band (r) only; multi-band light curves would help WFD at short baselines. ATCAT (multi-band LSST transformer) was
considered but not used: it is a supervised ELAsTiCC classifier with no embedding interface and weights that are hard to run on new data.</li>
<li><b>AstraCLR (not included in the results).</b> We also tried <code>light_curve.embed.AstraCLR</code> (contrastive
transformer pretrained on ZTF g, r, i jointly). We could only feed it r-band, and its single-band packing holds 350 points, so long
light curves were split into 350-point windows and averaged (or thinned to 350 points). It was the weakest model at 5–10 yr and the only
one that got <i>worse</i> from 5 to 10 yr (TabPFN + meta RMSE at 10 yr 0.52, close to guessing the mean). Likely causes: one band
instead of three, and 10-yr light curves extending ~5 yr past the time range (MJD 58194–59951) it was trained on. Because the input
was not what the model expects, we do not treat this as a fair test of AstraCLR.</li>
<li>Embedding inputs differ from the models' training data: Astromer1ZTF saw ZTF g-band; Chronos-Bolt saw no astronomy and rescales each
series, so it cannot see the amplitude. Each embedding is a mean over the light curve; other poolings were not tried.</li>
<li>Pure DRW + survey noise; next: non-DRW PSDs (DHO/CARMA), changing-look AGN as anomaly detection, and real Rubin PPDB light curves.</li>
</ul>
<script>{JS.replace('__DATA__', json.dumps(objs))}</script>
<script>{XP_JS.replace('__XP__', json.dumps(EXPL))}</script>
<script>{SORT_JS}</script>
</body></html>"""

out = AGN / "docs/index.html"; out.parent.mkdir(exist_ok=True); out.write_text(page)
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB); predictions included: {pred is not None}")
