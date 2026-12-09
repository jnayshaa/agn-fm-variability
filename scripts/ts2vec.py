"""Hyrax TS2Vec (self-supervised) on simulated AGN light curves: pretrain, then embed the test set.

Runs in the separate Hyrax venv (envs/hyrax; hyrax 0.13.3 pulls packages that would clash with the main venv):
    source env.sh && source $VENV/../hyrax/bin/activate
    python scripts/ts2vec.py train --minutes 5  --tag short      # loss check
    python scripts/ts2vec.py train --minutes 30 --tag long
    python scripts/ts2vec.py embed --tag long                    # -> embeddings/full/ts2vec.parquet

We use Hyrax's own model and input encoding unchanged (HyraxTs2Vec, build_event_sequence, train_batch, infer_batch),
configured from Hyrax's default config, but feed batches straight from our parquet files with a small loop
instead of Hyrax's `train` verb (which would need the simulations converted to an LSDB/HATS catalog first).

Input (Hyrax convention): flattened columns <column>_<subcolumn> padded per batch + boolean <time>_mask.
  flux     = 10**((31.4 - mag)/2.5)                [nJy]
  flux_err = flux * mag_err * ln(10)/2.5            [nJy]     (no extra noise)
Single band (band_field = false) -> 3 channels: median/MAD-normalised flux, flux error on the same scale, log1p(gap).
max_sequence_length = 768 (> longest 10-yr DDF curve, 742 nights: nothing is truncated); output_dims = 64.
Pretraining data: data/sims/pretrain/lc.parquet (10,000 NEW AGN, all baseline cuts); never the test set.
"""
import argparse, os, time, tomllib
from pathlib import Path
import importlib.util, sys, types
import numpy as np, pandas as pd, torch

# Load Hyrax's TS2Vec source file directly. `import hyrax` pulls in lancedb/mlflow/... (thousands of small files) and
# took >6 min on a compute node; the model only needs torch + numpy. The model code is Hyrax's, unchanged; we only
# skip the registry decorator, which adds save/load helpers and config-driven optimizer plumbing we don't use
# (HyraxTs2Vec sets its own AdamW optimizer and contrastive criterion).
HYRAX_DIR = Path(importlib.util.find_spec("hyrax").submodule_search_locations[0])
for name in ["hyrax", "hyrax.models"]:
    sys.modules.setdefault(name, types.ModuleType(name))
_reg = types.ModuleType("hyrax.models.model_registry"); _reg.hyrax_model = lambda cls: cls
sys.modules["hyrax.models.model_registry"] = _reg
_spec = importlib.util.spec_from_file_location("hyrax.models.hyrax_ts2vec", HYRAX_DIR / "models/hyrax_ts2vec.py")
_ts = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_ts)
HyraxTs2Vec, build_event_sequence = _ts.HyraxTs2Vec, _ts.build_event_sequence

AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser()
ap.add_argument("verb", choices=["train", "embed"])
ap.add_argument("--tag", default="short")
ap.add_argument("--minutes", type=float, default=5.0, help="train: wall-clock cap")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--init", default=None, help="train: continue from models/ts2vec_{init}.pt")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="ts2vec", help="embed: embeddings/full/{out}.parquet")
ap.add_argument("--data", default="pretrain", help="train: data/sims/{data}/lc.parquet (prototype only for smoke tests)")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.seed); np.random.seed(a.seed)

# ---- config: Hyrax defaults + our settings
config = tomllib.loads((HYRAX_DIR / "hyrax_default_config.toml").read_text())
config["model"]["HyraxTs2Vec"].update(dict(
    time_field="lc_time", flux_field="lc_flux", flux_err_field="lc_flux_err", band_field=False,
    max_sequence_length=768, output_dims=64))
LN10 = np.log(10)


def load(run):
    lc = pd.read_parquet(AGN / f"data/sims/{run}/lc.parquet", columns=["object_id", "baseline", "time", "mag", "mag_err"])
    T, F, E = [], [], []
    for r in lc.itertuples():
        m, e = np.asarray(r.mag, float), np.asarray(r.mag_err, float)
        f = 10 ** ((31.4 - m) / 2.5)
        T.append(np.asarray(r.time, float)); F.append(f); E.append(f * e * LN10 / 2.5)
    return lc[["object_id", "baseline"]].reset_index(drop=True), T, F, E


def batch_array(idx, T, F, E):
    """Hyrax-style collated batch -> (B, 768, 3) event sequence with NaN padding."""
    L = max(max(len(T[i]) for i in idx), 1)
    out = {k: np.zeros((len(idx), L)) for k in ["lc_time", "lc_flux", "lc_flux_err"]}
    mask = np.zeros((len(idx), L), bool)
    for j, i in enumerate(idx):
        n = len(T[i])
        out["lc_time"][j, :n], out["lc_flux"][j, :n], out["lc_flux_err"][j, :n] = T[i], F[i], E[i]
        mask[j, :n] = True
    out["lc_time_mask"] = mask
    return torch.from_numpy(build_event_sequence({"data": out}, config)).to(dev)


model = HyraxTs2Vec(config).to(dev)
mdir = AGN / "models"; mdir.mkdir(exist_ok=True)

if a.verb == "train":
    if a.init:
        model.load_state_dict(torch.load(mdir / f"ts2vec_{a.init}.pt", map_location=dev))
    t_load = time.time(); ids, T, F, E = load(a.data); t_load = time.time() - t_load
    keep = np.array([len(t) >= 2 for t in T])
    rows = np.flatnonzero(keep)
    rng = np.random.default_rng(a.seed)
    val = rng.choice(rows, min(512, len(rows) // 5), replace=False)                 # fixed held-out pretraining rows for a validation loss
    train = np.setdiff1d(rows, val)
    print(f"pretrain rows {len(ids)} (usable {len(rows)}; train {len(train)}, val {len(val)}); load {t_load:.0f}s; "
          f"device {dev}; params {sum(p.numel() for p in model.parameters()):,}", flush=True)

    def val_loss():
        model.eval(); st = np.random.get_state(); np.random.seed(123); ls = []
        with torch.no_grad():
            for k in range(0, len(val), a.batch):
                ls.append(float(model.validate_batch(batch_array(val[k:k + a.batch], T, F, E))["loss"]))
        np.random.set_state(st); model.train(); return float(np.mean(ls))

    log, step, ep, t0 = [], 0, 0, time.time()
    log.append(dict(step=0, epoch=0, sec=0.0, train_loss=np.nan, val_loss=val_loss()))
    print(f"step 0 val {log[-1]['val_loss']:.4f}", flush=True)
    model.train(); run_loss = []
    while time.time() - t0 < 60 * a.minutes:
        order = rng.permutation(train); ep += 1
        for k in range(0, len(order) - a.batch + 1, a.batch):
            run_loss.append(float(model.train_batch(batch_array(order[k:k + a.batch], T, F, E))["loss"]))
            step += 1
            if step % 100 == 0:
                log.append(dict(step=step, epoch=ep, sec=time.time() - t0, train_loss=np.mean(run_loss), val_loss=np.nan))
                run_loss = []
            if step % 500 == 0:
                log[-1]["val_loss"] = val_loss()
                print(f"step {step} epoch {ep} {time.time()-t0:.0f}s train {log[-1]['train_loss']:.4f} val {log[-1]['val_loss']:.4f}", flush=True)
            if time.time() - t0 >= 60 * a.minutes:
                break
    log.append(dict(step=step, epoch=ep, sec=time.time() - t0, train_loss=np.mean(run_loss) if run_loss else np.nan, val_loss=val_loss()))
    torch.save(model.state_dict(), mdir / f"ts2vec_{a.tag}.pt")
    pd.DataFrame(log).to_csv(AGN / f"results/full/ts2vec_loss_{a.tag}.csv", index=False)
    print(f"done: {step} steps, {ep} epochs, {time.time()-t0:.0f}s; final val {log[-1]['val_loss']:.4f} "
          f"-> models/ts2vec_{a.tag}.pt, results/full/ts2vec_loss_{a.tag}.csv", flush=True)

else:  # embed the EXISTING 3000-AGN test set
    model.load_state_dict(torch.load(mdir / f"ts2vec_{a.tag}.pt", map_location=dev)); model.eval()
    ids, T, F, E = load("full")
    embs, ms, t0 = [], [], time.time()
    with torch.no_grad():
        for k in range(0, len(T), 128):
            idx = list(range(k, min(k + 128, len(T))))
            t1 = time.perf_counter()
            z = model.infer_batch(batch_array(idx, T, F, E)).float().cpu().numpy()
            z[[len(T[i]) < 2 for i in idx]] = np.nan
            embs.append(z); ms += [1e3 * (time.perf_counter() - t1) / len(idx)] * len(idx)
    Z = np.vstack(embs)
    out = pd.concat([ids, pd.DataFrame(Z, columns=[f"emb_{i:03d}" for i in range(Z.shape[1])])], axis=1)
    out["embed_ms"] = ms
    out.to_parquet(AGN / f"embeddings/full/{a.out}.parquet")
    print(f"[ts2vec {a.tag}] {len(out)} light curves in {time.time()-t0:.1f}s; median {np.median(ms):.2f} ms/lc; dim {Z.shape[1]}; "
          f"NaN rows {np.isnan(Z).any(1).sum()} -> embeddings/full/{a.out}.parquet", flush=True)
