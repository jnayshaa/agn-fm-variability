"""SELDON's RoPE set-transformer encoder, trained by us on the 10k simulated pretraining AGN; only its embeddings are used.

There are no public pretrained SELDON weights, so this is "SELDON's encoder architecture trained on our AGN", in the
same spirit as the TS2Vec experiment (not a pretrained supernova model applied to AGN).

    source env.sh
    python scripts/seldon.py train --minutes 15 --tag long     # SELDON config: d_model 256, 6 layers, 8 heads (defaults)
    python scripts/seldon.py train --minutes 5 --tag short --d_model 128 --layers 4 --heads 4   # smaller version (seldon_short)
    python scripts/seldon.py embed --tag long                    # -> embeddings/full/seldon.parquet (+ seldon_z.parquet)

What is SELDON's (scripts/seldon_rope.py, copied verbatim from skai-institute/seldon v1.3.0, BSD-3):
  RopeSetTransformer (attention with rotary position = observation time, mean-pooled output) and
  DefaultSELDONPreprocessor (time/365.25 -> years; flux -> sign*log10(1+|flux/10|); error on the same scale).
  Inputs are SNANA-style FLUXCAL (zero point 27.5): flux = 10**((27.5 - mag)/2.5), flux_err = flux*mag_err*ln10/2.5.
  Embedder as in ModularSELDON.yaml: concat [time, flux, flux_err] (Identity embeddings) -> linear to d_model;
  SELDON's 40-band bandpass embedding is dropped because we have a single band (r).
  Variational head as SELDON's NormalDistributionModel: pooled memory -> (z_mean, z_sigma), latent_dim 6.

What is ours (training scaffolding only, thrown away afterwards):
  SELDON's supernova decoder (ModularSpectrumDecoder: SEDs x 40 bandpasses) and its class/energy model do not apply to
  single-band AGN with one class, so the training signal is a small MLP decoder: (z, time features) -> flux mean and
  extra scatter, scored with SELDON's Gaussian NLL + KL. The encoder sees a random 75% of up to 256 points
  (SELDON's max_points) and must reconstruct all of them, so it has to summarise the curve rather than copy it.

Embeddings passed to the regressors (the decoder is never used after training):
  seldon   = pooled encoder memory (256 numbers)        -> embeddings/full/seldon.parquet
  seldon_z = z_mean, the 6-number variational latent     -> embeddings/full/seldon_z.parquet
At embedding time the encoder sees every point of each test light curve (no subsampling, no decoder).
"""
import argparse, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from seldon_rope import RopeSetTransformer, DefaultSELDONPreprocessor

AGN = Path(os.environ.get("AGN", Path(__file__).resolve().parents[1]))
ap = argparse.ArgumentParser()
ap.add_argument("verb", choices=["train", "embed"])
ap.add_argument("--tag", default="short")
ap.add_argument("--minutes", type=float, default=5.0)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--d_model", type=int, default=256)    # ModularSELDON.yaml: hidden_size 256
ap.add_argument("--layers", type=int, default=6)      # RopeSetTransformer layers
ap.add_argument("--heads", type=int, default=8)       # attention heads
ap.add_argument("--latent", type=int, default=6)
ap.add_argument("--kl_weight", type=float, default=1e-3)
ap.add_argument("--max_points", type=int, default=256)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="pretrain")
ap.add_argument("--out", default="seldon")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.seed); np.random.seed(a.seed)
LN10 = np.log(10)


def load(run):
    lc = pd.read_parquet(AGN / f"data/sims/{run}/lc.parquet", columns=["object_id", "baseline", "time", "mag", "mag_err"])
    T, F_, E = [], [], []
    for r in lc.itertuples():
        m, e = np.asarray(r.mag, float), np.asarray(r.mag_err, float)
        f = 10 ** ((27.5 - m) / 2.5)
        T.append(np.asarray(r.time, float)); F_.append(f); E.append(f * e * LN10 / 2.5)
    return lc[["object_id", "baseline"]].reset_index(drop=True), T, F_, E


def collate(idx, T, F_, E, max_points=None, rng=None):
    """Pad to (B, L); optionally subsample to max_points (sorted in time). Returns tensors t, f, e, mask."""
    sel = []
    for i in idx:
        n = len(T[i])
        if max_points and n > max_points:
            sel.append(np.sort(rng.choice(n, max_points, replace=False)))
        else:
            sel.append(np.arange(n))
    L = max(len(s) for s in sel)
    t, f, e = (np.zeros((len(idx), L), np.float32) for _ in range(3))
    mask = np.zeros((len(idx), L), bool)
    for j, (i, s) in enumerate(zip(idx, sel)):
        t[j, :len(s)], f[j, :len(s)], e[j, :len(s)] = T[i][s], F_[i][s], E[i][s]
        mask[j, :len(s)] = True
    return [torch.from_numpy(x).to(dev) for x in (t, f, e, mask)]


class SeldonRopeEncoder(nn.Module):
    """SELDON preprocessing + embedder + RopeSetTransformer + NormalDistributionModel head."""

    def __init__(self, d, layers, heads, latent):
        super().__init__()
        self.pre = DefaultSELDONPreprocessor(zero_point=10.0, time_scale=365.25)   # ModularSELDON.yaml values
        self.embed = nn.Linear(3, d)                                                # [time, flux, flux_err] -> d_model
        self.rnn = RopeSetTransformer(d_model=d, dim_feedforward=2 * d, num_layers=layers, num_heads=heads)
        self.dist = nn.Linear(d, 2 * latent)

    def forward(self, t, f, e, mask):
        t_nn, f_nn, e_nn = self.pre.preprocess(t, f, e)
        x = self.embed(torch.stack([t_nn, f_nn, e_nn], -1))
        _, memory = self.rnn(x, t_nn, mask)                       # pooled memory (B, d)
        mu, s = self.dist(memory).chunk(2, -1)
        return memory, mu, F.softplus(s) + 1e-6, (t_nn, f_nn, e_nn)


class TrainDecoder(nn.Module):
    """Training-only decoder (ours): z + Fourier time features -> (flux mean, log extra scatter). Discarded after training."""

    def __init__(self, latent, hidden=256, nfreq=16):
        super().__init__()
        periods_yr = np.logspace(np.log10(10 / 365.25), np.log10(20), nfreq)       # 10 days .. 20 years
        self.register_buffer("w", torch.tensor(2 * np.pi / periods_yr, dtype=torch.float32))
        self.mlp = nn.Sequential(nn.Linear(latent + 2 * nfreq + 1, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, z, t_nn):
        ph = t_nn[..., None] * self.w
        h = torch.cat([z[:, None, :].expand(-1, t_nn.shape[1], -1), t_nn[..., None], torch.sin(ph), torch.cos(ph)], -1)
        mu, log_s = self.mlp(h).unbind(-1)
        return mu, log_s.clamp(-10, 3)


enc = SeldonRopeEncoder(a.d_model, a.layers, a.heads, a.latent).to(dev)
mdir = AGN / "models"; mdir.mkdir(exist_ok=True)
cfg = dict(d=a.d_model, layers=a.layers, heads=a.heads, latent=a.latent)

if a.verb == "train":
    dec = TrainDecoder(a.latent).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=a.lr)
    t_load = time.time(); ids, T, F_, E = load(a.data); t_load = time.time() - t_load
    rows = np.flatnonzero([len(t) >= 2 for t in T])
    rng = np.random.default_rng(a.seed)
    val = rng.choice(rows, min(512, len(rows) // 5), replace=False)
    train = np.setdiff1d(rows, val)
    print(f"pretrain rows {len(ids)} (usable {len(rows)}; train {len(train)}, val {len(val)}); load {t_load:.0f}s; device {dev}; "
          f"encoder params {sum(p.numel() for p in enc.parameters()):,}; decoder params {sum(p.numel() for p in dec.parameters()):,}", flush=True)

    def step_loss(batch, rng_ctx):
        t, f, e, mask = batch
        ctx = mask & torch.from_numpy(rng_ctx.random(mask.shape) < 0.75).to(dev)   # encoder sees 75% of points
        ctx[:, 0] |= mask[:, 0]                                                    # never an empty context
        _, mu_z, sig_z, _ = enc(t, f, e, ctx)
        z = mu_z + sig_z * torch.randn_like(sig_z)
        t_nn, f_nn, e_nn = enc.pre.preprocess(t, f, e)
        mu, log_s = dec(z, t_nn)
        var = e_nn ** 2 + torch.exp(2 * log_s)
        nll = F.gaussian_nll_loss(mu, f_nn, var, full=True, reduction="none")      # SELDON's FlexibleGaussianLoss
        nll = (nll * mask).sum(1) / mask.sum(1)
        kl = 0.5 * (mu_z ** 2 + sig_z ** 2 - 1 - 2 * torch.log(sig_z)).sum(-1)
        return nll.mean() + a.kl_weight * kl.mean(), nll.mean().item(), kl.mean().item()

    def val_loss():
        enc.eval(); dec.eval(); r = np.random.default_rng(123); out = []
        with torch.no_grad():
            for k in range(0, len(val), a.batch):
                out.append(step_loss(collate(val[k:k + a.batch], T, F_, E, a.max_points, r), r)[1])
        enc.train(); dec.train(); return float(np.mean(out))

    log, step, ep, t0 = [dict(step=0, epoch=0, sec=0.0, train_loss=np.nan, val_loss=val_loss(), kl=np.nan)], 0, 0, time.time()
    print(f"step 0 val {log[-1]['val_loss']:.4f}", flush=True)
    run, run_kl = [], []
    while time.time() - t0 < 60 * a.minutes:
        order = rng.permutation(train); ep += 1
        for k in range(0, len(order) - a.batch + 1, a.batch):
            loss, nll, kl = step_loss(collate(order[k:k + a.batch], T, F_, E, a.max_points, rng), rng)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
            opt.step(); step += 1; run.append(nll); run_kl.append(kl)
            if step % 100 == 0:
                log.append(dict(step=step, epoch=ep, sec=time.time() - t0, train_loss=np.mean(run), val_loss=np.nan, kl=np.mean(run_kl)))
                run, run_kl = [], []
            if step % 500 == 0:
                log[-1]["val_loss"] = val_loss()
                print(f"step {step} epoch {ep} {time.time()-t0:.0f}s train {log[-1]['train_loss']:.4f} val {log[-1]['val_loss']:.4f} kl {log[-1]['kl']:.2f}", flush=True)
            if time.time() - t0 >= 60 * a.minutes:
                break
    log.append(dict(step=step, epoch=ep, sec=time.time() - t0, train_loss=np.mean(run) if run else np.nan, val_loss=val_loss(), kl=np.nan))
    torch.save(dict(cfg=cfg, encoder=enc.state_dict()), mdir / f"seldon_{a.tag}.pt")   # encoder only: decoder is discarded
    pd.DataFrame(log).to_csv(AGN / f"results/full/seldon_loss_{a.tag}.csv", index=False)
    print(f"done: {step} steps, {ep} epochs, {time.time()-t0:.0f}s; final val {log[-1]['val_loss']:.4f} "
          f"-> models/seldon_{a.tag}.pt (encoder only), results/full/seldon_loss_{a.tag}.csv", flush=True)

else:  # embed the EXISTING 3000-AGN test set with the encoder only
    ck = torch.load(mdir / f"seldon_{a.tag}.pt", map_location=dev)
    c = dict(ck["cfg"]); c["d"] = c.pop("d_model", c.get("d"))
    enc = SeldonRopeEncoder(**c).to(dev); enc.load_state_dict(ck["encoder"]); enc.eval()
    ids, T, F_, E = load("full")
    M, Z, ms, t0 = [], [], [], time.time()
    with torch.no_grad():
        for k in range(0, len(T), 128):
            idx = list(range(k, min(k + 128, len(T))))
            t1 = time.perf_counter()
            memory, mu, _, _ = enc(*collate(idx, T, F_, E))
            if dev == "cuda": torch.cuda.synchronize()
            m, z = memory.float().cpu().numpy(), mu.float().cpu().numpy()
            bad = [len(T[i]) < 2 for i in idx]; m[bad] = np.nan; z[bad] = np.nan
            M.append(m); Z.append(z); ms += [1e3 * (time.perf_counter() - t1) / len(idx)] * len(idx)
    for name, X in [(a.out, np.vstack(M)), (a.out + "_z", np.vstack(Z))]:
        out = pd.concat([ids, pd.DataFrame(X, columns=[f"emb_{i:03d}" for i in range(X.shape[1])])], axis=1)
        out["embed_ms"] = ms
        out.to_parquet(AGN / f"embeddings/full/{name}.parquet")
        print(f"[seldon {a.tag}] {len(out)} light curves; dim {X.shape[1]}; NaN rows {np.isnan(X).any(1).sum()} -> embeddings/full/{name}.parquet", flush=True)
    print(f"embedding time {time.time()-t0:.1f}s; median {np.median(ms):.2f} ms/lc", flush=True)
