#!/bin/bash
# (a) TS2Vec pretraining set: 40 chunks x 250 = 10,000 NEW AGN (seeds 2000+, object_id from 100000) -> data/sims/pretrain/
# (b) in parallel: AstraCLR embeddings of the existing 3000-AGN test set (2 variants x 8 parts) -> embeddings/full/
# Submit from the repo folder after `source env.sh`:  sbatch -p ghx4-interactive scripts/run_pretrain_sims_and_astraclr.sbatch
#SBATCH --job-name=agn_pretrain_sims
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=220g
#SBATCH --time=00:40:00
#SBATCH --output=logs/pretrain_sims_%j.log

source "$SLURM_SUBMIT_DIR/env.sh"; cd $AGN
T0=$(date +%s)
export OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
mkdir -p data/sims/pretrain/chunks logs/pretrain
N_CHUNKS=40; PER=250
for c in $(seq 0 $((N_CHUNKS-1))); do
  cc=$(printf "%02d" $c)
  python -W ignore scripts/simulate_agn.py --n $PER --seed $((2000+c)) --offset $((100000+c*PER)) \
         --out data/sims/pretrain/chunks/chunk${cc}_ > logs/pretrain/sims_chunk${cc}.log 2>&1 &
done
for M in astraclr astraclr_thin; do
  for k in $(seq 0 7); do
    OMP_NUM_THREADS=2 python -W ignore scripts/embed.py full --model $M --part $k/8 --threads 2 > logs/pretrain/${M}_part$k.log 2>&1 &
  done
done
wait
echo "parallel stage done after $(( $(date +%s)-T0 )) s"
grep -h "Error\|Traceback" logs/pretrain/*.log | head
python -W ignore scripts/merge_chunks.py pretrain
for M in astraclr astraclr_thin; do
  python -W ignore -c "
import pandas as pd, glob
fs = sorted(glob.glob('embeddings/full/${M}_part*.parquet')); d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
d.to_parquet('embeddings/full/${M}.parquet'); print('${M}:', len(fs), 'parts ->', len(d), 'rows; median', round(d.embed_ms.median(),1), 'ms/lc; NaN rows', d.filter(like='emb_').isna().any(axis=1).sum())
[__import__('os').remove(f) for f in fs]"
  python -W ignore scripts/check_embeddings.py full $M
done
echo "total $(( $(date +%s)-T0 )) s"
