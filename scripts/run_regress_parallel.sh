#!/bin/bash
# Run regress.py for the 4 baselines in parallel on one node (TabPFN's preprocessing is CPU-heavy).
# Usage (inside an allocation):  bash scripts/run_regress_parallel.sh [TAG] [extra regress.py args]
#   srun --gpus-per-node=1 --cpus-per-task=64 --mem=128g --time=01:30:00 bash scripts/run_regress_parallel.sh
#   ... bash scripts/run_regress_parallel.sh _z --feats emb+meta+z meta+z --targets log_mbh
#   EMB=astromer1ztf bash scripts/run_regress_parallel.sh _cmp --feats emb emb+meta ...   (other embedding model)
source "$(dirname "$0")/../env.sh"; cd "$AGN"
TAG=${1:-}; shift || true
EMB=${EMB:-astromer2}
export OMP_NUM_THREADS=16
for b in 3mo 1yr 5yr 10yr; do
  python -W ignore scripts/regress.py full --splits 3 --device cuda --baselines $b --tag ${TAG}_$b --emb $EMB "$@" > logs/regress${TAG}_$b.log 2>&1 &
done
wait
python -W ignore -c "
import pandas as pd
fs = [f'results/full/predictions_${EMB}${TAG}_{b}.parquet' for b in ['3mo','1yr','5yr','10yr']]
d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True); d.to_parquet('results/full/predictions_${EMB}${TAG}.parquet')
print('merged', len(fs), 'files ->', len(d), 'predictions')"
