#!/bin/bash
# Classical features for the full run: 16 parallel chunks, then merge.  Run inside an allocation or sbatch.
source "$(dirname "$0")/../env.sh"; cd "$AGN"
N=16
for c in $(seq 0 $((N-1))); do python -W ignore scripts/classical_features.py full $c $N & done
wait
python -W ignore -c "
import pandas as pd, glob
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('embeddings/full/classical/chunk*.parquet'))], ignore_index=True)
d.to_parquet('embeddings/full/classical.parquet'); print('merged', d.shape, 'median', round(d.feat_ms.median(),2), 'ms/lc')"
