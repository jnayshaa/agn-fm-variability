#!/bin/bash
# Direct DRW fits for the full simulation: 16 parallel processes, then merge.
# Submit from the repo folder, after `source env.sh`:  sbatch scripts/run_drw_full.sbatch
#SBATCH --job-name=agn_drw
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32g
#SBATCH --time=01:00:00
#SBATCH --output=logs/drw_full_%j.log

source "$SLURM_SUBMIT_DIR/env.sh"   # submit from the repo folder
cd $AGN
export OMP_NUM_THREADS=1
N=16
for c in $(seq 0 $((N-1))); do python -W ignore scripts/fit_drw.py full $c $N & done
wait
python -W ignore -c "
import pandas as pd, glob
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('results/full/drw_fit/chunk*.parquet'))], ignore_index=True)
d.to_parquet('results/full/drw_fit.parquet'); print('merged', len(d), 'fits; median', round(d.fit_ms.median()), 'ms/fit')"
