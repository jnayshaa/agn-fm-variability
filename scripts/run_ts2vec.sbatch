#!/bin/bash
# TS2Vec in the Hyrax venv.  ARGS = arguments for scripts/ts2vec.py, e.g.
#   sbatch -p ghx4-interactive --export=ALL,ARGS="train --minutes 5 --tag short" scripts/run_ts2vec.sbatch
#   sbatch -p ghx4-interactive --time=00:45:00 --export=ALL,ARGS="train --minutes 30 --tag long" scripts/run_ts2vec.sbatch
#   sbatch -p ghx4-interactive --export=ALL,ARGS="embed --tag long" scripts/run_ts2vec.sbatch
#SBATCH --job-name=agn_ts2vec
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=00:15:00
#SBATCH --output=logs/ts2vec_%j.log
source "$SLURM_SUBMIT_DIR/env.sh"; cd $AGN
source "$(dirname "$VENV")/hyrax/bin/activate"
export MLFLOW_DISABLE_AGENT_HINT=1
T0=$(date +%s)
python -W ignore scripts/ts2vec.py $ARGS 2>&1 | grep -v -iE "Both model|RequestsDependencyWarning|warnings.warn|torchao|NVML|raw_cnt"
echo "wall $(( $(date +%s)-T0 )) s"
