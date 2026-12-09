#!/bin/bash
# Full simulation: 12 chunks x 250 objects = 3000 AGN, run in parallel on one node, then merge + checks.
# Submit from the repo folder, after `source env.sh`:   sbatch scripts/run_sims_full.sbatch
#SBATCH --job-name=agn_sims
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=01:00:00
#SBATCH --output=logs/sims_full_%j.log

source "$SLURM_SUBMIT_DIR/env.sh"   # submit from the repo folder
cd $AGN
# one CPU thread per process, so 12 processes don't fight over cores
export OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

N_CHUNKS=12; PER=250
for c in $(seq 0 $((N_CHUNKS-1))); do
  cc=$(printf "%02d" $c)
  python -W ignore scripts/simulate_agn.py --n $PER --seed $((1000+c)) --offset $((c*PER)) \
         --out data/sims/full/chunks/chunk${cc}_ > logs/sims_full_chunk${cc}.log 2>&1 &
done
wait
grep -h "simulate_lightcurves\|saved\|Error" logs/sims_full_chunk*.log
python -W ignore scripts/merge_chunks.py full
python -W ignore scripts/check_sims.py full
