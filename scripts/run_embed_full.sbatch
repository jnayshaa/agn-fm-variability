#!/bin/bash
# Embeddings for the full simulation + PCA check.  MODEL=astromer2 (default) | astromer1ztf | astromer1 | chronos_bolt_seq | chronos_bolt_grid
# Submit from the repo folder, after `source env.sh`:  sbatch --export=ALL,MODEL=astromer1ztf scripts/run_embed_full.sbatch
#   MODEL can be a space-separated list, e.g. "chronos_bolt_seq chronos_bolt_grid"
#   (or run directly inside an allocation:  MODEL=astromer1ztf bash scripts/run_embed_full.sbatch)
#SBATCH --job-name=agn_embed
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=01:00:00
#SBATCH --output=logs/embed_full_%j.log

source "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}/env.sh"   # submit from the repo folder
cd $AGN
MODEL=${MODEL:-astromer2}
for M in $MODEL; do
  python -W ignore scripts/embed.py full --model $M
  python -W ignore scripts/check_embeddings.py full $M
done
