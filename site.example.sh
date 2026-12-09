# Machine-specific settings. Copy to site.sh (git-ignored) and edit for your system.
# module load <your python module>                # e.g. on NCSA DeltaAI: module load python/anaconda3/2.12.0
VENV=/path/to/venv                                # python 3.12 venv with requirements.txt installed
CACHE=$HOME/.cache                                # parent folder for model/pip caches
export SBATCH_ACCOUNT=your_slurm_account          # used by the scripts/run_*.sbatch jobs
export SBATCH_PARTITION=your_gpu_partition
export SALLOC_ACCOUNT=$SBATCH_ACCOUNT SLURM_ACCOUNT=$SBATCH_ACCOUNT
