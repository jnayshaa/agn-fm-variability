# Source in every terminal / sbatch job:   source env.sh   (from the repo folder)
# Machine-specific paths live in site.sh (git-ignored; template: site.example.sh).
# No secrets here: the TabPFN API key is read from ~/.config/agnfm/tabpfn_token (chmod 600).
export AGN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"      # repo root = folder of this file
source "$AGN/site.sh"
source "$VENV/bin/activate"

[ -s ~/.config/agnfm/tabpfn_token ] && export TABPFN_TOKEN="$(< ~/.config/agnfm/tabpfn_token)"
export TABPFN_NO_BROWSER=1                         # never try a browser login on a cluster
export TABPFN_MODEL_CACHE_DIR=$CACHE/.tabpfn_cache # TabPFN weights
export HF_HOME=$CACHE/.hf_cache                    # Astromer2 weights (HuggingFace)
export LIGHTCURVELYNX_DATA_DIR=$AGN/data           # OpSim db -> data/opsim/, passbands -> data/passbands/
export PIP_CACHE_DIR=$CACHE/.pip_cache
