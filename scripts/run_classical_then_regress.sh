#!/bin/bash
# One allocation: classical features, then regressions on cls+meta and cls+emb+meta (all 3 targets).
bash "$(dirname "$0")/run_classical_full.sh"
bash "$(dirname "$0")/run_regress_parallel.sh" _cls --feats cls+meta cls+emb+meta
