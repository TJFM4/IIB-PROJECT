#!/bin/bash
# Train and test CPSC-trained _authcopy fold 4 with random seed 291501 (secrets.randbelow, 24 Nov 2026).
# The title includes the seed, so earlier fold-4 runs are not overwritten.
# Outputs go to new_runs/{runs,checkpoint,results}; terminal output to new_runs/logs.
# Usage (from anywhere): bash "BGM_GitHub/replication_trials/authcopy_seeds/run_cpsc_fold4_seed291501.sh"

cd "$(dirname "$0")/../.." || exit 1       # BGM_GitHub
PY=~/venvs/iib/bin/python                   # venv outside iCloud (see runs.md)
CFG=replication_trials/authcopy_seeds/bgm_cpsc_4_authcopy_seed291501.yaml
LOG=new_runs/logs/authcopy_cpsc_fold4_seed291501.log

caffeinate -i bash -c "
echo \"=== $CFG  \$(date)\"
$PY -u train.py --config $CFG && $PY -u test.py --config $CFG" 2>&1 | tee "$LOG"
