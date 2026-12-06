#!/bin/bash
# Train and test CPSC-trained _authcopy fold 4 with random seed 143249 (secrets.randbelow, 24 Nov 2026).
# The title includes the seed, so earlier fold-4 runs are not overwritten.
# Outputs go to new_runs/{runs,checkpoint,results}; terminal output to new_runs/logs.
# Usage (from anywhere): bash "BGM_GitHub/replication_trials/authcopy_seeds/run_cpsc_fold4_seed143249.sh"

cd "$(dirname "$0")/../.." || exit 1       # BGM_GitHub
PY=~/venvs/iib/bin/python                   # venv outside iCloud (see runs.md)
CFG=replication_trials/authcopy_seeds/bgm_cpsc_4_authcopy_seed143249.yaml
LOG=new_runs/logs/authcopy_cpsc_fold4_seed143249.log
DATA="cpsc2021_dataset/data afdb_dataset/data"

# iCloud offloads files that have not been opened recently ("dataless"). AFDataset reads every file one by one
# before epoch 1, so offloaded files would stall it. Ask iCloud to fetch them all first and wait (max 15 min).
offloaded() { for d in $DATA; do ls -lO "$d" | awk -v d="$d" '/dataless/ {print d"/"$NF}'; done; }
n=$(offloaded | wc -l | tr -d ' ')
if [ "$n" -gt 0 ]; then
  echo "Downloading $n offloaded data files from iCloud..."
  offloaded | while read -r f; do brctl download "$f"; done
  for i in $(seq 90); do
    n=$(offloaded | wc -l | tr -d ' ')
    [ "$n" -eq 0 ] && break
    sleep 10
  done
  [ "$n" -gt 0 ] && { echo "Still $n offloaded files after 15 min; stopping."; exit 1; }
  echo "All data files downloaded."
fi

caffeinate -i bash -c "
echo \"=== $CFG  \$(date)\"
$PY -u train.py --config $CFG && $PY -u test.py --config $CFG" 2>&1 | tee "$LOG"
