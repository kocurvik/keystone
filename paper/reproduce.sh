#!/bin/bash
# All stages of one dataset, for one or more initializations, run from the repository root:
#     bash paper/reproduce.sh eth3d pi3x dvlt vggt_omega
# The first argument is the name of a config in paper/configs/ or the path of a config file.
# Finished scenes are skipped, so an interrupted run continues where it stopped.
set -e
here=$(dirname "$0")
config=$1
[ -f "$config" ] || config=$here/configs/$1.yaml
shift
python "$here/run_matching.py" -c "$config"
for model in "$@"; do
    python "$here/run_ff.py" -c "$config" --model "$model"
    python "$here/run_refinement.py" -c "$config" --model "$model"
    python "$here/evaluate.py" -c "$config" --model "$model"            # the initialization
    python "$here/evaluate.py" -c "$config" --model "$model" --refined  # after Keystone
done
