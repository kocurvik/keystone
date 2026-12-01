#!/bin/bash
# All stages of one dataset, for one or more initializations:
#     bash reproduce.sh eth3d pi3x dvlt vggt_omega
# The first argument is the name of a config in configs/ or the path of a config file.
# Finished scenes are skipped, so an interrupted run continues where it stopped.
set -e
config=$1
[ -f "$config" ] || config=configs/$1.yaml
shift
python run_matching.py -c "$config"
for model in "$@"; do
    python run_ff.py -c "$config" --model "$model"
    python run_refinement.py -c "$config" --model "$model"
    python evaluate.py -c "$config" --model "$model"            # the initialization
    python evaluate.py -c "$config" --model "$model" --refined  # after Keystone
done
