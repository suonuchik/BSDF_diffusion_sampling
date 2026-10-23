#!/bin/bash
# Week 3: train the diffusion sampler on M (conda env bsdf35).
# Usage: run_train_m.sh pilot   -> scale 0.1, tag m_fleece_fixed_pilot
#        run_train_m.sh full    -> scale 1.0, tag m_fleece_fixed
source ~/miniconda3/etc/profile.d/conda.sh
conda activate bsdf35
cd "$(dirname "$0")" || exit 1
mkdir -p results
case "${1:-pilot}" in
  pilot) scale=0.1; tag=m_fleece_fixed_pilot ;;
  full)  scale=1.0; tag=m_fleece_fixed ;;
  *) echo "usage: $0 pilot|full"; exit 1 ;;
esac
python -u train_m.py --scale "$scale" --tag "$tag" 2>&1 | tr '\r' '\n' | grep -v -E 'Warning|^\s*$' \
  | awk 'BEGIN{last=""} /it\/s|s\/it/ {last=$0; next} {if(last!=""){print last; last=""} print} END{if(last!="") print last}' \
  | tee "results/log_train_${tag}.txt"
