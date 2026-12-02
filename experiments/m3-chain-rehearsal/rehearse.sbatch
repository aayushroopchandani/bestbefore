#!/bin/bash
# A CPU rehearsal of M3's chain on its CRNN smoke (rehearse_crnn_smoke.py).
# Submitted from the checkout, kept outside it:
#   cd ~/bestbefore && sbatch ~/bestbefore-data/m3-rehearsal/rehearse.sbatch
#SBATCH --job-name=m3-rehearsal
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -euo pipefail
cd ~/bestbefore
module load Python/3.11.11
source .venv/bin/activate
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"     # the job's CPUs, not the node's
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1    # as the GPU job (slurm/m3_chain.sh)
export OMP_WAIT_POLICY=PASSIVE                    # torch beside ONNX Runtime: no spinning
umask 077                                         # it reads store crops; its files stay the owner's

echo "M3's chain rehearsed on a CPU at commit $(git rev-parse --short HEAD) on $(hostname), $(date '+%F %T')"
time python ~/bestbefore-data/m3-rehearsal/rehearse_crnn_smoke.py
echo "checkout after: $(git rev-parse --short HEAD), $(git status --porcelain | wc -l) entries not committed"
