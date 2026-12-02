#!/bin/bash
# Run by slurm/m3_gpu.sbatch once it has the GPU: M3's work queue
# (scripts/m3_chain.py has the tasks, their gates and readiness, and the
# float32 retry; bestbefore/chain.py the claims, the watchdog and the
# replacements, as in M2 and M2b). docs/m3-date-reader.md, "The chain", S9.
set -euo pipefail
cd ~/bestbefore

module load Python/3.11.11      # the venv needs the module's libpython
source .venv/bin/activate
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"   # the job's CPUs, not the node's
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # compute nodes have no internet: models load from disk, never try
export OMP_WAIT_POLICY=PASSIVE  # torch beside ONNX Runtime (each export's parity, the scoring): idle threads sleep (CLAUDE.md)
umask 077                       # runs read store crops and photos; checkpoints and answers stay the owner's

echo "M3's chain at commit $(git rev-parse --short HEAD) on $(hostname)"
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch sees no GPU'; print('GPU:', torch.cuda.get_device_name(0))"
python scripts/m3_chain.py
