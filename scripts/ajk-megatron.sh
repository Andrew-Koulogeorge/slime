#!/bin/bash
#SBATCH --job-name=glm_fp8rollout
#SBATCH --partition=general
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=/data/user_data/akouloge/slurm/convert.out
#SBATCH --error=/data/user_data/akouloge/slurm/convert.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=akouloge@andrew.cmu.edu

###############################################################################
# Weights & Biases setup
#
# Store your API key in ~/.wandb_key (chmod 600) so it never appears in scripts.
# To create it:  echo "your-api-key-here" > ~/.wandb_key && chmod 600 ~/.wandb_key
###############################################################################
if [ -f "$HOME/.wandb_key" ]; then
    export WANDB_API_KEY=$(cat "$HOME/.wandb_key")
else
    echo "ERROR: ~/.wandb_key not found. Create it with your W&B API key."
    exit 1
fi

echo "=========================================="
echo "SLURM Job ID:    $SLURM_JOB_ID"
echo "Node:            $(hostname)"
echo "GPUs:            $CUDA_VISIBLE_DEVICES"
echo "=========================================="

###############################################################################
# Launch training inside the Singularity container
#
# --cleanenv wipes the environment, so we pass variables explicitly via --env.
# Everything after bash -c '...' runs INSIDE the container.
###############################################################################

## NOTE: I quantized weights using this guide "https://github.com/THUDM/slime/blob/main/docs/en/advanced/low-precision.md"
## NOTE: I changed training config size to make run smaller 
apptainer exec --nv --cleanenv \
  -B /data/user_data/akouloge:/data/user_data/akouloge \
  -B /home/akouloge:/home/akouloge \
  --env WANDB_API_KEY="${WANDB_API_KEY}" \
  --env WANDB_KEY="${WANDB_API_KEY}" \
  /data/user_data/akouloge/slime.sif \
  bash --noprofile --norc -c '
    export PYTHONPATH=/root/Megatron-LM:$PYTHONPATH
    export SLIME_PERF_LOG=/data/user_data/akouloge/slurm/perf.log

    cd /home/akouloge/RL/slime
    bash scripts/run-glm4-9B_fp8rollout.sh
  '