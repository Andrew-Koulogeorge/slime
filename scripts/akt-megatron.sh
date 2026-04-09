#!/bin/bash
#SBATCH --job-name=glm_convert
#SBATCH --partition=general
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --output=/data/user_data/akirscht/slurm/convert.out
#SBATCH --error=/data/user_data/akirscht/slurm/convert.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=akirscht@andrew.cmu.edu

echo "Starting job on $(hostname)"

singularity exec --nv --cleanenv \
  -B /data/user_data/akirscht:/data/user_data/akirscht \
  -B /home/akirscht:/home/akirscht \
  /home/akirscht/slime/singularity_container \
  bash --noprofile --norc -c '

export PYTHONPATH=/root/Megatron-LM:$PYTHONPATH
export SLIME_PERF_LOG=/data/user_data/akirscht/slurm/perf.log

cd /home/akirscht/slime

bash scripts/run-glm4-9B.sh



'
### FOR MODEL WEIGHT CONVERSION FROM HF TO MEGATRON ###
# singularity exec --nv --cleanenv \
#   -B /data/user_data/akirscht:/data/user_data/akirscht \
#   -B /home/akirscht:/home/akirscht \
#   /home/akirscht/slime/singularity_container \
#   bash --noprofile --norc -c '
# export PYTHONPATH=/root/Megatron-LM:$PYTHONPATH
# cd /home/akirscht/slime

# source scripts/models/glm4-9B.sh

# python -c "import torch; print(torch.__file__)"
# python tools/convert_hf_to_torch_dist.py \
#     "${MODEL_ARGS[@]}" \
#     --hf-checkpoint /data/user_data/akirscht/slime/GLM-Z1-9B-0414 \
#     --save /data/user_data/akirscht/slime/GLM-Z1-9B-0414_torch_dist
# '
