#!/bin/bash
#SBATCH --job-name=ajk_preflight
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=/data/user_data/akouloge/slurm/preflight.out
#SBATCH --error=/data/user_data/akouloge/slurm/preflight.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=akouloge@andrew.cmu.edu

set -u
PASS=0
FAIL=0

check_path() {
    local label="$1"
    local path="$2"
    if [ -e "$path" ]; then
        echo "[OK]   $label: $path"
        ((PASS++))
    else
        echo "[FAIL] $label: $path  <-- MISSING"
        ((FAIL++))
    fi
}

check_dir_writable() {
    local label="$1"
    local path="$2"
    if [ -d "$path" ] && [ -w "$path" ]; then
        echo "[OK]   $label: $path"
        ((PASS++))
    elif [ ! -d "$path" ]; then
        echo "[FAIL] $label: $path  <-- DIR MISSING"
        ((FAIL++))
    else
        echo "[FAIL] $label: $path  <-- NOT WRITABLE"
        ((FAIL++))
    fi
}

echo "=================================================="
echo "Pre-flight check for ajk-megatron / glm4-9B fp8"
echo "Node: $(hostname)"
echo "=================================================="

echo ""
echo "--- Container ---"
check_path "Apptainer SIF" "/data/user_data/akouloge/slime.sif"

echo ""
echo "--- Checkpoints ---"
check_path "fp8 HF rollout ckpt  (--hf-checkpoint)"  "/data/user_data/akouloge/GLMfp8"
check_path "torch_dist ref ckpt  (--ref-load)"        "/data/user_data/akouloge/GLM-Z1-9B-0414_torch_dist"
check_path "slime train ckpt     (--load/--save)"     "/data/user_data/akouloge/GLM-Z1-9B-0414"

echo ""
echo "--- Data ---"
check_path "Prompt data (DAPO-math)" "/data/user_data/akouloge/dapo-math-17k/dapo-math-17k.jsonl"
check_path "Eval data (AIME-2024)"   "/data/user_data/akouloge/aime-2024/aime-2024.jsonl"

echo ""
echo "--- Output directories ---"
check_dir_writable "Slurm log dir"  "/data/user_data/akouloge/slurm"
check_dir_writable "W&B log dir"    "/data/user_data/akouloge/slurm/wandb"

echo ""
echo "--- W&B key ---"
check_path "~/.wandb_key" "$HOME/.wandb_key"

echo ""
echo "--- Python imports (inside container) ---"
apptainer exec --nv --cleanenv \
  -B /data/user_data/akouloge:/data/user_data/akouloge \
  -B /home/akouloge:/home/akouloge \
  /data/user_data/akouloge/slime.sif \
  bash --noprofile --norc -c '
    export PYTHONPATH=/root/Megatron-LM:$PYTHONPATH
    cd /home/akouloge/RL/slime
    python3 -c "
import sys
errors = []

mods = [
    \"torch\",
    \"ray\",
    \"sglang\",
    \"megatron\",
]

for m in mods:
    try:
        __import__(m)
        print(f\"[OK]   import {m}\")
    except Exception as e:
        print(f\"[FAIL] import {m}: {e}\")
        errors.append(m)

# Check slime_plugins model spec
try:
    from slime_plugins.models.glm4 import get_glm_spec
    print(\"[OK]   slime_plugins.models.glm4.get_glm_spec\")
except Exception as e:
    print(f\"[FAIL] slime_plugins.models.glm4.get_glm_spec: {e}\")
    errors.append(\"slime_plugins.models.glm4\")

sys.exit(len(errors))
"
  ' && echo "[OK]   Container Python imports passed" || echo "[FAIL] Container Python imports failed (see above)"

echo ""
echo "--- GPU ---"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
  && echo "[OK]   GPU visible" || echo "[WARN] nvidia-smi failed (expected if --gres=gpu:1 not allocated)"

echo ""
echo "=================================================="
if [ "$FAIL" -eq 0 ]; then
    echo "RESULT: All $PASS checks passed. Job should start cleanly."
else
    echo "RESULT: $FAIL check(s) FAILED, $PASS passed. Fix above before the job runs."
fi
echo "=================================================="
