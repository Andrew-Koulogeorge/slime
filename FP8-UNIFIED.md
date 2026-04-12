## Qwen3-4b

1. Download models and data

```
hf download Qwen/Qwen3-4B --local-dir /root/models/Qwen3-4B
hf download Qwen/Qwen3-4B-FP8 --local-dir /root/models/Qwen3-4B-FP8

hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/data/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 --local-dir /root/data/aime-2024
```

2. Convert from Hugging Face Format to Megatron Format

```
cd /root/slime
source scripts/models/qwen3-4B.sh

PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /root/models/Qwen3-4B \
    --save /root/models/Qwen3-4B_torch_dist
```

3. Run the script

```
bash scripts/low_precision/run-qwen3-4b-fp8.sh
```