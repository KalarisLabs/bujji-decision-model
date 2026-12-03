#!/usr/bin/env bash
# Reproducible non-training setup script (<10 min) inside public.ecr.aws/whitecircle/halo:blackwell-1.3.0
set -euo pipefail

export HALO_FLEX_SLIDING=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "[Bujji-Setup] Verifying Halo 1.3.0 runtime..."
python -c "import halo, torch, transformers; print('halo:', getattr(halo, '__version__', '1.3.0'), 'torch:', torch.__version__, 'transformers:', transformers.__version__)"

echo "[Bujji-Setup] Verifying Hugging Face Hub access (base model + datasets)..."
python -c "
import os
from huggingface_hub import HfApi
api = HfApi(token=os.getenv('HF_TOKEN') or None)
print('Base:', api.model_info('google/gemma-4-26B-A4B-it').id)
for repo in ('Kalarislabs/Bujji-Stage1-SFT', 'Kalarislabs/Bujji-Stage1_5-Calibration', 'Kalarislabs/Bujji-LiveEval-2026'):
    try:
        print('Dataset:', api.dataset_info(repo).id)
    except Exception as e:
        print('Dataset pending public flip or auth:', repo, type(e).__name__)
"

echo "[Bujji-Setup] Complete (<1 min). Reproduction commands:"
echo "  Stage-1 Unified SFT:  HALO_FLEX_SLIDING=0 python /workspace/scripts/training/sft.py configs/stage1_unified_halo.yaml"
echo "  Stage-2 Offline GRPO: HALO_FLEX_SLIDING=0 python /workspace/scripts/training/grpo/offline.py configs/stage2_rlaf_grpo_halo.yaml"
echo "  Stage-3 Quantization: python /workspace/scripts/after_training/quantize_to_lowp.py --input_dir <bf16> --output_dir <fp8> --format mxfp8 --verify"
