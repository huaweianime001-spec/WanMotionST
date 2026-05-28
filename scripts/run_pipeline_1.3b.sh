#!/usr/bin/env bash
# End-to-end WanMotion-ST pipeline (Wan2.1-T2V-1.3B smoke / full run).
set -euo pipefail

source "${HOME}/anaconda3/etc/profile.d/conda.sh"
conda activate WanMotionST

cd "${HOME}/WanMotion-ST"

CKPT="${CKPT:-checkpoints/Wan2.1-T2V-1.3B}"
DRIVER="${DRIVER:-/home/bro/Wan2.2-motion/examples/kling_20260512.mp4}"
REF="${REF:-examples/cat.png}"
TARGET="${TARGET:-examples/corgi.png}"
PROMPT="${PROMPT:-a corgi raises its right paw and licking satisfiedly}"
SIZE="${SIZE:-832*480}"
FRAMES="${FRAMES:-49}"
STEPS_LORA="${STEPS_LORA:-50}"
STEPS_MOTION="${STEPS_MOTION:-50}"
SAMPLE_STEPS="${SAMPLE_STEPS:-30}"

mkdir -p checkpoints output
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ ! -e "${CKPT}" ]]; then
  ln -sfn "${HOME}/models/Wan2.1-T2V-1.3B" "${CKPT}"
fi

echo "=== 1/5 heads_pos ==="
python collect_head_types.py --task t2v-1.3B --output checkpoints/heads_pos.pt

echo "=== 2/5 spatial LoRA ==="
python train_spatial_lora.py \
  --task t2v-1.3B --ckpt_dir "${CKPT}" \
  --driver_video "${DRIVER}" --ref_image "${REF}" --prompt "${PROMPT}" \
  --heads_pos checkpoints/heads_pos.pt --output checkpoints/spatial_lora.pt \
  --size "${SIZE}" --frame_num "${FRAMES}" --steps "${STEPS_LORA}" --save_every 25

echo "=== 3/5 temporal LoRA ==="
python train_temporal_lora.py \
  --task t2v-1.3B --ckpt_dir "${CKPT}" \
  --driver_video "${DRIVER}" --ref_image "${REF}" --prompt "${PROMPT}" \
  --spatial_lora checkpoints/spatial_lora.pt \
  --heads_pos checkpoints/heads_pos.pt --output checkpoints/temporal_lora.pt \
  --size "${SIZE}" --frame_num "${FRAMES}" --steps "${STEPS_LORA}" --save_every 25

echo "=== 4/5 motion adapter ==="
python train_motion.py \
  --task t2v-1.3B --ckpt_dir "${CKPT}" \
  --driver_video "${DRIVER}" --ref_image "${REF}" --prompt "${PROMPT}" \
  --output checkpoints/motion.pt --low_vram \
  --size "${SIZE}" --frame_num "${FRAMES}" --steps "${STEPS_MOTION}" --save_every 25

echo "=== 5/5 generate ==="
python generate_motion_st.py \
  --task t2v-1.3B --ckpt_dir "${CKPT}" \
  --image "${TARGET}" --motion_video "${DRIVER}" \
  --motion_ref_image "${REF}" --prompt "${PROMPT}" \
  --motion_ckpt checkpoints/motion.pt \
  --heads_pos checkpoints/heads_pos.pt \
  --spatial_lora checkpoints/spatial_lora.pt \
  --temporal_lora checkpoints/temporal_lora.pt \
  --size "${SIZE}" --frame_num "${FRAMES}" --sample_steps "${SAMPLE_STEPS}" \
  --keep_gpu --save_file output/motion_st_result.mp4

echo "Done: output/motion_st_result.mp4"
