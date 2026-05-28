#!/usr/bin/env bash
# Resume from motion training (after spatial/temporal LoRA are saved).
set -euo pipefail
source "${HOME}/anaconda3/etc/profile.d/conda.sh"
conda activate WanMotionST
cd "${HOME}/WanMotion-ST"

CKPT="${CKPT:-checkpoints/Wan2.1-T2V-1.3B}"
DRIVER="${DRIVER:-/home/bro/Wan2.2-motion/examples/kling_20260512.mp4}"
REF="${REF:-examples/cat.png}"
TARGET="${TARGET:-examples/corgi.png}"
PROMPT="${PROMPT:-a corgi raises its right paw like the reference motion}"
SIZE="${SIZE:-832*480}"
FRAMES="${FRAMES:-17}"
STEPS_MOTION="${STEPS_MOTION:-1}"
SAMPLE_STEPS="${SAMPLE_STEPS:-20}"

mkdir -p checkpoints output
[[ -e "${CKPT}" ]] || ln -sfn "${HOME}/models/Wan2.1-T2V-1.3B" "${CKPT}"

echo "=== motion adapter ==="
python train_motion.py \
  --task t2v-1.3B --ckpt_dir "${CKPT}" \
  --driver_video "${DRIVER}" --ref_image "${REF}" --prompt "${PROMPT}" \
  --output checkpoints/motion.pt --low_vram \
  --size "${SIZE}" --frame_num "${FRAMES}" --steps "${STEPS_MOTION}" --save_every 1

echo "=== generate ==="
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
