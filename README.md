# WanMotion-ST

**Spatial–Temporal decoupled motion transfer for Wan video models.**

This project combines:

1. **CLIP motion conditioning** (from [Wan2.2-motion](https://github.com/Wan-Video/Wan2.2)) — extract motion tokens from a driver video and inject them into Wan cross-attention.
2. **Spatial / temporal head decoupling** (from [FollowYourMotion](https://github.com/mayuelala/FollowYourMotion)) — split self-attention Q/K/V into spatial and temporal head groups, then train **separate LoRAs** for better motion fidelity.

Supported base models:

| Task key | Hugging Face model | VRAM (inference, approx.) |
|----------|-------------------|---------------------------|
| `t2v-1.3B` | [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | ~8–12 GB with `--fast` |
| `ti2v-5B` | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | ~20–24 GB with `--keep_gpu` |

## Pipeline overview

```mermaid
flowchart LR
  subgraph inputs
    DV[Driver video]
    RI[Reference image]
    TI[Target appearance image]
    PR[Text prompt]
  end
  subgraph motion
    CLIP[CLIP MotionClipEncoder]
    AD[MotionContextAdapter]
  end
  subgraph dit
    SA[Decoupled self-attn\nspatial + temporal heads]
    SL[Spatial LoRA]
    TL[Temporal LoRA]
    CA[Cross-attn + motion tokens]
  end
  DV --> CLIP --> AD --> CA
  TI --> VAE
  PR --> T5 --> CA
  SA --> SL
  SA --> TL
  CA --> OUT[Generated video]
  VAE --> OUT
```

## Install

```bash
cd WanMotion-ST
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Download a Wan checkpoint into `checkpoints/` (example for 1.3B):

```bash
pip install huggingface_hub
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir checkpoints/Wan2.1-T2V-1.3B
```

For TI2V 5B:

```bash
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir checkpoints/Wan2.2-TI2V-5B
```

## Quick start (inference)

Place assets under `examples/` (driver video, target image, optional motion-alignment reference).

### 1. Head split (one-time per base model)

```bash
python collect_head_types.py \
  --ckpt_dir checkpoints/Wan2.1-T2V-1.3B \
  --task t2v-1.3B \
  --output checkpoints/heads_pos.pt
```

Optional: pass `--heads_pos 0,0,0,0,1,1,1,1,1,1,1,1` (12 heads for 1.3B) after running FollowYourMotion’s attention analysis.

### 2. Train spatial LoRA (appearance / first-frame)

```bash
python train_spatial_lora.py \
  --task t2v-1.3B \
  --ckpt_dir checkpoints/Wan2.1-T2V-1.3B \
  --driver_video examples/driver.mp4 \
  --ref_image examples/ref_align.png \
  --prompt "a cat raising its paw" \
  --heads_pos checkpoints/heads_pos.pt \
  --output checkpoints/spatial_lora.pt \
  --size 832*480 --frame_num 49 --steps 400
```

### 3. Train temporal LoRA (motion dynamics)

```bash
python train_temporal_lora.py \
  --task t2v-1.3B \
  --ckpt_dir checkpoints/Wan2.1-T2V-1.3B \
  --driver_video examples/driver.mp4 \
  --ref_image examples/ref_align.png \
  --prompt "a cat raising its paw" \
  --spatial_lora checkpoints/spatial_lora.pt \
  --heads_pos checkpoints/heads_pos.pt \
  --output checkpoints/temporal_lora.pt \
  --steps 400
```

### 4. Train CLIP motion adapter (optional, improves cross-video transfer)

```bash
python train_motion.py \
  --ckpt_dir checkpoints/Wan2.1-T2V-1.3B \
  --driver_video examples/driver.mp4 \
  --ref_image examples/ref_align.png \
  --prompt "a cat raising its paw" \
  --output checkpoints/motion.pt \
  --low_vram
```

Use `train_motion_st.py` as an alias to the same script.

### 5. Generate with new appearance + transferred motion

```bash
python generate_motion_st.py \
  --task t2v-1.3B \
  --ckpt_dir checkpoints/Wan2.1-T2V-1.3B \
  --image examples/target_corgi.png \
  --motion_video examples/driver.mp4 \
  --motion_ref_image examples/ref_align.png \
  --prompt "a corgi raising its paw on a wooden floor" \
  --motion_ckpt checkpoints/motion.pt \
  --heads_pos checkpoints/heads_pos.pt \
  --spatial_lora checkpoints/spatial_lora.pt \
  --temporal_lora checkpoints/temporal_lora.pt \
  --fast --keep_gpu
```

**TI2V 5B** — same flags with `--task ti2v-5B` and `--ckpt_dir checkpoints/Wan2.2-TI2V-5B`.

Pre-cache CLIP motion:

```bash
python extract_motion.py \
  --motion_video examples/driver.mp4 \
  --ref_image examples/ref_align.png \
  --output checkpoints/motion_cache.pt

python generate_motion_st.py ... --motion_cache checkpoints/motion_cache.pt
```

## Project layout

| Path | Role |
|------|------|
| `wan/modules/motion_transfer/` | CLIP encoder, motion adapter, video I/O |
| `wan/modules/decoupled_attention.py` | Spatial/temporal QKV split (FYM-style) |
| `wan/modules/lora_utils.py` | PEFT spatial / temporal LoRA injection |
| `wan/textimage2video_motion_st.py` | Full inference pipeline |
| `collect_head_types.py` | Export `heads_pos.pt` |
| `train_spatial_lora.py` | Spatial LoRA training |
| `train_temporal_lora.py` | Temporal LoRA training |
| `train_motion.py` | CLIP motion adapter training |
| `generate_motion_st.py` | Combined inference |

## Tips

- **`--motion_ref_image`**: use the image that matches how the driver video was cropped (e.g. original cat photo if the driver was generated from it).
- **`--fast`**: 49 frames, 40 steps, 832×480 — good default for 24 GB GPUs on 5B.
- **Head labels**: for best results, classify heads with [FollowYourMotion `Collect_attn_map.py`](https://github.com/mayuelala/FollowYourMotion) and pass the resulting pattern to `collect_head_types.py --heads_pos`.
- **Order of training**: spatial LoRA → temporal LoRA → (optional) motion adapter → inference with all three.

## Acknowledgements

- [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) — base video diffusion codebase  
- [mayuelala/FollowYourMotion](https://github.com/mayuelala/FollowYourMotion) — spatial-temporal decoupled finetuning  
- [Wan2.2-motion](https://github.com/Wan-Video/Wan2.2) — CLIP motion transfer module  

## License

See `LICENSE.txt` (Wan team license applies to upstream Wan code).
