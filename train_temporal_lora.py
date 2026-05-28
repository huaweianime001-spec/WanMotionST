#!/usr/bin/env python3
"""Train temporal LoRA (after spatial LoRA) on full video latents."""
import argparse
import logging
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from tqdm import tqdm

from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
from wan.modules.decoupled_attention import apply_decoupled_self_attention
from wan.modules.lora_utils import inject_temporal_lora, save_trainable_lora, set_lora_trainable
from wan.modules.model import WanModel
from wan.modules.motion_transfer.video_io import align_video_to_image, load_video_frames
from wan.modules.t5 import T5EncoderModel
from wan.utils.utils import masks_like

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


def load_vae(config, ckpt_dir, device):
    if config.vae_checkpoint.startswith("Wan2.1"):
        from wan.modules.vae2_1 import Wan2_1_VAE
        return Wan2_1_VAE(
            vae_pth=os.path.join(ckpt_dir, config.vae_checkpoint),
            device=device,
        )
    from wan.modules.vae2_2 import Wan2_2_VAE
    return Wan2_2_VAE(os.path.join(ckpt_dir, config.vae_checkpoint), device=device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="t2v-1.3B", choices=["t2v-1.3B", "ti2v-5B"])
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--driver_video", required=True)
    p.add_argument("--ref_image", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--spatial_lora", required=True)
    p.add_argument("--heads_pos", default="checkpoints/heads_pos.pt")
    p.add_argument("--output", default="checkpoints/temporal_lora.pt")
    p.add_argument("--size", default="832*480")
    p.add_argument("--frame_num", type=int, default=49)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()

    cfg = WAN_CONFIGS[args.task]
    device = torch.device(f"cuda:{args.device}")
    max_area = MAX_AREA_CONFIGS.get(args.size, 832 * 480)

    heads_pos = torch.load(args.heads_pos, map_location="cpu", weights_only=True)["heads_pos"]

    model = WanModel.from_pretrained(args.ckpt_dir).to(device)
    apply_decoupled_self_attention(model, heads_pos)
    inject_temporal_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_rank,
        spatial_lora_path=args.spatial_lora,
        freeze_spatial=True,
    )
    set_lora_trainable(model, spatial=False, temporal=True)
    model.train()

    vae = load_vae(cfg, args.ckpt_dir, device)
    ref = Image.open(args.ref_image).convert("RGB")
    video = load_video_frames(args.driver_video, args.frame_num, device)
    video, _, _ = align_video_to_image(
        video, ref, max_area=max_area,
        patch_size=cfg.patch_size, vae_stride=cfg.vae_stride)
    video_cthw = video.squeeze(0).permute(1, 0, 2, 3).contiguous()

    with torch.no_grad():
        target_z = vae.encode([video_cthw])[0]
        cond_z = vae.encode([video_cthw[:, :1]])[0]
    vae.model.cpu()

    t5 = T5EncoderModel(
        text_len=cfg.text_len,
        dtype=cfg.t5_dtype,
        device=torch.device("cpu"),
        checkpoint_path=os.path.join(args.ckpt_dir, cfg.t5_checkpoint),
        tokenizer_path=os.path.join(args.ckpt_dir, cfg.t5_tokenizer),
    )
    with torch.no_grad():
        context = t5([args.prompt], torch.device("cpu"))
        context = [c.to(device) for c in context]

    patch = cfg.patch_size
    _, t_lat, h_lat, w_lat = target_z.shape
    seq_len = (t_lat * h_lat * w_lat) // (patch[1] * patch[2])
    mask1, mask2 = masks_like([target_z], zero=True)
    optim = AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    num_train = cfg.num_train_timesteps

    for step in tqdm(range(1, args.steps + 1), desc="temporal_lora"):
        optim.zero_grad(set_to_none=True)
        noise = torch.randn_like(target_z)
        t_scalar = torch.randint(1, num_train, (1,), device=device)
        sigma = t_scalar.float() / num_train
        noisy = (1.0 - sigma) * target_z + sigma * noise
        noisy = (1.0 - mask2[0]) * cond_z + mask2[0] * noisy

        t_val = t_scalar.to(dtype=target_z.dtype)
        temp_ts = (mask2[0][0][:, ::2, ::2] * t_val).flatten()
        if temp_ts.size(0) < seq_len:
            temp_ts = torch.cat([
                temp_ts,
                temp_ts.new_ones(seq_len - temp_ts.size(0)) * t_val,
            ])
        timestep_b = temp_ts.unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=cfg.param_dtype):
            pred = model([noisy], t=timestep_b, context=[context[0]], seq_len=seq_len)[0]
        target = noise - target_z
        loss = F.mse_loss(pred.float(), target.float())
        if pred.shape[2] > 1:
            pr = torch.abs(pred[:, :, 1:] - pred[:, :, :-1])
            tr = torch.abs(target[:, :, 1:] - target[:, :, :-1])
            loss = loss + (1 - F.cosine_similarity(pr, tr, dim=2).mean())
        loss.backward()
        optim.step()

        if step % args.save_every == 0 or step == args.steps:
            save_trainable_lora(model, args.output)

    log.info("Done: %s", args.output)


if __name__ == "__main__":
    main()
