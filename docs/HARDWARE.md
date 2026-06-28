# Hardware

Reviewed on 2026-06-28:

- AWS GPU Deep Learning AMI
- Instance type: `g4dn.2xlarge`
- GPU: NVIDIA Tesla T4
- VRAM: about 15 GB usable

Recommended defaults for this instance:

- Precision: fp16
- bf16: disabled unless `torch.cuda.is_bf16_supported()` returns true
- CPT per-device batch size: `1`
- CPT gradient accumulation: `32`
- Optimizer: `adamw_bnb_8bit`
- Attention implementation: `sdpa`

Historical copied docs in this repository may mention `g5.2xlarge` / A10G. Treat those as old notes, not the current target environment.
