# LLM Talmud CPT

Continued pretraining / next-token prediction pipeline for Qwen3-1.7B on the Jewish/Talmudic corpus.

This repository contains the source snapshot copied from the EC2 training instance on 2026-06-28. It intentionally does not commit corpora, packed JSONL batches, model weights, optimizer states, or checkpoints.

## Current EC2 Snapshot

- Instance: `ec2-user@ec2-34-220-168-71.us-west-2.compute.amazonaws.com`
- AWS image/class: AWS GPU Deep Learning AMI on `g4dn.2xlarge`
- GPU reviewed: Tesla T4, about 15 GB usable VRAM
- Base model: `/home/ec2-user/Qwen3-1.7B`
- Main packed dataset: `/home/ec2-user/Jewish_Live/packed_sequences_1024`
- Packed dataset size: 643 `batch_*.jsonl` files, 642,135 sequences, about 4.5 GB
- Tokenized source snapshot: `/home/ec2-user/all_texts_tokenized.jsonl`, about 4.8 GB
- CPT output: `/home/ec2-user/training_output`
- S3 prefix: `s3://llm-david/checkpoints_Qwen/`

The latest local CPT state reviewed was `checkpoint-10031` plus `final_model`. Its trainer state reports `global_step=10031`, `epoch=1.0`, `max_steps=10031`, and recent loss around `3.14`.

Some copied historical docs still mention `g5.2xlarge` / A10G. The active reviewed instance is `g4dn.2xlarge` / Tesla T4.

## Primary Scripts

- `scripts/train_qwen_fast.py`: current lazy-loading CPT trainer. Defaults are adjusted for `g4dn.2xlarge` / Tesla T4: per-device batch `1`, gradient accumulation `32`, fp16 on T4, bf16 only on supported GPUs.
- `scripts/train_qwen.py`: older eager-loading trainer that reads all packed sequences into memory.
- `scripts/rebuild_packed_optimized.py`: repacks tokenized JSONL to 512/1024/2048 token fixed-length batches.
- `scripts/preflight_check.py`: checks GPU, data, model, AWS, and disk state on the EC2 host.

## Run On EC2

```bash
cd /home/ec2-user
python3 -m pip install -r requirements.txt --break-system-packages
python3 scripts/preflight_check.py
python3 scripts/train_qwen_fast.py
```

To resume from a specific checkpoint:

```bash
RESUME_FROM_CHECKPOINT=/home/ec2-user/training_output/checkpoint-9500 \
python3 scripts/train_qwen_fast.py
```

To rebuild packed sequences from the current EC2 tokenized file:

```bash
TOKENIZED_JSONL=/home/ec2-user/all_texts_tokenized.jsonl \
OUTPUT_BASE_DIR=/home/ec2-user/Jewish_Live \
SEQ_LENGTH=1024 \
python3 scripts/rebuild_packed_optimized.py
```

## Known Gaps

The old pipeline README refers to `merge_tokenize_ultrafast.py`, `validate_and_pack_final.py`, and `training_guide_doc_masks.py`, but those files were not present anywhere under `/home/ec2-user` during the 2026-06-28 review. The committed repo therefore starts from the available tokenized JSONL / packed sequence stage.

See `docs/PIPELINE_REVIEW.md` for the reviewed state and artifact map.
