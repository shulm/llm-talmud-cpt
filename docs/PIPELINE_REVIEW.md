# CPT Pipeline Review

Review date: 2026-06-28

Hardware reviewed: AWS GPU Deep Learning AMI on `g4dn.2xlarge`, Tesla T4 GPU with about 15 GB usable VRAM.

## Flow

1. Base model lives at `/home/ec2-user/Qwen3-1.7B`.
2. Tokenized corpus snapshot lives at `/home/ec2-user/all_texts_tokenized.jsonl`.
3. Packed CPT data lives at `/home/ec2-user/Jewish_Live/packed_sequences_1024`.
4. `scripts/train_qwen_fast.py` trains Qwen3-1.7B as a causal language model.
5. Checkpoints are written locally to `/home/ec2-user/training_output` and uploaded to `s3://llm-david/checkpoints_Qwen/`.

## Data Observed

- `packed_sequences_1024`: 643 batch files.
- Total packed examples: 642,135 sequences.
- Packed data size: about 4.5 GB.
- Sequence format: JSONL records with `input_ids`.

## Checkpoints Observed

Local `/home/ec2-user/training_output`:

- `checkpoint-9500`
- `checkpoint-10000`
- `checkpoint-10031`
- `final_model`
- `logs`

S3 `s3://llm-david/checkpoints_Qwen/`:

- `checkpoint-9000/`
- `checkpoint-9500/`
- `checkpoint-10000/`
- `checkpoint-10031/`
- `final_model/`

Trainer state for `checkpoint-10031`:

- `global_step`: 10031
- `epoch`: 1.0
- `max_steps`: 10031
- `train_batch_size`: 1
- Last logged losses: 2.9852 at step 10010, 3.0341 at step 10020, 3.1355 at step 10030

## Notes

- The old prose docs describe a two-epoch run, but the saved trainer state indicates the reviewed CPT run completed a one-epoch/max-step schedule.
- The fast trainer originally had a hard-coded resume from `/home/ec2-user/training_output/checkpoint-9500`; the repo copy now uses the optional `RESUME_FROM_CHECKPOINT` environment variable.
- The repacking script originally expected `/home/ec2-user/Jewish_Live/all_texts_tokenized.jsonl`, but the reviewed instance stores the file at `/home/ec2-user/all_texts_tokenized.jsonl`. The repo copy now supports `TOKENIZED_JSONL` and falls back to the reviewed EC2 path.
- Historical setup docs mention `g5.2xlarge` / A10G, but the user-confirmed active instance is `g4dn.2xlarge` / Tesla T4.
- The repo copy now computes CPT `max_steps` from the actual T4-friendly batch defaults instead of the stale printed batch settings in the copied script.
