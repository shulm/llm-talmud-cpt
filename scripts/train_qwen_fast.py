#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training script for Qwen3-1.7B - FAST VERSION with lazy loading
Loads data on-the-fly instead of loading all 642k sequences into memory
"""

import os
import sys
import json
import torch
from pathlib import Path
from typing import Optional
import subprocess
import random
from transformers import TrainerCallback

# Install required packages
def install_package(package_name):
    try:
        __import__(package_name.split('[')[0])
        return True
    except ImportError:
        print(f"Installing {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name, "--break-system-packages"])
        return True

print("Checking dependencies...")
install_package("transformers")
install_package("accelerate")
install_package("boto3")

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from torch.utils.data import IterableDataset
import boto3

# ═══════════════════════════════════════════════════════════════
#                         CONFIGURATION
# ═══════════════════════════════════════════════════════════════

MODEL_PATH = "/home/ec2-user/Qwen3-1.7B"
DATA_DIR = Path("/home/ec2-user/Jewish_Live/packed_sequences_1024")
OUTPUT_DIR = Path("/home/ec2-user/training_output")

S3_BUCKET = "llm-david"
S3_CHECKPOINT_PREFIX = "checkpoints_Qwen"

def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}

# Training hyperparameters
LEARNING_RATE = 2e-5
NUM_EPOCHS = 1
PER_DEVICE_BATCH_SIZE = int(os.environ.get("PER_DEVICE_BATCH_SIZE", "1"))
GRADIENT_ACCUMULATION_STEPS = int(os.environ.get("GRADIENT_ACCUMULATION_STEPS", "32"))
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM =0.0# 1.0
LOGGING_STEPS = 10
SAVE_STEPS = 500
SAVE_TOTAL_LIMIT = 3

USE_BF16 = env_bool(
    "USE_BF16",
    torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)(),
)
USE_FP16 = env_bool("USE_FP16", not USE_BF16)
if USE_FP16 and USE_BF16:
    raise ValueError("Set only one of USE_FP16 or USE_BF16.")
GRADIENT_CHECKPOINTING = True

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
# ═══════════════════════════════════════════════════════════════


class LazyPackedDataset(IterableDataset):
    """
    FAST: Lazy-loading dataset that reads files on-the-fly.
    Doesn't load all 642k sequences into memory!
    """
    
    def __init__(self, data_dir: Path, num_epochs: int = 1):
        self.data_dir = Path(data_dir)
        self.num_epochs = num_epochs
        
        # Just get list of batch files (fast!)
        self.batch_files = sorted(self.data_dir.glob("batch_*.jsonl"))
        
        if not self.batch_files:
            raise ValueError(f"No batch files found in {data_dir}")
        
        print(f"Found {len(self.batch_files)} batch files")
        print(f"Dataset will be loaded on-the-fly (lazy loading)")
        
        # Count total sequences (sample first few files to estimate)
        print("Estimating dataset size...")
        sample_count = 0
        for batch_file in self.batch_files[:5]:
            with open(batch_file, 'r') as f:
                sample_count += sum(1 for _ in f)
        
        avg_per_file = sample_count / min(5, len(self.batch_files))
        estimated_total = int(avg_per_file * len(self.batch_files))
        
        print(f"Estimated sequences: ~{estimated_total:,}")
        print(f"Estimated tokens: ~{estimated_total * 1024:,} ({estimated_total * 1024 / 1e6:.1f}M)")
    
    def __iter__(self):
        """Iterate through all sequences across all epochs."""
        for epoch in range(self.num_epochs):
            # Shuffle file order each epoch for better randomization
            batch_files = self.batch_files.copy()
            random.shuffle(batch_files)
            
            # Read files one by one
            for batch_file in batch_files:
                with open(batch_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            seq = json.loads(line)
                            
                            # Return as tensors
                            input_ids = torch.tensor(seq['input_ids'], dtype=torch.long)
                            yield {
                                'input_ids': input_ids,
                                'labels': input_ids,   # <= no .clone()
                            }
                            '''
                            yield {
                                'input_ids': input_ids,
                                'labels': input_ids.clone(),
                            }
                            '''
                        except:
                            continue


class S3CheckpointCallback:
    """Callback to upload checkpoints to S3."""
    
    def __init__(self, s3_bucket: str, s3_prefix: str):
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        self.s3_client = boto3.client('s3')
        print(f"S3 uploads enabled: s3://{s3_bucket}/{s3_prefix}/")
    
    def upload_checkpoint(self, checkpoint_dir: Path):
        """Upload checkpoint to S3."""
        checkpoint_name = checkpoint_dir.name
        print(f"\n📤 Uploading {checkpoint_name} to S3...")
        
        uploaded = 0
        for file_path in checkpoint_dir.rglob('*'):
            if file_path.is_file():
                relative_path = file_path.relative_to(checkpoint_dir)
                s3_key = f"{self.s3_prefix}/{checkpoint_name}/{relative_path}"
                
                try:
                    self.s3_client.upload_file(str(file_path), self.s3_bucket, s3_key)
                    uploaded += 1
                except Exception as e:
                    print(f"  ✗ Failed: {relative_path}: {e}")
        
        print(f"✅ Uploaded {uploaded} files to S3")


def load_tokenizer_with_fallback(model_path):
    """Load tokenizer with fallback methods."""
    print(f"Loading tokenizer from {model_path}...")
    
    # Try fast tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=True
        )
        print("✓ Loaded fast tokenizer")
        return tokenizer
    except:
        pass
    
    # Try slow tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False
        )
        print("✓ Loaded slow tokenizer")
        return tokenizer
    except:
        pass
    
    # Download from HuggingFace
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-1.7B", trust_remote_code=True
        )
        print("✓ Downloaded from HuggingFace")
        return tokenizer
    except Exception as e:
        print(f"❌ All tokenizer methods failed: {e}")
        sys.exit(1)


def setup_training():
    """Setup model, tokenizer, and datasets."""
    
    print(f"\n{'='*80}")
    print("🚀 FAST TRAINING SETUP (LAZY LOADING)")
    print('='*80)
    
    # Check GPU
    if not torch.cuda.is_available():
        print("❌ No GPU available!")
        sys.exit(1)
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    
    # Load tokenizer
    tokenizer = load_tokenizer_with_fallback(MODEL_PATH)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"✓ Tokenizer loaded (vocab: {tokenizer.vocab_size:,})")
    
    # Load model
    print(f"\nLoading model from {MODEL_PATH}...")
    model_dtype = torch.bfloat16 if USE_BF16 else torch.float16 if USE_FP16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        dtype=model_dtype,
        low_cpu_mem_usage=True,
        attn_implementation= "sdpa",#"flash_attention_2",#"sdpa",   # <= built-in attention
    ).to("cuda")


    '''
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        dtype=torch.float32
        #dtype=torch.float16 if USE_FP16 else torch.float32,
    )
    '''
    #if GRADIENT_CHECKPOINTING:
    #    model.gradient_checkpointing_enable()
    #    print("✓ Gradient checkpointing enabled")
    model.config.use_cache = False
    if GRADIENT_CHECKPOINTING:
        #model.gradient_checkpointing_enable(use_reentrant=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    num_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"✓ Model loaded: {num_params:.2f}B parameters")

    try:
        # Newer Transformers (passes kwargs through to torch.utils.checkpoint)
        model.gradient_checkpointing_enable(
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            #model.gradient_checkpointing_enable(use_reentrant=False)
        )
    except TypeError:
        # Older Transformers (no kwargs supported)
        model.gradient_checkpointing_enable()
    # Keep cache off with GC
    model.config.use_cache = False


    
    # Load dataset (FAST - lazy loading!)
    print(f"\nLoading training data from {DATA_DIR}...")
    if not DATA_DIR.exists():
        print(f"❌ Data directory not found: {DATA_DIR}")
        sys.exit(1)
    
    train_dataset = LazyPackedDataset(DATA_DIR, num_epochs=NUM_EPOCHS)
    
    print('='*80 + '\n')
    
    return model, tokenizer, train_dataset


def train():
    """Main training function."""
    
    model, tokenizer, train_dataset = setup_training()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Estimate steps (rough calculation)
    estimated_sequences = 642000  # Approximate
    steps_per_epoch = estimated_sequences // (PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    total_steps = steps_per_epoch * NUM_EPOCHS
    
    print(f"{'='*80}")
    print("📊 TRAINING CONFIGURATION")
    print('='*80)
    print(f"Estimated sequences:  ~642,000")
    print(f"Epochs:               {NUM_EPOCHS}")
    print(f"Batch size:           {PER_DEVICE_BATCH_SIZE}")
    print(f"Gradient accum:       {GRADIENT_ACCUMULATION_STEPS}")
    print(f"Effective batch:      {PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"Learning rate:        {LEARNING_RATE}")
    print(f"Estimated steps:      ~{total_steps:,}")
    print(f"Save every:           {SAVE_STEPS} steps")
    print(f"Lazy loading:         ✓ (fast startup!)")
    print('='*80 + '\n')
        
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=1,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=USE_FP16,
        bf16=USE_BF16,
        optim="adamw_bnb_8bit",                 # <= 8-bit optimizer
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,
        logging_dir=str(OUTPUT_DIR / "logs"),
        logging_steps=LOGGING_STEPS,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        eval_strategy="no",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=["tensorboard"],
        max_steps=total_steps,
    )
    '''
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=1,  # Dataset already handles NUM_EPOCHS
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        fp16=True,#USE_FP16,
        bf16 = False, 
        optim="adamw_bnb_8bit",#"adamw_torch",
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,
        logging_dir=str(OUTPUT_DIR / "logs"),
        logging_steps=LOGGING_STEPS,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        eval_strategy="no",
        remove_unused_columns=False,
        dataloader_num_workers=0,  # Must be 0 for IterableDataset
        report_to=["tensorboard"],
        max_steps=total_steps,  # Set explicit step limit
    )
    '''
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    
    # S3 callback
    s3_callback = S3CheckpointCallback(S3_BUCKET, S3_CHECKPOINT_PREFIX)


    class S3UploadCallback(TrainerCallback):
        def __init__(self, s3_callback):
            self.s3_callback = s3_callback

        def on_save(self, args, state, control, **kwargs):
            checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if checkpoint_dir.exists():
                self.s3_callback.upload_checkpoint(checkpoint_dir)
            return control  # must return control    
    '''
    class S3UploadCallback:
        def on_save(self, args, state, control, **kwargs):
            checkpoint_dir = OUTPUT_DIR / f"checkpoint-{state.global_step}"
            if checkpoint_dir.exists():
                s3_callback.upload_checkpoint(checkpoint_dir)
    '''
    trainer.add_callback(S3UploadCallback(s3_callback))

    #trainer.add_callback(S3UploadCallback())
    
    print(f"{'='*80}")
    print("🏃 STARTING TRAINING")
    print('='*80)
    print("Training will start IMMEDIATELY (no long loading wait!)")
    print(f"Monitor: tensorboard --logdir {OUTPUT_DIR}/logs")
    print('='*80 + '\n')
    resume_from_checkpoint = os.environ.get("RESUME_FROM_CHECKPOINT")
    try:
        if resume_from_checkpoint:
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            trainer.train()
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted")
        trainer.save_model(OUTPUT_DIR / "interrupted_checkpoint")
        return
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Save final model
    print(f"\n{'='*80}")
    print("💾 SAVING FINAL MODEL")
    print('='*80)
    
    final_model_dir = OUTPUT_DIR / "final_model"
    trainer.save_model(final_model_dir)
    print(f"✓ Saved to: {final_model_dir}")
    
    s3_callback.upload_checkpoint(final_model_dir)
    
    print("\n✅ Training complete!")
    print(f"📁 Local: {OUTPUT_DIR}/")
    print(f"📁 S3: s3://{S3_BUCKET}/{S3_CHECKPOINT_PREFIX}/\n")


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("🧠 QWEN3-1.7B TRAINING - FAST VERSION")
    print("=" * 80)
    print("✓ Lazy loading - starts in seconds, not minutes!")
    print("=" * 80 + "\n")
    
    train()
