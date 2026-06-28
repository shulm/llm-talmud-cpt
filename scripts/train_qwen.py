#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training script for Qwen3-1.7B on Jewish texts.
Historical eager-loading trainer. The reviewed active instance is g4dn.2xlarge
with a Tesla T4 GPU; prefer train_qwen_fast.py for current runs.
"""

import os
import sys
import json
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import subprocess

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
install_package("datasets")
install_package("boto3")

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from torch.utils.data import Dataset
import boto3

# ═══════════════════════════════════════════════════════════════
#                         CONFIGURATION
# ═══════════════════════════════════════════════════════════════

# Paths
MODEL_PATH = "/home/ec2-user/Qwen3-1.7B"
DATA_DIR = Path("/home/ec2-user/Jewish_Live/packed_sequences_1024")  # Use 1024-token sequences
OUTPUT_DIR = Path("/home/ec2-user/training_output")

# S3 Configuration
S3_BUCKET = "llm-david"
S3_CHECKPOINT_PREFIX = "checkpoints_Qwen"

# Training hyperparameters for the historical eager-loading version.
LEARNING_RATE = 2e-5
NUM_EPOCHS = 2
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8  # Effective batch = 2*8 = 16
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
LOGGING_STEPS = 10
SAVE_STEPS = 500               # Save checkpoint every 500 steps
SAVE_TOTAL_LIMIT = 3           # Keep only last 3 checkpoints locally

# Memory optimization
USE_FP16 = True                # Mixed precision training
GRADIENT_CHECKPOINTING = True  # Reduces memory at cost of ~20% speed

# ═══════════════════════════════════════════════════════════════


class PackedSequenceDataset(Dataset):
    """
    Dataset for packed sequences.
    Each sequence is already 1024 tokens with proper padding.
    """
    
    def __init__(self, data_dir: Path, split: str = "train"):
        self.data_dir = Path(data_dir)
        self.sequences = []
        
        print(f"Loading dataset from {data_dir}...")
        
        # Load all batch files
        batch_files = sorted(self.data_dir.glob("batch_*.jsonl"))
        
        if not batch_files:
            raise ValueError(f"No batch files found in {data_dir}")
        
        print(f"Found {len(batch_files)} batch files")
        
        for batch_file in batch_files:
            with open(batch_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        seq = json.loads(line)
                        self.sequences.append(seq)
                    except:
                        continue
        
        print(f"Loaded {len(self.sequences):,} sequences")
        
        # Calculate statistics
        total_tokens = sum(len(seq['input_ids']) for seq in self.sequences)
        avg_length = total_tokens / len(self.sequences) if self.sequences else 0
        
        print(f"Total tokens: {total_tokens:,} ({total_tokens/1e6:.1f}M)")
        print(f"Average sequence length: {avg_length:.0f}")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        
        # Return as tensors
        input_ids = torch.tensor(seq['input_ids'], dtype=torch.long)
        
        # For causal LM, labels are the same as input_ids
        # The model will shift them internally
        return {
            'input_ids': input_ids,
            'labels': input_ids.clone(),
        }


class S3CheckpointCallback:
    """
    Callback to automatically upload checkpoints to S3.
    """
    
    def __init__(self, s3_bucket: str, s3_prefix: str):
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        self.s3_client = boto3.client('s3')
        
        print(f"S3 Checkpoint saving enabled:")
        print(f"  Bucket: {s3_bucket}")
        print(f"  Prefix: {s3_prefix}")
    
    def upload_checkpoint(self, checkpoint_dir: Path):
        """Upload checkpoint directory to S3."""
        checkpoint_name = checkpoint_dir.name
        
        print(f"\n{'='*80}")
        print(f"📤 Uploading checkpoint to S3: {checkpoint_name}")
        print('='*80)
        
        # Upload all files in checkpoint directory
        for file_path in checkpoint_dir.rglob('*'):
            if file_path.is_file():
                # Compute S3 key
                relative_path = file_path.relative_to(checkpoint_dir)
                s3_key = f"{self.s3_prefix}/{checkpoint_name}/{relative_path}"
                
                try:
                    # Upload file
                    self.s3_client.upload_file(
                        str(file_path),
                        self.s3_bucket,
                        s3_key
                    )
                    print(f"  ✓ Uploaded: {relative_path}")
                except Exception as e:
                    print(f"  ✗ Failed to upload {relative_path}: {e}")
        
        print(f"✅ Checkpoint uploaded: s3://{self.s3_bucket}/{self.s3_prefix}/{checkpoint_name}/")
        print('='*80 + '\n')


def setup_training():
    """Setup model, tokenizer, and datasets."""
    
    print(f"\n{'='*80}")
    print("🚀 TRAINING SETUP")
    print('='*80)
    
    # Check GPU
    if not torch.cuda.is_available():
        print("❌ No GPU available! This script requires a GPU.")
        sys.exit(1)
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    
    # Load tokenizer
    print(f"\nLoading tokenizer from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=True
    )
    
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"✓ Tokenizer loaded (vocab: {tokenizer.vocab_size:,})")
    
    # Load model
    print(f"\nLoading model from {MODEL_PATH}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        dtype=torch.float16 if USE_FP16 else torch.float32,
    )
    
    # Enable gradient checkpointing for memory efficiency
    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        print("✓ Gradient checkpointing enabled (saves memory)")
    
    # Model info
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Model loaded:")
    print(f"  Total parameters: {num_params/1e9:.2f}B")
    print(f"  Trainable parameters: {trainable_params/1e9:.2f}B")
    
    # Load dataset
    print(f"\nLoading training data from {DATA_DIR}...")
    train_dataset = PackedSequenceDataset(DATA_DIR)
    
    print('='*80 + '\n')
    
    return model, tokenizer, train_dataset


def train():
    """Main training function."""
    
    # Setup
    model, tokenizer, train_dataset = setup_training()
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Calculate training steps
    total_steps = (len(train_dataset) // (PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)) * NUM_EPOCHS
    
    print(f"{'='*80}")
    print("📊 TRAINING CONFIGURATION")
    print('='*80)
    print(f"Training samples:     {len(train_dataset):,}")
    print(f"Epochs:               {NUM_EPOCHS}")
    print(f"Batch size:           {PER_DEVICE_BATCH_SIZE}")
    print(f"Gradient accum:       {GRADIENT_ACCUMULATION_STEPS}")
    print(f"Effective batch:      {PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"Learning rate:        {LEARNING_RATE}")
    print(f"Total steps:          {total_steps:,}")
    print(f"Save every:           {SAVE_STEPS} steps")
    print(f"Warmup steps:         {WARMUP_STEPS}")
    print(f"Mixed precision:      {USE_FP16}")
    print(f"Gradient checkpoint:  {GRADIENT_CHECKPOINTING}")
    print('='*80 + '\n')
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        
        # Training hyperparameters
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        
        # Optimization
        fp16=USE_FP16,
        optim="adamw_torch",
        
        # Learning rate schedule
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,
        
        # Logging
        logging_dir=str(OUTPUT_DIR / "logs"),
        logging_steps=LOGGING_STEPS,
        logging_first_step=True,
        
        # Checkpointing
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        
        # Evaluation (disabled for pure training)
        eval_strategy="",#evaluation_strategy="no",
        
        # Other
        remove_unused_columns=False,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        
        # Reporting
        report_to=["tensorboard"],
    )
    
    # Data collator (handles padding if needed)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Setup S3 checkpoint callback
    s3_callback = S3CheckpointCallback(S3_BUCKET, S3_CHECKPOINT_PREFIX)
    
    # Custom callback to upload to S3 after each checkpoint
    class S3UploadCallback:
        def on_save(self, args, state, control, **kwargs):
            # Get latest checkpoint directory
            checkpoint_dir = OUTPUT_DIR / f"checkpoint-{state.global_step}"
            if checkpoint_dir.exists():
                s3_callback.upload_checkpoint(checkpoint_dir)
    
    trainer.add_callback(S3UploadCallback())
    
    # Print training start
    print(f"{'='*80}")
    print("🏃 STARTING TRAINING")
    print('='*80)
    print(f"Monitor with: tensorboard --logdir {OUTPUT_DIR}/logs")
    print('='*80 + '\n')
    
    # Train!
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("Saving checkpoint before exit...")
        trainer.save_model(OUTPUT_DIR / "interrupted_checkpoint")
        s3_callback.upload_checkpoint(OUTPUT_DIR / "interrupted_checkpoint")
        return
    except Exception as e:
        print(f"\n\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Save final model
    print(f"\n{'='*80}")
    print("💾 SAVING FINAL MODEL")
    print('='*80)
    
    final_model_dir = OUTPUT_DIR / "final_model"
    trainer.save_model(final_model_dir)
    
    print(f"✓ Model saved to: {final_model_dir}")
    
    # Upload final model to S3
    s3_callback.upload_checkpoint(final_model_dir)
    
    # Training stats
    print(f"\n{'='*80}")
    print("📊 TRAINING COMPLETE")
    print('='*80)
    print(f"Total steps: {trainer.state.global_step:,}")
    print(f"Final loss: {trainer.state.log_history[-1].get('loss', 'N/A'):.4f}")
    print(f"Training time: {trainer.state.log_history[-1].get('train_runtime', 0)/3600:.2f} hours")
    print('='*80 + '\n')
    
    print("✅ Training finished successfully!")
    print(f"\n📁 Local output: {OUTPUT_DIR}/")
    print(f"📁 S3 checkpoints: s3://{S3_BUCKET}/{S3_CHECKPOINT_PREFIX}/")
    print()


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("🧠 QWEN3-1.7B TRAINING ON JEWISH TEXTS")
    print("=" * 80)
    print("Historical eager trainer; current reviewed target is g4dn.2xlarge / Tesla T4")
    print("=" * 80 + "\n")
    
    train()
