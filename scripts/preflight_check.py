#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-flight checklist - Verify everything is ready for training
"""

import os
import sys
import json
from pathlib import Path
import subprocess

print("\n" + "=" * 80)
print("✈️  PRE-FLIGHT CHECKLIST FOR TRAINING")
print("=" * 80 + "\n")

checks_passed = 0
checks_total = 0

def check(name, passed, details=""):
    global checks_passed, checks_total
    checks_total += 1
    
    status = "✅" if passed else "❌"
    print(f"{status} {name}")
    if details:
        print(f"   {details}")
    
    if passed:
        checks_passed += 1
    
    return passed

# ═══════════════════════════════════════════════════════════════
# 1. GPU Check
# ═══════════════════════════════════════════════════════════════

print("1️⃣  GPU CHECK")
print("-" * 80)

try:
    import torch
    gpu_available = torch.cuda.is_available()
    
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        check("GPU Available", True, f"{gpu_name} with {gpu_memory:.1f} GB VRAM")
        
        # Check if it matches the reviewed Deep Learning AMI instance.
        is_t4 = "T4" in gpu_name
        check("Expected GPU for g4dn.2xlarge", is_t4,
              "Tesla T4 expected for g4dn.2xlarge" if not is_t4 else "")
        
        # Check memory is sufficient
        sufficient_memory = gpu_memory >= 14
        check("Sufficient VRAM", sufficient_memory, 
              f"{gpu_memory:.1f} GB (need about 15 GB for T4 defaults)" if not sufficient_memory else "")
    else:
        check("GPU Available", False, "No GPU detected!")
        
except Exception as e:
    check("PyTorch/CUDA", False, f"Error: {e}")

print()

# ═══════════════════════════════════════════════════════════════
# 2. Model Check
# ═══════════════════════════════════════════════════════════════

print("2️⃣  MODEL CHECK")
print("-" * 80)

MODEL_PATH = Path("/home/ec2-user/Qwen3-1.7B")

model_exists = MODEL_PATH.exists()
check("Model directory exists", model_exists, str(MODEL_PATH))

if model_exists:
    config_file = MODEL_PATH / "config.json"
    model_safetensors = MODEL_PATH / "model.safetensors"
    tokenizer_file = MODEL_PATH / "tokenizer.json"
    
    check("config.json exists", config_file.exists())
    check("model weights exist", model_safetensors.exists())
    check("tokenizer exists", tokenizer_file.exists())
    
    # Check model size
    if model_safetensors.exists():
        model_size_gb = model_safetensors.stat().st_size / 1e9
        check("Model size", model_size_gb > 3, f"{model_size_gb:.2f} GB")

print()

# ═══════════════════════════════════════════════════════════════
# 3. Data Check
# ═══════════════════════════════════════════════════════════════

print("3️⃣  DATA CHECK")
print("-" * 80)

# Check for 1024-token packed sequences
DATA_DIR_1024 = Path("/home/ec2-user/Jewish_Live/packed_sequences_1024")
data_1024_exists = DATA_DIR_1024.exists()

if not data_1024_exists:
    # Check if original data exists
    DATA_DIR_ORIGINAL = Path("/home/ec2-user/Jewish_Live/packed_sequences")
    data_original_exists = DATA_DIR_ORIGINAL.exists()
    
    check("1024-token sequences", False, 
          "Need to run: rebuild_packed_optimized.py with SEQ_LENGTH=1024")
    check("Original 2048-token sequences", data_original_exists,
          "Can use these, but 1024 is recommended")
else:
    check("1024-token sequences", True, str(DATA_DIR_1024))
    
    # Count batch files
    batch_files = list(DATA_DIR_1024.glob("batch_*.jsonl"))
    num_batches = len(batch_files)
    check("Batch files present", num_batches > 0, f"{num_batches} batches")
    
    if num_batches > 0:
        # Count sequences
        total_sequences = 0
        for batch_file in batch_files[:5]:  # Sample first 5
            with open(batch_file) as f:
                total_sequences += sum(1 for _ in f)
        
        estimated_total = total_sequences * (num_batches / min(5, num_batches))
        check("Sequences available", estimated_total > 100000, 
              f"~{estimated_total:,.0f} sequences")

# Check tokenized source
TOKENIZED_FILE = Path("/home/ec2-user/Jewish_Live/all_texts_tokenized.jsonl")
tokenized_exists = TOKENIZED_FILE.exists()
check("Tokenized source file", tokenized_exists, 
      "Available for rebuilding if needed")

print()

# ═══════════════════════════════════════════════════════════════
# 4. Dependencies Check
# ═══════════════════════════════════════════════════════════════

print("4️⃣  DEPENDENCIES CHECK")
print("-" * 80)

def check_package(package_name):
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

check("transformers", check_package("transformers"), 
      "pip install transformers" if not check_package("transformers") else "")
check("accelerate", check_package("accelerate"),
      "pip install accelerate" if not check_package("accelerate") else "")
check("boto3 (S3)", check_package("boto3"),
      "pip install boto3" if not check_package("boto3") else "")
check("torch", check_package("torch"))

print()

# ═══════════════════════════════════════════════════════════════
# 5. AWS/S3 Check
# ═══════════════════════════════════════════════════════════════

print("5️⃣  AWS/S3 CHECK")
print("-" * 80)

try:
    import boto3
    s3_client = boto3.client('s3')
    
    # Try to list buckets (checks credentials)
    try:
        s3_client.list_buckets()
        check("AWS credentials configured", True)
    except Exception as e:
        check("AWS credentials configured", False, 
              "Run: aws configure")
    
    # Check target bucket exists
    try:
        s3_client.head_bucket(Bucket='llm-david')
        check("S3 bucket 'llm-david' accessible", True)
    except Exception as e:
        check("S3 bucket 'llm-david' accessible", False, 
              "Check bucket name and permissions")
        
except Exception as e:
    check("boto3 available", False, str(e))

print()

# ═══════════════════════════════════════════════════════════════
# 6. Disk Space Check
# ═══════════════════════════════════════════════════════════════

print("6️⃣  DISK SPACE CHECK")
print("-" * 80)

try:
    import shutil
    stat = shutil.disk_usage("/home/ec2-user")
    
    free_gb = stat.free / 1e9
    total_gb = stat.total / 1e9
    used_gb = stat.used / 1e9
    
    sufficient_space = free_gb > 50
    check("Disk space", sufficient_space, 
          f"{free_gb:.1f} GB free / {total_gb:.1f} GB total" + 
          (" - Need 50+ GB free" if not sufficient_space else ""))
    
except Exception as e:
    check("Disk space check", False, str(e))

print()

# ═══════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════

print("=" * 80)
print(f"📊 CHECKLIST SUMMARY: {checks_passed}/{checks_total} checks passed")
print("=" * 80)

if checks_passed == checks_total:
    print("\n✅ ALL CHECKS PASSED - Ready for training!")
    print("\nNext steps:")
    print("  1. (Optional) Rebuild with 1024 tokens: python3 rebuild_packed_optimized.py")
    print("  2. Start training: python3 train_qwen.py")
    print("  3. Monitor: tensorboard --logdir training_output/logs")
elif checks_passed >= checks_total * 0.8:
    print("\n⚠️  MOST CHECKS PASSED - Review warnings above")
    print("\nYou can proceed, but fix warnings for optimal results.")
else:
    print("\n❌ CRITICAL ISSUES FOUND - Fix errors before training")
    print("\nResolve the failed checks above before proceeding.")

print()

# ═══════════════════════════════════════════════════════════════
# Estimated training time
# ═══════════════════════════════════════════════════════════════

if gpu_available and data_1024_exists:
    print("=" * 80)
    print("⏱️  ESTIMATED TRAINING TIME")
    print("=" * 80)
    
    # Rough estimates for g4dn.2xlarge
    if num_batches > 0:
        # ~642k sequences with 1024 tokens
        # batch_size=2, grad_accum=8, so 16 samples per update
        # ~40k updates per epoch
        # T4 throughput varies strongly with precision, batch size, and IO.
        # ~40k * 15 / 3600 = ~167 hours per epoch? That seems way too long
        
        # More realistic throughput depends on the Deep Learning AMI stack and 8-bit optimizer.
        # 1.7B params, 657M tokens, 2 epochs = 1.3B tokens total
        # At ~2000 tokens/sec throughput: 1.3B / 2000 / 3600 = ~180 hours
        
        # Let's estimate more conservatively
        print("With 1024-token sequences on Tesla T4 (g4dn.2xlarge, ~16GB):")
        print("  - Batch size: 1")
        print("  - Gradient accumulation: 32")
        print("  - Sequences: ~642k")
        print("  - 2 epochs")
        print()
        print("Estimated time: workload-dependent; validate from TensorBoard after the first 500 steps")
        print()
        print("💡 Tip: Run in screen/tmux session:")
        print("   screen -S training")
        print("   python3 train_qwen.py")
        print("   # Ctrl+A, D to detach")
    
    print("=" * 80)
    print()
