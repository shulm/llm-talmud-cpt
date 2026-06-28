# 🚀 Complete Training Guide for Qwen3-1.7B

> Hardware note, 2026-06-28: this guide was copied from an older setup that mentions `g5.2xlarge` / A10G. The reviewed active instance is an AWS GPU Deep Learning AMI on `g4dn.2xlarge` with a Tesla T4 GPU.

## 📋 Overview

**What you're doing:**
- Training Qwen3-1.7B on Jewish texts (657M tokens)
- Using g5.2xlarge (24GB A10G GPU)
- 2 epochs with low learning rate (2e-5)
- Checkpoints saved to S3 every 500 steps

**Expected time:** 24-36 hours for 2 epochs

## ⚡ Quick Start (Copy & Paste)

```bash
cd /home/ec2-user

# Step 1: Pre-flight check (2 min)
python3 preflight_check.py

# Step 2: Rebuild data with optimal 1024 tokens (optional, ~10 min)
cd Jewish_Live
python3 rebuild_packed_optimized.py  # Edit SEQ_LENGTH = 1024 first
cd ..

# Step 3: Start training in screen session
screen -S training
python3 train_qwen.py

# Detach from screen: Ctrl+A then D
# Reattach: screen -r training
```

## 📊 Step-by-Step Guide

### Step 1: Pre-Flight Check ✈️

```bash
python3 preflight_check.py
```

**This verifies:**
- ✅ GPU is available (A10G with 24GB)
- ✅ Model downloaded (Qwen3-1.7B)
- ✅ Data prepared (packed sequences)
- ✅ Dependencies installed
- ✅ AWS credentials configured
- ✅ S3 bucket accessible
- ✅ Sufficient disk space

**If checks fail:**
```bash
# Install missing packages
pip3 install transformers accelerate boto3 --break-system-packages

# Configure AWS credentials
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Default region: us-east-1
# Default output format: json
```

### Step 2: Prepare Data (If Needed) 📦

**Option A: Use existing 2048-token sequences** (works but not optimal)
```bash
# Edit train_qwen.py and change:
DATA_DIR = Path("/home/ec2-user/Jewish_Live/packed_sequences")
```

**Option B: Rebuild with optimal 1024 tokens** (recommended)
```bash
cd /home/ec2-user/Jewish_Live

# Edit rebuild_packed_optimized.py:
# Change: SEQ_LENGTH = 1024

python3 rebuild_packed_optimized.py

# This creates: packed_sequences_1024/
# Time: ~10 minutes
# Result: 642k sequences (2× more than 2048!)
```

### Step 3: Start Training 🏃

**Use screen to keep training running after disconnect:**

```bash
# Create new screen session
screen -S training

# Inside screen, start training
python3 train_qwen.py

# Detach from screen (keep training running):
# Press: Ctrl+A, then D

# Reattach later:
screen -r training

# List all screens:
screen -ls
```

**Alternative: Use tmux**
```bash
tmux new -s training
python3 train_qwen.py
# Detach: Ctrl+B, then D
# Reattach: tmux attach -t training
```

**Alternative: Use nohup (simpler but no interaction)**
```bash
nohup python3 train_qwen.py > training.log 2>&1 &
tail -f training.log  # Watch logs
```

## 📊 Monitoring Training

### Option 1: TensorBoard (Recommended)

```bash
# In a new terminal/screen:
tensorboard --logdir training_output/logs --host 0.0.0.0 --port 6006

# Access in browser:
# http://<your-instance-ip>:6006
```

**What to monitor:**
- **Loss curve** - should decrease smoothly
- **Learning rate** - should follow cosine schedule
- **Gradient norm** - should be stable

### Option 2: Watch log files

```bash
# Watch training progress
watch -n 5 'tail -30 training_output/logs/events.out.tfevents.*'

# Watch GPU usage
watch -n 2 nvidia-smi
```

### Option 3: Check checkpoints

```bash
# List local checkpoints
ls -lh training_output/

# List S3 checkpoints
aws s3 ls s3://llm-david/checkpoints_Qwen/
```

## ⚙️ Training Configuration

### Current Settings (Optimized for g5.2xlarge)

```python
# Hardware
GPU: NVIDIA A10G (24GB VRAM)

# Hyperparameters
LEARNING_RATE = 2e-5           # Low LR for fine-tuning
NUM_EPOCHS = 2
PER_DEVICE_BATCH_SIZE = 2      # Conservative for 24GB
GRADIENT_ACCUMULATION_STEPS = 8 # Effective batch = 16

# Memory optimization
USE_FP16 = True                # Mixed precision (saves memory)
GRADIENT_CHECKPOINTING = True  # Saves memory (costs 20% speed)

# Checkpointing
SAVE_STEPS = 500               # Save every 500 steps
SAVE_TOTAL_LIMIT = 3           # Keep last 3 checkpoints locally
```

### Adjusting Settings (If Needed)

**If you run out of memory:**
```python
# Option 1: Reduce batch size
PER_DEVICE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16

# Option 2: Reduce sequence length (need to rebuild data)
# Use 512 instead of 1024
```

**If training is too slow:**
```python
# Option 1: Disable gradient checkpointing (uses more memory)
GRADIENT_CHECKPOINTING = False

# Option 2: Increase batch size (if memory allows)
PER_DEVICE_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
```

**If you want faster iterations:**
```python
# Save less frequently
SAVE_STEPS = 1000  # Instead of 500

# Log less frequently
LOGGING_STEPS = 50  # Instead of 10
```

## 📈 Expected Training Behavior

### Normal Training:

```
Step 10:   loss=3.245  lr=4.0e-07  speed=1.2s/it
Step 20:   loss=3.189  lr=8.0e-07  speed=1.2s/it
Step 50:   loss=3.067  lr=2.0e-06  speed=1.2s/it
Step 100:  loss=2.943  lr=4.0e-06  speed=1.2s/it
...
Step 500:  loss=2.567  lr=1.8e-05  speed=1.2s/it  ← Checkpoint saved
Step 1000: loss=2.421  lr=1.9e-05  speed=1.2s/it  ← Checkpoint saved
```

### What's normal:
- ✅ Loss decreases steadily
- ✅ Learning rate increases during warmup (first 500 steps)
- ✅ Learning rate decreases after warmup (cosine schedule)
- ✅ Speed ~1-2 seconds per iteration
- ✅ GPU utilization 90-100%

### Warning signs:
- ⚠️ Loss increases or stays flat → check learning rate
- ⚠️ Loss = NaN → reduce learning rate
- ⚠️ Speed >5 seconds per iteration → check GPU usage
- ⚠️ Out of memory errors → reduce batch size

## 💾 Checkpoint Management

### Checkpoints are saved:
1. **Locally:** `/home/ec2-user/training_output/checkpoint-{step}/`
2. **S3:** `s3://llm-david/checkpoints_Qwen/checkpoint-{step}/`

### Managing checkpoints:

```bash
# List local checkpoints
ls -lh training_output/checkpoint-*/

# List S3 checkpoints
aws s3 ls s3://llm-david/checkpoints_Qwen/

# Download specific checkpoint from S3
aws s3 sync s3://llm-david/checkpoints_Qwen/checkpoint-1000/ \
    ./downloaded_checkpoint/

# Delete old checkpoints from S3 (if needed)
aws s3 rm s3://llm-david/checkpoints_Qwen/checkpoint-500/ --recursive
```

### Checkpoint size:
- Each checkpoint: ~3.5 GB (model weights)
- 2 epochs, save every 500 steps: ~120 checkpoints
- Total S3 storage: ~420 GB

**Recommendation:** Delete old checkpoints after confirming new ones work.

## 🔍 Troubleshooting

### Issue: Out of Memory

**Solution:**
```python
# Edit train_qwen.py:
PER_DEVICE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
```

Or use 512-token sequences instead of 1024.

### Issue: Training is very slow

**Check GPU usage:**
```bash
nvidia-smi
# Should show 90-100% GPU utilization
# Should show ~22-23 GB memory used
```

**If GPU not fully utilized:**
- Check dataloader isn't bottleneck
- Disable gradient checkpointing if you have memory
- Increase batch size

### Issue: Loss is NaN

**Solution:**
```python
# Reduce learning rate:
LEARNING_RATE = 1e-5  # Instead of 2e-5

# Or increase warmup:
WARMUP_STEPS = 1000  # Instead of 500
```

### Issue: Connection lost to instance

**No problem! Training continues in screen/tmux:**
```bash
# Reconnect to instance
ssh ec2-user@<instance-ip>

# Reattach to training
screen -r training

# Check progress
ls training_output/checkpoint-*/
```

### Issue: AWS credentials error

**Solution:**
```bash
aws configure
# Re-enter credentials

# Test S3 access:
aws s3 ls s3://llm-david/
```

### Issue: Disk full

**Check space:**
```bash
df -h

# Clean up old checkpoints:
rm -rf training_output/checkpoint-500/
rm -rf training_output/checkpoint-1000/
# Keep only latest 2-3
```

## 📊 Estimated Timeline

### Full Training (2 epochs):

| Phase | Duration | Checkpoints |
|-------|----------|-------------|
| Epoch 1 | ~12-18 hours | ~60 checkpoints |
| Epoch 2 | ~12-18 hours | ~60 checkpoints |
| **Total** | **~24-36 hours** | **~120 checkpoints** |

### Per checkpoint cycle (500 steps):

```
Training:        ~10-15 minutes
Saving locally:  ~30 seconds
Uploading to S3: ~2-3 minutes
────────────────────────────────
Total:           ~13-18 minutes
```

### Monitoring schedule:

- **Every hour:** Check loss is decreasing
- **Every 3 hours:** Check a few checkpoints saved to S3
- **Every 6 hours:** Review TensorBoard
- **End of training:** Test final model

## 🎓 After Training Completes

### 1. Verify final model saved

```bash
# Check local final model
ls -lh training_output/final_model/

# Check S3
aws s3 ls s3://llm-david/checkpoints_Qwen/final_model/
```

### 2. Test the model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load fine-tuned model
model = AutoModelForCausalLM.from_pretrained(
    "training_output/final_model",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "training_output/final_model",
    trust_remote_code=True
)

# Test generation
prompt = "שאלה: מה דין "
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_length=100)
print(tokenizer.decode(outputs[0]))
```

### 3. Clean up

```bash
# Delete local checkpoints (keep final model)
rm -rf training_output/checkpoint-*/

# Optional: Download final model from S3 and delete instance
aws s3 sync s3://llm-david/checkpoints_Qwen/final_model/ \
    ./final_model_backup/
```

## 💡 Pro Tips

### 1. Use screen/tmux always
Training takes 24-36 hours. Always use screen/tmux so you can disconnect safely.

### 2. Monitor early
Watch the first hour closely to catch any issues early. If loss looks good after 1 hour, you're probably fine.

### 3. Save logs
```bash
python3 train_qwen.py 2>&1 | tee training_$(date +%Y%m%d_%H%M%S).log
```

### 4. Spot instance
Consider using spot instance to save money. Add shutdown protection in case of interruption:
```python
# Training script saves checkpoint on interrupt
# Can resume from last checkpoint
```

### 5. Incremental S3 upload
Checkpoints upload incrementally. Even if upload is interrupted, partial files help.

### 6. Test checkpoints periodically
Download and test checkpoint-1000, checkpoint-5000, etc. to verify quality improves.

## ✅ Success Checklist

Before you can say "done":

- [ ] Pre-flight check passed
- [ ] Training started in screen/tmux
- [ ] First checkpoint saved successfully (step 500)
- [ ] First checkpoint uploaded to S3
- [ ] TensorBoard accessible
- [ ] Loss decreasing smoothly
- [ ] GPU utilization 90-100%
- [ ] Epoch 1 completed
- [ ] Epoch 2 completed
- [ ] Final model saved locally
- [ ] Final model uploaded to S3
- [ ] Test generation works
- [ ] Model performs well on Talmudic text

## 🎉 Summary

```bash
# The complete workflow:
python3 preflight_check.py               # 2 min
python3 rebuild_packed_optimized.py      # 10 min (optional)
screen -S training                       # Create session
python3 train_qwen.py                    # 24-36 hours
# Ctrl+A, D to detach
# Come back later: screen -r training
```

**You now have:**
- ✅ Qwen3-1.7B fine-tuned on 657M Jewish text tokens
- ✅ 2 epochs of training with low LR
- ✅ All checkpoints backed up to S3
- ✅ A model that understands Talmudic Hebrew!

Good luck! 🍀
