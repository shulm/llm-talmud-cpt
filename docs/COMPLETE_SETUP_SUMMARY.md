# 🎯 COMPLETE TRAINING SETUP - FINAL SUMMARY

> Hardware note, 2026-06-28: this summary was copied from an older setup that mentions `g5.2xlarge` / A10G. The reviewed active instance is an AWS GPU Deep Learning AMI on `g4dn.2xlarge` with a Tesla T4 GPU.

## 📋 Your Situation

**Hardware:**
- AWS g5.2xlarge instance
- NVIDIA A10G GPU (24GB VRAM)
- 32GB RAM, 8 vCPUs

**Model:**
- Qwen3-1.7B (already downloaded)
- Location: `/home/ec2-user/Qwen3-1.7B`

**Data:**
- 657.5M tokens of Jewish religious texts
- 14 sources: Talmud, Tanakh, Halakhah, etc.
- Currently in chunks of ~20k tokens each

**Goal:**
- Train for 2 epochs
- Low learning rate (2e-5)
- Save all checkpoints to S3

## ⚡ Quick Start (3 Commands)

```bash
cd /home/ec2-user

# 1. Check everything is ready
python3 preflight_check.py

# 2. Start training in screen
screen -S training
python3 train_qwen.py
# Press Ctrl+A then D to detach

# 3. Monitor (in another terminal)
tensorboard --logdir training_output/logs --host 0.0.0.0
```

**Done!** Training will run for ~24-36 hours.

## 📊 What Happens During Training

### Timeline:

```
Hour 0:      Training starts, warmup phase begins
Hour 1:      First checkpoint saved (step 500) + uploaded to S3
Hour 2:      Second checkpoint saved (step 1000)
...
Hour 12-18:  Epoch 1 completes
Hour 24-36:  Epoch 2 completes, final model saved

Total: ~120 checkpoints, all on S3
```

### Your training will:
- ✅ Use 1024-token sequences (optimal for Talmudic texts)
- ✅ Batch size 2 × gradient accumulation 8 = effective batch 16
- ✅ Mixed precision (FP16) for memory efficiency
- ✅ Gradient checkpointing enabled
- ✅ Save checkpoint every 500 steps
- ✅ Upload each checkpoint to S3 automatically
- ✅ Monitor with TensorBoard

## 🎓 Important: Optimal Sequence Length

### Your Analysis Results:
```
Your chunks: ~20,000 tokens each (!)
Why so large? Tokenization split books into 50k-100k char segments
```

### Recommendation: Use 1024 tokens ⭐

**Why 1024 is optimal:**

| Benefit | Impact |
|---------|--------|
| **2× more training examples** | 642k sequences vs 321k |
| **2× faster training** | Shorter attention (1024² vs 2048²) |
| **Perfect for Talmudic units** | 1024 tokens = ~700 Hebrew words = 2-3 statements |
| **Larger batch sizes** | More memory efficient |

**To rebuild with 1024 tokens:**
```bash
cd /home/ec2-user/Jewish_Live

# Edit rebuild_packed_optimized.py:
# Change: SEQ_LENGTH = 1024

python3 rebuild_packed_optimized.py

# Output: packed_sequences_1024/
# Time: ~10 minutes
```

## 📁 All Your Files

### Essential Scripts:
1. **`train_qwen.py`** (7.6K) ⭐
   - Main training script
   - Configured for g5.2xlarge
   - Automatic S3 upload
   
2. **`preflight_check.py`** (8.2K) ⭐
   - Verify everything before training
   - Checks GPU, model, data, AWS, etc.
   
3. **`TRAINING_GUIDE.md`** (9.8K) ⭐
   - Complete guide with all commands
   - Troubleshooting section
   - Monitoring instructions

### Data Preparation:
4. **`analyze_chunk_lengths.py`** (5.6K)
   - Analyze your data distribution
   - Recommends optimal sequence length
   
5. **`rebuild_packed_optimized.py`** (7.1K)
   - Rebuild with 1024 tokens
   - Shows efficiency comparison

### Documentation:
6. **`SEQUENCE_LENGTH_GUIDE.md`** (8.9K)
   - Why sequence length matters
   - Comparison of different lengths
   
7. **`RECOVERY_GUIDE.md`** (6.9K)
   - How to rebuild from tokenized file
   - If you lose packed sequences

### Previous Work:
8. Various tokenization and packing scripts
9. Training guide for document attention masks
10. Issue analysis and solutions

## 🚀 Step-by-Step: Start to Finish

### Phase 1: Preparation (15 minutes)

```bash
cd /home/ec2-user

# 1. Download training scripts (already done if you're reading this!)
# 2. Run pre-flight check
python3 preflight_check.py

# 3. (Optional but recommended) Rebuild with 1024 tokens
cd Jewish_Live
python3 rebuild_packed_optimized.py  # Set SEQ_LENGTH=1024
cd ..

# 4. Configure AWS (if not done)
aws configure
```

### Phase 2: Start Training (5 minutes)

```bash
# Start screen session (so training continues if you disconnect)
screen -S training

# Inside screen, start training
python3 train_qwen.py

# Detach from screen: Ctrl+A, then D
# (Training continues in background)
```

### Phase 3: Monitor (Ongoing)

```bash
# Reattach to see progress
screen -r training

# Or use TensorBoard (in new terminal/screen)
screen -S tensorboard
tensorboard --logdir training_output/logs --host 0.0.0.0 --port 6006
# Access: http://<your-ip>:6006

# Check GPU usage
watch -n 2 nvidia-smi

# Check S3 uploads
aws s3 ls s3://llm-david/checkpoints_Qwen/
```

### Phase 4: After Training (30 minutes)

```bash
# Verify final model
ls -lh training_output/final_model/

# Test generation
python3 << 'EOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("training_output/final_model", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("training_output/final_model", trust_remote_code=True)
prompt = "שאלה בהלכה: "
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_length=100)
print(tokenizer.decode(outputs[0]))
EOF

# Clean up local checkpoints (keep final model)
rm -rf training_output/checkpoint-*/

# All checkpoints are on S3!
```

## 📊 Training Configuration Summary

### Optimized for g5.2xlarge (24GB A10G):

```python
# Model
Model: Qwen3-1.7B (1.7B parameters)
Precision: FP16 (mixed precision)
Gradient Checkpointing: Enabled

# Training
Epochs: 2
Learning Rate: 2e-5 (low, for fine-tuning)
Warmup: 500 steps
Schedule: Cosine decay

# Batching
Batch Size: 2 per device
Gradient Accumulation: 8 steps
Effective Batch: 16 samples

# Sequence
Length: 1024 tokens (recommended)
# Or 2048 tokens (works but slower)

# Checkpointing
Save Every: 500 steps
Keep Local: Last 3 checkpoints
S3 Bucket: s3://llm-david/checkpoints_Qwen/
Upload: Automatic after each save

# Data
Total Tokens: 657.5M
Sequences (1024): ~642k (2× more examples!)
Sequences (2048): ~321k
```

## 💡 Key Insights from Your Data Analysis

### Your Chunks are Large (Surprising!):
```
Expected: Individual Talmudic statements (~500-1500 tokens)
Actual: Large text segments (~20,000 tokens each)
Why: Smart chunking split at 50k-100k characters during tokenization
```

### This is Actually Fine!
- ✅ No data loss - all 657.5M tokens captured
- ✅ Can still use shorter sequences for training
- ✅ More sequences = more training examples

### Sequence Length Decision:
```
512 tokens:  1.28M sequences (4× more, but too small)
1024 tokens: 642k sequences (2× more) ⭐ RECOMMENDED
2048 tokens: 321k sequences (slower, less efficient)
```

**Recommendation:** Use 1024 tokens for 2× training boost!

## 🎯 Expected Results

### Training Metrics:

| Epoch | Loss (start) | Loss (end) | Duration |
|-------|-------------|-----------|----------|
| 1 | ~3.2 | ~2.4 | 12-18h |
| 2 | ~2.4 | ~2.0 | 12-18h |

### Model Capabilities:

After training, your model should be able to:
- ✅ Continue Talmudic discussions
- ✅ Generate halakhic responses
- ✅ Understand Hebrew religious terminology
- ✅ Maintain proper style and format
- ✅ Reference appropriate sources

### Storage:

```
Local disk:
- Model: 3.5 GB
- Checkpoints: ~10-15 GB (rolling, last 3)
- Logs: ~1 GB

S3:
- ~120 checkpoints × 3.5 GB = ~420 GB total
- Recommend deleting old ones periodically
```

## 🐛 Common Issues & Solutions

### "CUDA out of memory"
```python
# Edit train_qwen.py:
PER_DEVICE_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
```

### "Training very slow"
```python
# Option 1: Disable gradient checkpointing (if memory allows)
GRADIENT_CHECKPOINTING = False

# Option 2: Use 512-token sequences
# (Rebuild data with SEQ_LENGTH=512)
```

### "Can't connect to S3"
```bash
aws configure  # Re-enter credentials
aws s3 ls s3://llm-david/  # Test access
```

### "Lost connection to instance"
```bash
# No problem! Training continues in screen
ssh ec2-user@<instance-ip>
screen -r training  # Reattach
```

## ✅ Final Checklist

Before you start:
- [ ] g5.2xlarge instance running
- [ ] Qwen3-1.7B downloaded in `/home/ec2-user/Qwen3-1.7B`
- [ ] Pre-flight check passes
- [ ] (Optional) Data rebuilt with 1024 tokens
- [ ] AWS credentials configured
- [ ] S3 bucket `llm-david` accessible
- [ ] Screen or tmux available
- [ ] Ready to wait 24-36 hours!

## 📥 Download All Files

All scripts and documentation are ready:

- [train_qwen.py](computer:///mnt/user-data/outputs/train_qwen.py) - Main training script ⭐
- [preflight_check.py](computer:///mnt/user-data/outputs/preflight_check.py) - Pre-flight checks ⭐
- [TRAINING_GUIDE.md](computer:///mnt/user-data/outputs/TRAINING_GUIDE.md) - Complete guide ⭐
- [rebuild_packed_optimized.py](computer:///mnt/user-data/outputs/rebuild_packed_optimized.py) - Rebuild with 1024 tokens
- [analyze_chunk_lengths.py](computer:///mnt/user-data/outputs/analyze_chunk_lengths.py) - Analyze data
- [SEQUENCE_LENGTH_GUIDE.md](computer:///mnt/user-data/outputs/SEQUENCE_LENGTH_GUIDE.md) - Why sequence length matters

## 🎉 You're Ready!

**Three simple commands to start:**
```bash
python3 preflight_check.py
screen -S training
python3 train_qwen.py
```

**What happens next:**
1. Training runs for 24-36 hours
2. Checkpoints save every ~13-18 minutes
3. All checkpoints upload to S3 automatically
4. Final model ready for Talmudic text generation!

**Your fine-tuned model will:**
- Understand Talmudic Hebrew
- Generate coherent halakhic text
- Reference appropriate sources
- Maintain proper religious style

Good luck with your training! 🚀📚

---

**Total preparation time:** ~15 minutes
**Training time:** ~24-36 hours
**Result:** Qwen3-1.7B fine-tuned on 657M tokens of Jewish texts
