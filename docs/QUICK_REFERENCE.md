# Quick Reference Card - Jewish Texts LLM Pipeline

## 🚀 Complete Workflow (Copy & Paste)

```bash
cd /home/ec2-user/Jewish_Live

# Step 1: Install dependencies (if needed)
pip3 install tqdm transformers numpy --break-system-packages

# Step 2: Tokenize all JSON files (~1.5-2 hours)
python3 merge_tokenize_ultrafast.py

# Step 3: Validate & pack with document masks (~15 min)
python3 validate_and_pack_final.py

# Step 4: Review results
cat validation_report.txt
ls -lh packed_sequences_final/

# Step 5: Train (see training_guide_doc_masks.py for examples)
```

## 📊 Expected Timeline

| Step | Time | Output |
|------|------|--------|
| Tokenization | ~1.5-2 hrs | all_texts_tokenized.jsonl (~2GB) |
| Validation | ~15 min | validation_report.txt |
| Packing | ~15 min | packed_sequences_final/ (~200k sequences) |
| **Total** | **~2 hrs** | **Ready for training!** |

## 🔧 Configuration Quick Edit

### Speed up tokenization (if it's slow)
Edit `merge_tokenize_ultrafast.py`:
```python
CHUNK_CHARS = 30000  # Smaller = faster (default: 50000)
```

### Change sequence length
Edit `validate_and_pack_final.py`:
```python
SEQ_LENGTH = 4096  # Longer sequences (default: 2048)
```

### Disable document masks (faster training)
Edit `validate_and_pack_final.py`:
```python
CREATE_DOC_MASKS = False  # Simpler packing (default: True)
```

## 📁 Output Files Location

```
/home/ec2-user/Jewish_Live/
├── all_texts_tokenized.jsonl           # After step 2
├── packed_sequences_final/              # After step 3
│   ├── batch_0000.jsonl
│   ├── batch_0001.jsonl
│   └── ... (multiple batches)
└── validation_report.txt                # After step 3
```

## 💻 Training Commands (PyTorch/HuggingFace)

### Simple training (no document masks)
```python
from training_guide_doc_masks import SimplePackedDataset
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", trust_remote_code=True)
dataset = SimplePackedDataset(data_dir="packed_sequences_final/")

training_args = TrainingArguments(
    output_dir="./output",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    fp16=True,
    num_train_epochs=3,
)

trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
trainer.train()
```

### Advanced training (with document masks)
```python
from training_guide_doc_masks import DocumentPackedDataset

dataset = DocumentPackedDataset(data_dir="packed_sequences_final/")
# Rest same as above
```

## 🐛 Quick Troubleshooting

| Problem | Solution |
|---------|----------|
| ModuleNotFoundError | `pip3 install tqdm transformers numpy --break-system-packages` |
| Tokenization slow | Check CHUNK_CHARS=50000 (not 100000) |
| Out of memory | Reduce batch_size, increase gradient_accumulation_steps |
| Validation errors | Check validation_report.txt, usually harmless |
| Can't find files | Check you're in `/home/ec2-user/Jewish_Live/` |

## 📊 Validate Your Output

### Check tokenization worked
```bash
# Should show ~6000+ lines
wc -l all_texts_tokenized.jsonl

# Should show ~2GB
ls -lh all_texts_tokenized.jsonl

# Check first few lines
head -n 3 all_texts_tokenized.jsonl
```

### Check packing worked
```bash
# Should show 200k-250k lines
wc -l packed_sequences_final/batch_*.jsonl

# Should show multiple batch files
ls -lh packed_sequences_final/

# View validation report
cat validation_report.txt
```

## 🎯 Performance Targets

| Metric | Expected Value |
|--------|----------------|
| Total tokens | 400-500M |
| Sequences | 200k-250k |
| Packing efficiency | 90-95% |
| Avg docs/sequence | 2-3 |
| Tokenization speed | ~3-4 docs/sec |

## 🔍 Monitor Progress

### During tokenization
```bash
# Watch progress in another terminal
watch -n 5 'tail -n 20 nohup.out'

# Check file size growing
watch -n 10 'ls -lh all_texts_tokenized.jsonl'
```

### During training
```bash
# Monitor GPU usage
watch -n 2 nvidia-smi

# Watch logs
tail -f output/training_logs.txt
```

## ⚡ Speed Optimization Tips

### For tokenization
1. Use ultra-fast script (not old version)
2. Set CHUNK_CHARS=50000 (optimal)
3. Close other programs
4. Check CPU at 100%

### For training
1. Use fp16=True (2x faster)
2. Increase batch size if you have GPU memory
3. Use gradient_checkpointing for large models
4. Use SimplePackedDataset if you don't need doc masks

## 📝 One-Liner Checks

```bash
# Count documents per source
grep -o '"source":"[^"]*"' all_texts_tokenized.jsonl | sort | uniq -c | sort -rn

# Check sequence lengths
head -1000 packed_sequences_final/batch_0000.jsonl | jq '.input_ids | length' | sort | uniq -c

# Total number of sequences
cat packed_sequences_final/batch_*.jsonl | wc -l

# Disk space used
du -sh packed_sequences_final/
```

## ✅ Checklist Before Training

- [ ] validation_report.txt shows no errors
- [ ] Packing efficiency > 85%
- [ ] All batch files readable: `cat packed_sequences_final/batch_0000.jsonl | jq . | head`
- [ ] Total sequences > 100k
- [ ] GPU has enough memory (check with `nvidia-smi`)
- [ ] Training script tested on 1-2 batches first

## 🎉 Ready to Train!

You now have:
- ✅ 400-500M tokens from Jewish texts
- ✅ Efficiently packed sequences (90-95% efficiency)
- ✅ Optional document attention masks
- ✅ Validated and ready for training

**Next step:** Run training script from `training_guide_doc_masks.py`!

---

**Time investment:** ~2 hours
**Result:** Production-ready training data
**Quality:** Optimal packing, validated, documented
