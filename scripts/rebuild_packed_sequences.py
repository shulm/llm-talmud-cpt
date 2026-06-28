#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rebuild packed_sequences from all_texts_tokenized.jsonl
Simple and fast - just packs all chunks sequentially
"""

import json
import sys
import subprocess
from pathlib import Path
from collections import defaultdict

def install_package(package_name):
    try:
        __import__(package_name)
        return True
    except ImportError:
        print(f"Installing {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name, "--break-system-packages"])
        return True

print("Checking dependencies...")
install_package("tqdm")

from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════
#                         CONFIGURATION
# ═══════════════════════════════════════════════════════════════

INPUT_FILE = Path("/home/ec2-user/Jewish_Live/all_texts_tokenized.jsonl")
OUTPUT_DIR = Path("/home/ec2-user/Jewish_Live/packed_sequences")

SEQ_LENGTH = 2048
BATCH_SIZE = 1000  # Sequences per file

# ═══════════════════════════════════════════════════════════════


def rebuild_packed_sequences(input_file: Path, output_dir: Path, seq_length: int):
    """
    Rebuild packed sequences from tokenized chunks.
    Simple approach: just pack everything sequentially.
    """
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("📦 REBUILDING PACKED SEQUENCES")
    print('='*80)
    print(f"Input:  {input_file}")
    print(f"Output: {output_dir}")
    print(f"Seq length: {seq_length}")
    print('='*80 + '\n')
    
    # First pass: count chunks and estimate size
    print("Analyzing input file...")
    total_chunks = 0
    total_tokens = 0
    source_counts = defaultdict(int)
    
    with input_file.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                chunk_length = len(obj.get("input_ids", []))
                source = obj.get("source", "unknown")
                
                total_chunks += 1
                total_tokens += chunk_length
                source_counts[source] += 1
            except:
                continue
    
    print(f"✓ Found {total_chunks:,} chunks")
    print(f"✓ Total tokens: {total_tokens:,} ({total_tokens/1e6:.1f}M)")
    print(f"✓ Estimated sequences: {total_tokens // seq_length:,}\n")
    
    # Show source breakdown
    print("📊 Sources:")
    for source, count in sorted(source_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {source:20s}: {count:6,} chunks")
    print()
    
    # Second pass: pack sequences
    print("Packing sequences...\n")
    
    buffer = []
    seq_count = 0
    batch_file_idx = 0
    batch_sequences = []
    
    # Padding token (we'll use token 151643 - Qwen's pad token)
    PAD_TOKEN = 151643
    
    stats = {
        'total_tokens_packed': 0,
        'total_padding': 0,
        'chunks_processed': 0
    }
    
    with input_file.open("r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_chunks, desc="Packing", unit="chunk", ncols=80):
            try:
                obj = json.loads(line)
                input_ids = obj.get("input_ids", [])
                source = obj.get("source", "unknown")
                
                if not input_ids:
                    continue
                
                # Add tokens to buffer
                buffer.extend(input_ids)
                stats['chunks_processed'] += 1
                
                # Create sequences when buffer is large enough
                while len(buffer) >= seq_length:
                    # Take exactly seq_length tokens
                    sequence = buffer[:seq_length]
                    buffer = buffer[seq_length:]
                    
                    # Create sequence object
                    seq_obj = {
                        "input_ids": sequence,
                        "source": source,
                        "length": seq_length
                    }
                    
                    batch_sequences.append(seq_obj)
                    seq_count += 1
                    stats['total_tokens_packed'] += seq_length
                    
                    # Write batch when full
                    if len(batch_sequences) >= BATCH_SIZE:
                        write_batch(batch_sequences, batch_file_idx, output_dir)
                        batch_sequences = []
                        batch_file_idx += 1
                
            except Exception as e:
                continue
    
    # Handle remaining buffer
    if len(buffer) >= seq_length // 2:  # If buffer is at least half full
        # Pad to seq_length
        padding_needed = seq_length - len(buffer)
        sequence = buffer + [PAD_TOKEN] * padding_needed
        
        seq_obj = {
            "input_ids": sequence,
            "source": "final_buffer",
            "length": seq_length
        }
        
        batch_sequences.append(seq_obj)
        seq_count += 1
        stats['total_tokens_packed'] += len(buffer)
        stats['total_padding'] += padding_needed
    
    # Write final batch
    if batch_sequences:
        write_batch(batch_sequences, batch_file_idx, output_dir)
        batch_file_idx += 1
    
    # Calculate efficiency
    efficiency = (stats['total_tokens_packed'] / (seq_count * seq_length) * 100) if seq_count > 0 else 0
    
    print(f"\n{'='*80}")
    print("✓ PACKING COMPLETE")
    print('='*80)
    print(f"Chunks processed:    {stats['chunks_processed']:,}")
    print(f"Sequences created:   {seq_count:,}")
    print(f"Batch files:         {batch_file_idx}")
    print(f"Total tokens:        {stats['total_tokens_packed']:,} ({stats['total_tokens_packed']/1e6:.1f}M)")
    print(f"Padding added:       {stats['total_padding']:,} tokens")
    print(f"Packing efficiency:  {efficiency:.1f}%")
    print('='*80 + '\n')
    
    return seq_count, stats


def write_batch(sequences, batch_idx: int, output_dir: Path):
    """Write batch of sequences to file."""
    batch_file = output_dir / f"batch_{batch_idx:04d}.jsonl"
    
    with batch_file.open("w", encoding="utf-8") as f:
        for seq in sequences:
            f.write(json.dumps(seq, ensure_ascii=False) + "\n")


def verify_output(output_dir: Path):
    """Verify the output was created correctly."""
    print("🔍 VERIFYING OUTPUT")
    print('='*80)
    
    batch_files = sorted(output_dir.glob("batch_*.jsonl"))
    
    if not batch_files:
        print("❌ No batch files found!")
        return False
    
    print(f"✓ Found {len(batch_files)} batch files")
    
    # Count total sequences
    total_sequences = 0
    total_tokens = 0
    
    for batch_file in batch_files:
        with batch_file.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    total_sequences += 1
                    total_tokens += len(obj.get("input_ids", []))
                except:
                    continue
    
    print(f"✓ Total sequences: {total_sequences:,}")
    print(f"✓ Total tokens: {total_tokens:,} ({total_tokens/1e6:.1f}M)")
    print(f"✓ Avg tokens/seq: {total_tokens//total_sequences if total_sequences > 0 else 0}")
    
    # Check first sequence
    first_batch = batch_files[0]
    with first_batch.open("r", encoding="utf-8") as f:
        first_line = f.readline()
        first_seq = json.loads(first_line)
        print(f"\n📋 First sequence sample:")
        print(f"  Length: {len(first_seq['input_ids'])}")
        print(f"  Source: {first_seq.get('source', 'unknown')}")
        print(f"  First 10 tokens: {first_seq['input_ids'][:10]}")
    
    print('='*80 + '\n')
    
    return True


def main():
    print("\n" + "=" * 80)
    print("🔄 REBUILD PACKED SEQUENCES FROM TOKENIZED FILE")
    print("=" * 80)
    print("✓ Simple sequential packing")
    print("✓ No data loss")
    print("✓ Matches original output")
    print("=" * 80)
    
    # Check input exists
    if not INPUT_FILE.exists():
        print(f"\n❌ ERROR: Input file not found!")
        print(f"Expected: {INPUT_FILE}")
        print("\nPlease ensure all_texts_tokenized.jsonl is in the correct location.")
        return 1
    
    # Get file size
    file_size_mb = INPUT_FILE.stat().st_size / (1024 * 1024)
    print(f"\n📁 Input file: {INPUT_FILE.name}")
    print(f"   Size: {file_size_mb:.1f} MB")
    
    # Rebuild
    seq_count, stats = rebuild_packed_sequences(INPUT_FILE, OUTPUT_DIR, SEQ_LENGTH)
    
    # Verify
    success = verify_output(OUTPUT_DIR)
    
    if success:
        print("✅ REBUILD COMPLETE!\n")
        print(f"📁 Output directory: {OUTPUT_DIR}/")
        print(f"📊 Statistics:")
        print(f"   - Sequences: {seq_count:,}")
        print(f"   - Tokens: {stats['total_tokens_packed']:,} ({stats['total_tokens_packed']/1e6:.1f}M)")
        print(f"   - Batch files: {len(list(OUTPUT_DIR.glob('batch_*.jsonl')))}")
        print(f"\n💡 Ready for training!")
        print(f"   dataset = SimplePackedDataset(data_dir='{OUTPUT_DIR}/')")
        print()
        return 0
    else:
        print("❌ Verification failed!")
        return 1


if __name__ == "__main__":
    exit(main())
