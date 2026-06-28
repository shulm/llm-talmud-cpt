#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze chunk length distribution to determine optimal sequence length
for Talmudic/halakhic texts
"""

import json
import sys
import subprocess
from pathlib import Path
from collections import Counter
import statistics

def install_package(package_name):
    try:
        __import__(package_name)
        return True
    except ImportError:
        print(f"Installing {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name, "--break-system-packages"])
        return True

install_package("tqdm")
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════

INPUT_FILE = Path("/home/ec2-user/Jewish_Live/all_texts_tokenized.jsonl")

# ═══════════════════════════════════════════════════════════════


def analyze_chunk_lengths(input_file: Path):
    """
    Analyze the distribution of chunk lengths to determine optimal sequence length.
    """
    
    print(f"\n{'='*80}")
    print("📊 ANALYZING CHUNK LENGTH DISTRIBUTION")
    print('='*80)
    print("This will help determine the optimal sequence length for your texts.")
    print('='*80 + '\n')
    
    if not input_file.exists():
        print(f"❌ File not found: {input_file}")
        return
    
    lengths = []
    source_lengths = {}
    
    print("Reading chunks...")
    with input_file.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Analyzing", unit="chunk"):
            try:
                obj = json.loads(line)
                length = len(obj.get("input_ids", []))
                source = obj.get("source", "unknown")
                
                lengths.append(length)
                
                if source not in source_lengths:
                    source_lengths[source] = []
                source_lengths[source].append(length)
                
            except:
                continue
    
    # Overall statistics
    total_chunks = len(lengths)
    total_tokens = sum(lengths)
    
    print(f"\n{'='*80}")
    print("📈 OVERALL STATISTICS")
    print('='*80)
    print(f"Total chunks:        {total_chunks:,}")
    print(f"Total tokens:        {total_tokens:,} ({total_tokens/1e6:.1f}M)")
    print(f"\nLength distribution:")
    print(f"  Min:               {min(lengths):,} tokens")
    print(f"  Max:               {max(lengths):,} tokens")
    print(f"  Mean:              {statistics.mean(lengths):,.0f} tokens")
    print(f"  Median:            {statistics.median(lengths):,.0f} tokens")
    print(f"  Std dev:           {statistics.stdev(lengths):,.0f} tokens")
    
    # Percentiles
    sorted_lengths = sorted(lengths)
    p25 = sorted_lengths[len(sorted_lengths) // 4]
    p50 = sorted_lengths[len(sorted_lengths) // 2]
    p75 = sorted_lengths[3 * len(sorted_lengths) // 4]
    p90 = sorted_lengths[9 * len(sorted_lengths) // 10]
    p95 = sorted_lengths[95 * len(sorted_lengths) // 100]
    
    print(f"\nPercentiles:")
    print(f"  25th percentile:   {p25:,} tokens")
    print(f"  50th percentile:   {p50:,} tokens (median)")
    print(f"  75th percentile:   {p75:,} tokens")
    print(f"  90th percentile:   {p90:,} tokens")
    print(f"  95th percentile:   {p95:,} tokens")
    
    # Histogram
    print(f"\n📊 LENGTH HISTOGRAM:")
    bins = [0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, float('inf')]
    bin_labels = ["<256", "256-512", "512-1K", "1K-2K", "2K-4K", "4K-8K", "8K-16K", "16K-32K", ">32K"]
    
    histogram = Counter()
    for length in lengths:
        for i, bin_max in enumerate(bins[1:]):
            if length < bin_max:
                histogram[bin_labels[i]] += 1
                break
    
    for label in bin_labels:
        count = histogram[label]
        pct = count / total_chunks * 100
        bar = '█' * int(pct / 2)
        print(f"  {label:12s}: {count:6,} ({pct:5.1f}%) {bar}")
    
    # By source
    print(f"\n{'='*80}")
    print("📚 BY SOURCE")
    print('='*80)
    
    source_stats = []
    for source, source_lens in sorted(source_lengths.items(), 
                                     key=lambda x: -len(x[1])):
        stats = {
            'source': source,
            'chunks': len(source_lens),
            'tokens': sum(source_lens),
            'mean': statistics.mean(source_lens),
            'median': statistics.median(source_lens),
        }
        source_stats.append(stats)
    
    print(f"\n{'Source':<20} {'Chunks':>8} {'Avg Len':>10} {'Median':>10}")
    print('-' * 80)
    for stats in source_stats[:15]:
        print(f"{stats['source']:<20} {stats['chunks']:>8,} "
              f"{stats['mean']:>10,.0f} {stats['median']:>10,.0f}")
    
    # Recommendations
    print(f"\n{'='*80}")
    print("💡 SEQUENCE LENGTH RECOMMENDATIONS")
    print('='*80)
    
    # Calculate waste for different sequence lengths
    seq_lengths = [512, 1024, 2048, 4096]
    
    print(f"\nPadding waste analysis for different sequence lengths:")
    print(f"(Lower padding = better efficiency)")
    print()
    
    for seq_len in seq_lengths:
        # Simulate packing
        buffer = 0
        total_padding = 0
        sequences = 0
        
        for length in lengths:
            buffer += length
            while buffer >= seq_len:
                buffer -= seq_len
                sequences += 1
        
        # Final sequence padding
        if buffer > 0:
            total_padding = seq_len - buffer
            sequences += 1
        
        efficiency = (total_tokens / (sequences * seq_len)) * 100 if sequences > 0 else 0
        padding_pct = 100 - efficiency
        
        print(f"  {seq_len:4d} tokens: {sequences:6,} sequences, "
              f"{efficiency:5.1f}% efficiency, {padding_pct:5.1f}% padding")
    
    # Specific recommendation
    print(f"\n🎯 RECOMMENDATION:")
    
    if p75 < 1024:
        print(f"\n  ✅ USE 512 or 1024 tokens")
        print(f"     - 75% of your chunks are under {p75:,} tokens")
        print(f"     - Shorter sequences mean less padding waste")
        print(f"     - Better for short, modular Talmudic texts")
        print(f"     - Faster training (shorter attention)")
    elif p75 < 2048:
        print(f"\n  ✅ USE 1024 tokens")
        print(f"     - 75% of your chunks are under {p75:,} tokens")
        print(f"     - Good balance between efficiency and context")
        print(f"     - Suitable for medium-length texts")
    else:
        print(f"\n  ✅ USE 2048 tokens")
        print(f"     - Your texts are relatively long (75th percentile: {p75:,})")
        print(f"     - Longer sequences capture more context")
        print(f"     - Standard for narrative texts")
    
    print(f"\n  💡 For Talmudic texts specifically:")
    print(f"     - Start with 512-1024 for training")
    print(f"     - You can always increase later")
    print(f"     - Shorter sequences = less wasted compute")
    
    print(f"\n{'='*80}\n")
    
    return {
        'total_chunks': total_chunks,
        'total_tokens': total_tokens,
        'mean': statistics.mean(lengths),
        'median': statistics.median(lengths),
        'p75': p75,
        'p90': p90,
    }


def main():
    print("\n" + "=" * 80)
    print("🔍 CHUNK LENGTH ANALYSIS")
    print("=" * 80)
    print("Analyzing your tokenized data to determine optimal sequence length")
    print("for Talmudic/halakhic texts.")
    print("=" * 80)
    
    stats = analyze_chunk_lengths(INPUT_FILE)
    
    if stats:
        print("✅ Analysis complete!")
        print(f"\nNext steps:")
        print(f"  1. Review the recommendations above")
        print(f"  2. Use rebuild_packed_sequences.py with recommended SEQ_LENGTH")
        print(f"  3. Train with optimized sequence length for better efficiency")
        print()


if __name__ == "__main__":
    main()
