# LLM Architecture Types Guide

This document describes the four major attention architecture types used in modern Large Language Models (LLMs) and their impact on KV Cache memory requirements.

## Overview

KV Cache (Key-Value Cache) is a memory optimization technique used during LLM inference. Different attention architectures have different KV Cache requirements, which significantly impact GPU memory usage and deployment costs.

---

## 1. MLA (Multi-head Latent Attention)

### Description

MLA compresses Key and Value vectors into a shared latent space using LoRA-style compression. This dramatically reduces KV Cache size by eliminating redundancy between K and V.

### Key Parameters

- `kv_lora_rank` — Compressed latent dimension (typically 512)
- `qk_rope_head_dim` — RoPE positional encoding dimension (typically 64)

### Formula

```
KV Cache = L × T × B × (kv_lora_rank + qk_rope_head_dim) ÷ TP × dtype_size
```

**No factor 2** — K and V are compressed together, not stored separately.

### Example: DeepSeek-V3

```
Parameters:
  L = 61, kv_lora_rank = 512, qk_rope_head_dim = 64
  T = 4096, B = 1, TP = 1, dtype = float16 (2 bytes)

KV Cache = 61 × 4096 × 1 × (512 + 64) ÷ 1 × 2
         = 61 × 4096 × 576 × 2
         = 286,937,152 bytes ≈ 0.27 GB
```

### Models Using MLA

| Model | kv_lora_rank | qk_rope_head_dim | Layers |
|-------|--------------|------------------|--------|
| DeepSeek-V3 | 512 | 64 | 61 |
| DeepSeek-R1 | 512 | 64 | 61 |
| GLM-4.7-Flash | 512 | 64 | 47 |
| GLM-5 | 512 | 64 | 78 |
| Kimi-K2 | 512 | 64 | 61 |

### Advantages

- **~90% KV Cache reduction** compared to MHA
- **Higher compute complexity** (latent space projection)
- **Better quality retention** than GQA/MQA

---

## 2. GQA (Grouped-Query Attention)

### Description

GQA groups multiple query heads to share a single set of Key-Value heads. This provides a balance between compression efficiency and model quality.

### Key Parameters

- `num_key_value_heads` — Number of KV head groups
- `head_dim` — Dimension per attention head (typically 128-256)
- `num_attention_heads` — Total number of query heads

### Compression Ratio

```
Compression Ratio = kv_heads / attn_heads

Example: Qwen3-32B has 8 KV heads for 64 attention heads
Compression Ratio = 8 / 64 = 1/8 (8x reduction)
```

### Formula

```
KV Cache = 2 × L × T × B × kv_heads × head_dim ÷ TP × dtype_size
```

**Factor 2** — K and V are stored separately.

### Example: Qwen3-32B

```
Parameters:
  L = 64, kv_heads = 8, head_dim = 128
  T = 4096, B = 1, TP = 1, dtype = float16 (2 bytes)

KV Cache = 2 × 64 × 4096 × 1 × 8 × 128 ÷ 1 × 2
         = 2 × 64 × 4096 × 1024 × 2
         = 1,073,741,824 bytes ≈ 1.0 GB
```

### Models Using GQA

| Model | attn_heads | kv_heads | head_dim | Compression |
|-------|------------|----------|----------|-------------|
| Qwen3-32B | 64 | 8 | 128 | 8x |
| Llama-3.1-70B | 64 | 8 | 128 | 8x |
| GLM-4.5 | 96 | 8 | 128 | 12x |
| MiniMax-M2 | 48 | 8 | 128 | 6x |

### Advantages

- **Good compression** (typically 4-12x)
- **Minimal quality loss**
- **Simple implementation**
- **Standard compute complexity**

---

## 3. MQA (Multi-Query Attention)

### Description

MQA is an extreme form of GQA where all query heads share a single KV head. This provides maximum KV Cache compression.

### Key Parameters

- `num_key_value_heads = 1`
- `head_dim` — Dimension per attention head

### Formula

```
KV Cache = 2 × L × T × B × 1 × head_dim ÷ TP × dtype_size
```

### Compression Ratio

```
Compression Ratio = 1 / num_attention_heads

Example: A model with 64 attention heads using MQA
Compression Ratio = 1 / 64 (64x reduction)
```

### Advantages

- **Maximum KV Cache compression**
- **Faster inference** (less memory bandwidth)
- **Trade-off**: Some quality degradation

### Models

MQA is less common in recent models. GQA is preferred for better quality retention.

---

## 4. Hybrid Architecture

### Description

Hybrid architectures combine Linear Attention (minimal KV Cache) with Full Attention layers. This provides a balance between long-context capability and memory efficiency.

### Key Parameters

- `is_hybrid = true`
- `layer_types` — Array specifying layer types
- `attention_layer_count` — Number of full attention layers

### Formula

```
KV Cache = 2 × attn_layers × T × B × kv_heads × head_dim ÷ TP × dtype_size
```

**Estimate only** — Actual depends on layer type distribution.

### Example: Qwen3.5-397B-A17B

```
Parameters:
  L = 60, kv_heads = 2, head_dim = 256
  attn_layers ≈ 20 (estimated ~1/3 of total)
  T = 4096, B = 1, TP = 1, dtype = float16 (2 bytes)

KV Cache ≈ 2 × 20 × 4096 × 1 × 2 × 256 ÷ 1 × 2
          = 2 × 20 × 4096 × 512 × 2
          = 167,772,160 bytes ≈ 0.16 GB (estimate)
```

### Models Using Hybrid

| Model | Total Layers | Full Attn Layers (Est.) | kv_heads |
|-------|--------------|-------------------------|----------|
| Qwen3.5-397B-A17B | 60 | ~20 | 2 |
| Qwen3.5-122B-A10B | 48 | ~16 | 2 |
| Qwen3.5-35B-A3B | 40 | ~13 | 2 |

### Advantages

- **Excellent for long contexts** (Linear Attention scales well)
- **Efficient memory usage**
- **Trade-off**: Calculation is approximate

### Warning

⚠️ **Results are estimates**. Actual KV Cache depends on:
- Exact proportion of full attention layers
- Linear attention implementation details
- Context length optimization strategies

---

## 5. MHA (Multi-Head Attention) — Standard

### Description

Traditional attention where each query head has its own Key and Value head. Maximum memory usage but highest quality.

### Key Parameters

- `num_key_value_heads = num_attention_heads`
- `hidden_size` — Total hidden dimension

### Formula

```
KV Cache = 2 × L × T × B × hidden_size ÷ TP × dtype_size
```

or equivalently:

```
KV Cache = 2 × L × T × B × attn_heads × head_dim ÷ TP × dtype_size
```

### Example: Qwen-7B (Standard MHA)

```
Parameters:
  L = 32, attn_heads = 32, kv_heads = 32
  hidden_size = 4096 (32 × 128)
  T = 4096, B = 1, TP = 1, dtype = float16 (2 bytes)

KV Cache = 2 × 32 × 4096 × 1 × 4096 ÷ 1 × 2
         = 2 × 32 × 4096 × 4096 × 2
         = 1,073,741,824 bytes ≈ 1.0 GB
```

### Advantages

- **Maximum quality**
- **No compression artifacts**
- **Simple architecture**

### Disadvantages

- **Highest memory usage**
- **Limited long-context capability**

---

## Comparison Table

| Architecture | KV Cache Factor | Compression Ratio | Quality Impact |
|-------------|-----------------|-------------------|----------------|
| **MHA** | 2 × hidden_size | None (baseline) | Highest |
| **MQA** | 2 × 1 × head_dim | 1/num_heads (max) | Some loss |
| **GQA** | 2 × kv_heads × head_dim | kv_heads/attn_heads | Minimal loss |
| **MLA** | (kv_lora_rank + qk_rope_dim) | ~90% reduction | Better than GQA |
| **Hybrid** | Depends on full layers | Variable | Good |

---

## Data Type Sizes

| Data Type | Bytes per Element | Notes |
|-----------|-------------------|-------|
| float32 | 4 | Full precision |
| float16 | 2 | Half precision |
| bfloat16 | 2 | Brain float (better numerical stability) |
| int8 | 1 | Quantized |
| int4 | 0.5 | Extreme quantization |

---

## Tensor Parallelism Impact

When using Tensor Parallelism (TP), KV Cache is distributed across GPUs:

```
Per-GPU KV Cache = Total KV Cache ÷ TP
```

Example with TP=4:
```
Total KV Cache = 1.0 GB
Per-GPU = 1.0 ÷ 4 = 0.25 GB
```

---

## Practical Recommendations

### For Deployment Planning

1. **MLA models** (DeepSeek-V3, GLM-5): Excellent for memory-constrained deployments
2. **GQA models** (Qwen3, Llama-3.1): Good balance of memory and quality
3. **Hybrid models** (Qwen3.5): Great for long-context applications

### For GPU Memory Budgeting

```
Total GPU Memory = Model Weights + KV Cache + Activations + Overhead

KV Cache Budget = GPU Memory - Model Weights - Safety Margin (10-20%)
```

### Max Tokens Calculation

```
Max Tokens = KV_Cache_Budget / (per_token_bytes × batch_size)
```

---

## Architecture Detection Algorithm

```python
def detect_architecture(config):
    # Priority 1: MLA
    if config.kv_lora_rank and config.qk_rope_head_dim:
        return 'MLA', 'high'
    
    # Priority 2: Hybrid
    if config.is_hybrid or config.layer_types:
        return 'Hybrid', 'medium'
    
    # Priority 3: GQA/MQA/MHA (requires head_dim)
    kv_heads = config.num_key_value_heads or config.num_attention_heads
    attn_heads = config.num_attention_heads
    
    if config.head_dim:
        if kv_heads < attn_heads:
            return 'GQA', 'high'
        elif kv_heads == 1:
            return 'MQA', 'medium'
        else:
            return 'MHA', 'medium'
    
    # Priority 4: Fallback
    if kv_heads == attn_heads:
        return 'MHA', 'medium'
    elif kv_heads == 1:
        return 'MQA', 'medium'
    else:
        return 'Standard', 'low'
```

---

## References

- DeepSeek-V3 Technical Report: MLA architecture explanation
- GQA Paper: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
- Llama-2/3 Technical Reports: GQA implementation details
- Qwen Technical Reports: Hybrid architecture design