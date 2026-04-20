---
name: kvcache-calculator
description: Calculate KV Cache memory requirements for LLM inference. Supports MLA, GQA, Hybrid, and Standard architectures. TRIGGER when: user asks about KV cache size, GPU memory planning, max tokens, or mentions DeepSeek/Qwen/GLM/Llama/Kimi/MiniMax models' inference memory. Use when planning LLM deployment, optimizing inference parameters, or comparing model memory requirements.
---

# KV Cache Calculator Skill

Calculate KV Cache memory requirements for Large Language Model (LLM) inference deployment.

## Core Capabilities

1. **Calculate KV Cache size** from model configuration
2. **Reverse-calculate max tokens** from GPU memory budget
3. **Detect model architecture type** (MLA/GQA/Hybrid/MHA/MQA/Standard)
4. **Fetch model configs** from HuggingFace/ModelScope when not in presets
5. **Support 27+ preset models** from DeepSeek, Qwen, GLM, Llama, Kimi, MiniMax

## Quick Usage

```bash
# Using Python script (recommended)
python ~/.claude/skills/kvcache-calculator/scripts/kvcalc.py --model "DeepSeek-V3" --tokens 4096

# Using alias
python ~/.claude/skills/kvcache-calculator/scripts/kvcalc.py --model "ds-v3" --tokens 8192

# Calculate max tokens for given GPU memory
python ~/.claude/skills/kvcache-calculator/scripts/kvcalc.py --model "llama-3.1-70b" --gpu-memory 80

# JSON output
python ~/.claude/skills/kvcache-calculator/scripts/kvcalc.py --model "Qwen3-32B" --tokens 4096 --json
```

## Decision Tree

### When User Provides Model Name

1. **Normalize model name** (handle aliases, URLs, variations)
2. **Check local presets first** (~/.claude/skills/kvcache-calculator/references/model-configs.json)
3. **If not found**, fetch from HuggingFace → ModelScope fallback
4. **Detect architecture type** from config parameters
5. **Calculate KV Cache** using appropriate formula
6. **Format and return results**

### When User Provides Model URL

1. Parse URL to extract platform (HF/MS) and model identifier
2. Try direct API fetch
3. Fall back to CORS proxy if needed
4. Transform config to standard format
5. Proceed with calculation

### When User Provides GPU Memory

1. Calculate KV Cache per token
2. Compute max tokens that fit in GPU memory
3. Return both KV Cache estimate and max tokens

## Model Name Normalization

### Aliases Supported

| Alias | Standard Name |
|-------|---------------|
| `ds-v3`, `deepseekv3`, `dsv3` | `deepseek-ai/DeepSeek-V3` |
| `ds-r1`, `deepseekr1` | `deepseek-ai/DeepSeek-R1` |
| `qwen3-32b`, `qwen32b` | `Qwen/Qwen3-32B` |
| `glm4`, `glm-4` | `zai-org/GLM-4.5` |
| `llama-3.1-70b`, `llama3.1` | `meta-llama/Llama-3.1-70B-Instruct` |
| `kimi-k2`, `kimik2` | `moonshot/Kimi-K2` |
| `mistral-7b`, `mistral7b` | `mistralai/Mistral-7B-v0.3` |
| `mistral-small`, `mistral24b` | `mistralai/Mistral-Small-24B-Instruct-2501` |
| `yi-34b`, `yi34b` | `01-ai/Yi-1.5-34B` |
| `yi-9b`, `yi9b` | `01-ai/Yi-1.5-9B` |
| `baichuan2`, `baichuan13b` | `baichuan-inc/Baichuan2-13B-Chat` |
| `internlm2`, `internlm20b` | `internlm/internlm2_5-20b` |
| `phi-4`, `phi4` | `microsoft/Phi-4` |
| `gemma4`, `gemma-4`, `gemma4-31b` | `google/gemma-4-31B-it` |
| `gemma4-e4b`, `gemma-4-e4b` | `google/gemma-4-E4B-it` |

### URL Formats

- **HuggingFace**: `https://huggingface.co/org/model` → extracts `org/model`
- **ModelScope**: `https://modelscope.cn/models/org/model` → extracts `org/model`

### Organization Inference

If model name doesn't include `/`, infer organization from keywords:
- `deepseek` → `deepseek-ai/`
- `qwen` → `Qwen/`
- `glm` → `zai-org/`
- `llama` → `meta-llama/`
- `kimi` → `moonshot/`

## Architecture Detection

Detection priority (in order):

1. **MLA** — has `kv_lora_rank` + `qk_rope_head_dim`
   - No factor 2 (K and V compressed together)
   - Examples: DeepSeek-V3, DeepSeek-R1, GLM-4.7-Flash, GLM-5, Kimi-K2

2. **Hybrid-Sliding** — has `layer_types` with `sliding_attention`
   - Mix of Sliding Attention (limited window) and Full Attention layers
   - KV Cache varies with token count (sliding layers capped at window size)
   - Examples: Gemma-4 series

3. **Hybrid** — has `is_hybrid`, `layer_types`, or `hybrid_layer_pattern`
   - Mix of Linear Attention (minimal KV) and Full Attention
   - Result is estimate based on full attention layer proportion
   - Examples: Qwen3.5 series

4. **GQA** — has `head_dim` + `kv_heads < attn_heads`
   - Factor 2 (separate K and V)
   - Examples: Qwen3, Llama-3.1, GLM-4.5, MiniMax-M2, Mistral, Yi, InternLM, Phi-4

5. **MQA** — `kv_heads = 1`
   - Factor 2, extreme compression
   - All query heads share single KV head

6. **MHA** — `kv_heads = attn_heads`
   - Factor 2, no compression
   - Traditional multi-head attention
   - Examples: Qwen-7B, Baichuan2-13B

## Calculation Formulas

| Architecture | Formula | Factor |
|-------------|---------|--------|
| **MLA** | `L × T × B × (kv_lora_rank + qk_rope_head_dim) ÷ TP × dtype` | **No factor 2** |
| **Hybrid-Sliding** | `Sliding: 2 × sliding_layers × min(T, window) × kv_heads × head_dim`<br>`Full: 2 × full_layers × T × global_kv_heads × global_head_dim` | Factor 2, split calculation |
| **GQA/MQA** | `2 × L × T × B × kv_heads × head_dim ÷ TP × dtype` | Factor 2 |
| **Hybrid** | `2 × attn_layers × T × B × kv_heads × head_dim ÷ TP × dtype` | Factor 2 |
| **MHA** | `2 × L × T × B × hidden_size × (kv_heads/attn_heads) ÷ TP × dtype` | Factor 2 |

Where:
- **L** = num_hidden_layers
- **T** = tokens
- **B** = batch_size
- **TP** = tensor_parallelism
- **dtype** = bytes per element (float16=2, bfloat16=2, float32=4, int8=1)

## Preset Models (37)

| Series | Models | Architecture |
|--------|--------|--------------|
| **DeepSeek** | V3, R1, V3.1-Terminus, V3.2 | MLA |
| **Qwen3** | 32B, 235B-A22B, Coder-480B-A35B, 14B | GQA |
| **Qwen3.5** | 397B-A17B, 122B-A10B, 35B-A3B, 27B | Hybrid |
| **Qwen2.5/Qwen** | 7B-Instruct, Qwen-7B | GQA/MHA |
| **GLM** | 4.5, 4.5-Air, 4.7, 4.7-Flash, 5, 5.1 | GQA/MLA |
| **Llama** | 3.1-70B, 3.1-405B | GQA |
| **Kimi** | K2, K2.5 | MLA |
| **MiniMax** | M2, M2.1, M2.5 | GQA |
| **Mistral** | 7B-v0.3, Small-24B | GQA |
| **Yi** | 1.5-34B, 1.5-9B | GQA |
| **Baichuan** | Baichuan2-13B-Chat | MHA |
| **InternLM** | InternLM2.5-20B | GQA |
| **Phi** | Phi-4 | GQA |
| **Gemma** | Gemma-4-31B-it, Gemma-4-E4B-it | Hybrid-Sliding |

## Calculation Scripts

### Python (Recommended)

```bash
python scripts/kvcalc.py --model MODEL --tokens N [--batch N] [--tp N] [--dtype TYPE] [--gpu-memory GB] [--json]
```

### Bash (Linux/Mac)

```bash
bash scripts/kvcalc.sh --model MODEL --tokens N [--batch N] [--tp N] [--dtype TYPE] [--gpu-memory GB] [--json]
```

**Requirements**: `jq`, `curl`, `bc`

### PowerShell (Windows)

```powershell
.\scripts\kvcalc.ps1 -Model MODEL -Tokens N [-Batch N] [-TP N] [-Dtype TYPE] [-GpuMemory GB] [-Json]
```

## Output Format

### Standard Output

``============================================================
KV Cache Calculation Result
============================================================

Model Information:
  Name: deepseek-ai/DeepSeek-V3
  Architecture: MLA (high confidence)
  Source: preset
  Verified: Yes (2026-04-20)

Configuration Parameters:
  Hidden Size: 7168
  Attention Heads: 128
  Hidden Layers: 61
  KV Heads: 128
  KV LoRA Rank: 512
  QK RoPE Head Dim: 64

Calculation Inputs:
  Tokens: 4096
  Batch Size: 1
  Tensor Parallelism: 1
  Data Type: float16 (2 bytes)

Results:
  KV Cache Size: 0.3844 GB (395.42 MB)
  Formula: 61 × 4096 × 1 × (512 + 64) ÷ 1 × 2 bytes

============================================================```

### JSON Output

```json
{
  "success": true,
  "model": {
    "name": "deepseek-ai/DeepSeek-V3",
    "source": "preset",
    "verified": true
  },
  "architecture": {
    "type": "MLA",
    "confidence": "high",
    "description": "Multi-head Latent Attention - K/V compressed into latent space"
  },
  "result": {
    "kv_cache_gb": 0.3844,
    "kv_cache_mb": 395.42,
    "formula": "61 × 4096 × 1 × (512 + 64) ÷ 1 × 2 bytes"
  }
}
```

## Online Fetch Fallback

When model not in presets:

1. **HuggingFace direct**: `https://huggingface.co/{model}/raw/main/config.json`
2. **CORS proxy**: `https://corsproxy.io/?...`
3. **ModelScope direct**: `https://modelscope.cn/api/v1/models/{model}/repo`
4. **ModelScope CORS proxy**

## Reference Files

- `references/model-configs.json` — 27 preset model configurations with verification metadata
- `references/architecture-guide.md` — Detailed architecture type descriptions and formulas

## Example Usage in Conversation

**User**: "How much KV cache does DeepSeek-V3 need for 4096 tokens?"

**Agent**: Uses skill → Returns:
```
Model: deepseek-ai/DeepSeek-V3
Architecture: MLA
KV Cache: 0.3844 GB (4096 tokens, float16)
```

**User**: "What's the KV cache for Qwen3-32B with 8K tokens and TP=4?"

**Agent**: Uses skill → Calculates with provided parameters

**User**: "How many tokens can fit in 80GB GPU for Llama-3.1-70B?"

**Agent**: Uses skill with `--gpu-memory 80` → Returns max tokens calculation

## Safety Notes

- **Never fabricate model configurations** — all configs must be verified from HF/MS
- **Hybrid architecture results are estimates** — display warning
- **Validate required fields** before calculation (hidden_size, num_attention_heads, num_hidden_layers)
- **Prefer preset configs** for speed and reliability