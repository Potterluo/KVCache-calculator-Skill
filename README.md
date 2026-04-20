# KV Cache Calculator Skill

A Claude Code skill for calculating KV Cache memory requirements for Large Language Model (LLM) inference deployment.

## Features

- **Calculate KV Cache size** from model configuration
- **Reverse-calculate max tokens** from GPU memory budget
- **Detect model architecture type** (MLA/GQA/Hybrid-Sliding/Hybrid/MHA/MQA)
- **Fetch model configs** from HuggingFace/ModelScope when not in presets
- **Support 37 preset models** from DeepSeek, Qwen, GLM, Llama, Kimi, MiniMax, Mistral, Yi, Baichuan, InternLM, Phi, Gemma

## Supported Architectures

| Architecture | Description | KV Cache Efficiency |
|-------------|-------------|---------------------|
| **MLA** | Multi-head Latent Attention (DeepSeek-V3, GLM-5) | ~90% reduction |
| **Hybrid-Sliding** | Sliding + Full Attention (Gemma-4) | Variable with tokens |
| **Hybrid** | Linear + Full Attention (Qwen3.5) | Efficient for long context |
| **GQA** | Grouped-Query Attention (Qwen3, Llama-3.1) | 4-12x compression |
| **MHA** | Multi-Head Attention (Baichuan2) | No compression |
| **MQA** | Multi-Query Attention | Maximum compression |

## Installation

Copy this skill to your Claude Code skills directory:

```bash
# The skill should be placed at:
# ~/.claude/skills/kvcache-calculator/

# Or use the files directly:
python scripts/kvcalc.py --model "DeepSeek-V3" --tokens 4096
```

## Usage

### Python Script (Recommended)

```bash
# Calculate KV Cache for a model
python scripts/kvcalc.py --model "DeepSeek-V3" --tokens 4096

# Use model alias
python scripts/kvcalc.py --model "ds-v3" --tokens 8192

# With batch size and tensor parallelism
python scripts/kvcalc.py --model "Qwen3-32B" --tokens 4096 --batch 4 --tp 4

# Calculate max tokens from GPU memory
python scripts/kvcalc.py --model "llama-3.1-70b" --gpu-memory 80

# JSON output
python scripts/kvcalc.py --model "Gemma-4-31B-it" --tokens 4096 --json
```

### Bash Script (Linux/Mac)

```bash
bash scripts/kvcalc.sh --model "DeepSeek-V3" --tokens 4096
```

### PowerShell Script (Windows)

```powershell
.\scripts\kvcalc.ps1 -Model "DeepSeek-V3" -Tokens 4096
```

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

## Model Aliases

Common aliases are supported for convenience:

- `ds-v3` → `deepseek-ai/DeepSeek-V3`
- `qwen3-32b` → `Qwen/Qwen3-32B`
- `llama-3.1-70b` → `meta-llama/Llama-3.1-70B-Instruct`
- `gemma4` → `google/gemma-4-31B-it`
- `mistral-7b` → `mistralai/Mistral-7B-v0.3`
- `yi-34b` → `01-ai/Yi-1.5-34B`

## Output Example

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

## Directory Structure

```
kvcache-calculator/
├── SKILL.md                    # Skill definition
├── scripts/
│   ├── kvcalc.py              # Python calculator (recommended)
│   ├── kvcalc.sh              # Bash calculator
│   └── kvcalc.ps1             # PowerShell calculator
└── references/
    ├── model-configs.json     # 37 preset model configurations
    └── architecture-guide.md  # Architecture type documentation
```

## License

MIT License

## Contributing

To add new model configurations:
1. Fetch config from HuggingFace/ModelScope
2. Add to `references/model-configs.json`
3. Include verification metadata (`_verified`, `_verified_date`, `_verified_url`)
4. Test with the script

## Version History

- **v1.1.0** (2026-04-20): Added Mistral, Yi, Baichuan, InternLM, Phi, Gemma-4 models; Hybrid-Sliding architecture support
- **v1.0.0** (2026-04-20): Initial release with 27 preset models