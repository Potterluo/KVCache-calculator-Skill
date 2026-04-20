#!/bin/bash
# KV Cache Calculator - Bash Implementation
# Calculate KV Cache memory requirements for LLM inference.
#
# Usage:
#   ./kvcalc.sh --model "deepseek-ai/DeepSeek-V3" --tokens 4096 --dtype float16
#   ./kvcalc.sh --model "ds-v3" --tokens 8192 --batch 2 --tp 4
#   ./kvcalc.sh --model "https://huggingface.co/Qwen/Qwen3-32B" --tokens 4096
#
# Requirements: jq (JSON processor), curl, bc (calculator)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIGS_FILE="${SCRIPT_DIR}/../references/model-configs.json"

# Default values
TOKENS=4096
BATCH=1
TP=1
DTYPE="float16"
GPU_MEM=""
JSON_OUTPUT=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2 ;;
        --tokens) TOKENS="$2"; shift 2 ;;
        --batch) BATCH="$2"; shift 2 ;;
        --tp) TP="$2"; shift 2 ;;
        --dtype) DTYPE="$2"; shift 2 ;;
        --gpu-memory) GPU_MEM="$2"; shift 2 ;;
        --json) JSON_OUTPUT=true; shift ;;
        --help)
            echo "KV Cache Calculator - Bash Implementation"
            echo ""
            echo "Usage: $0 --model MODEL [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL       Model name, URL, or alias (required)"
            echo "  --tokens N          Number of tokens (default: 4096)"
            echo "  --batch N           Batch size (default: 1)"
            echo "  --tp N              Tensor parallelism (default: 1)"
            echo "  --dtype TYPE        Data type: float32|float16|bfloat16|int8 (default: float16)"
            echo "  --gpu-memory GB     GPU memory for max tokens calculation"
            echo "  --json              Output in JSON format"
            echo "  --help              Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 --model 'DeepSeek-V3' --tokens 4096"
            echo "  $0 --model 'ds-v3' --tokens 8192 --batch 2 --tp 4"
            echo "  $0 --model 'llama-3.1-70b' --gpu-memory 80 --json"
            exit 0
            ;;
        *) echo "Unknown option: $1"; echo "Use --help for usage information"; exit 1 ;;
    esac
done

# Check required tools
if ! command -v jq &> /dev/null; then
    echo "Error: jq is required for this script"
    echo "Install: apt-get install jq (Linux) or brew install jq (Mac)"
    exit 1
fi

if ! command -v curl &> /dev/null; then
    echo "Error: curl is required for this script"
    exit 1
fi

if ! command -v bc &> /dev/null; then
    echo "Error: bc is required for this script"
    echo "Install: apt-get install bc (Linux) or brew install bc (Mac)"
    exit 1
fi

# Check if model is provided
if [[ -z "$MODEL" ]]; then
    echo "Error: --model is required"
    echo "Use --help for usage information"
    exit 1
fi

# Get dtype size
dtype_size() {
    case "$1" in
        float32) echo 4 ;;
        float16|bfloat16) echo 2 ;;
        int8) echo 1 ;;
        int4) echo 0.5 ;;
        *) echo 2 ;;
    esac
}

DTYPE_SIZE=$(dtype_size "$DTYPE")

# Normalize model name
normalize_model() {
    local name="$1"

    # Handle URLs
    if [[ "$name" =~ ^https?:// ]]; then
        if [[ "$name" =~ huggingface\.co ]]; then
            # Extract org/model from HF URL
            name=$(echo "$name" | sed -E 's|https://huggingface\.co/||' | sed -E 's|/(tree|blob|raw|files)/.*||')
        elif [[ "$name" =~ modelscope\.cn ]]; then
            # Extract org/model from ModelScope URL
            name=$(echo "$name" | sed -E 's|https://www\.modelscope\.cn/models/||' | sed -E 's|/(files|tree).*||')
        fi
    fi

    # Check aliases
    local name_lower=$(echo "$name" | tr '[:upper:]' '[:lower:]' | tr '-' '' | tr ' ' '' | tr '_' '')

    # Common aliases
    case "$name_lower" in
        deepseekv3|deepseekv3|dsv3|*deepseek*v3*) echo "deepseek-ai/DeepSeek-V3"; return ;;
        deepseekr1|dsr1|*deepseek*r1*) echo "deepseek-ai/DeepSeek-R1"; return ;;
        qwen3.32b|qwen32b|*qwen3*32b*) echo "Qwen/Qwen3-32B"; return ;;
        qwen3.14b|*qwen3*14b*) echo "Qwen/Qwen3-14B"; return ;;
        glm4|glm-4) echo "zai-org/GLM-4.5"; return ;;
        glm5|glm-5) echo "zai-org/GLM-5"; return ;;
        llama3.1|*llama*3.1*70b*) echo "meta-llama/Llama-3.1-70B-Instruct"; return ;;
        kimik2|kimi-k2) echo "moonshot/Kimi-K2"; return ;;
    esac

    # If not in alias list, return original or infer organization
    if [[ "$name" != *"/"* ]]; then
        # Try to infer organization
        case "$name_lower" in
            *deepseek*) echo "deepseek-ai/$name"; return ;;
            *qwen*) echo "Qwen/$name"; return ;;
            *glm*) echo "zai-org/$name"; return ;;
            *llama*) echo "meta-llama/$name"; return ;;
            *kimi*) echo "moonshot/$name"; return ;;
            *minimax*) echo "minimax/$name"; return ;;
        esac
    fi

    echo "$name"
}

MODEL_NAME=$(normalize_model "$MODEL")

# Load preset configs
CONFIG="null"
if [[ -f "$CONFIGS_FILE" ]]; then
    CONFIG=$(jq -r --arg model "$MODEL_NAME" '.models[$model]' "$CONFIGS_FILE" 2>/dev/null)
fi

# If not found in presets, fetch from online
if [[ "$CONFIG" == "null" || -z "$CONFIG" || "$CONFIG" == "" ]]; then
    echo "Model '$MODEL_NAME' not found in presets. Fetching from HuggingFace..."
    SOURCE="huggingface"

    HF_URL="https://huggingface.co/${MODEL_NAME}/raw/main/config.json"

    # Try direct fetch
    CONFIG=$(curl -sf "$HF_URL" 2>/dev/null) || true

    # Try CORS proxy if direct failed
    if [[ -z "$CONFIG" || "$CONFIG" =~ "404" ]]; then
        CONFIG=$(curl -sf "https://corsproxy.io/?$(jq -rn --arg url "$HF_URL" '$url|@uri')" 2>/dev/null) || true
    fi

    # Try ModelScope if all failed
    if [[ -z "$CONFIG" || "$CONFIG" =~ "404" ]]; then
        echo "Trying ModelScope..."
        SOURCE="modelscope"
        MS_URL="https://modelscope.cn/api/v1/models/${MODEL_NAME}/repo?Revision=master&FilePath=config.json"
        CONFIG=$(curl -sf "$MS_URL" 2>/dev/null) || true

        # Handle ModelScope response format
        if [[ -n "$CONFIG" && "$CONFIG" != "null" ]]; then
            # ModelScope returns {Data: {Content: base64}}
            local content=$(echo "$CONFIG" | jq -r '.Data.Content // empty' 2>/dev/null)
            if [[ -n "$content" ]]; then
                # Try to decode base64
                CONFIG=$(echo "$content" | base64 -d 2>/dev/null) || CONFIG="$content"
            fi
        fi
    fi

    if [[ -z "$CONFIG" || "$CONFIG" == "null" || "$CONFIG" =~ "404" ]]; then
        echo "Error: Could not fetch model configuration for '$MODEL_NAME'"
        echo "Please check the model name or provide a valid HuggingFace/ModelScope URL."
        exit 1
    fi
else
    SOURCE="preset"
fi

# Extract config values
HIDDEN_SIZE=$(echo "$CONFIG" | jq -r '.hidden_size // 0')
ATTN_HEADS=$(echo "$CONFIG" | jq -r '.num_attention_heads // 0')
LAYERS=$(echo "$CONFIG" | jq -r '.num_hidden_layers // 0')
KV_HEADS=$(echo "$CONFIG" | jq -r '.num_key_value_heads // .num_attention_heads // 0')
KV_LORA_RANK=$(echo "$CONFIG" | jq -r '.kv_lora_rank // null')
QK_ROPE_DIM=$(echo "$CONFIG" | jq -r '.qk_rope_head_dim // null')
HEAD_DIM=$(echo "$CONFIG" | jq -r '.head_dim // null')
IS_HYBRID=$(echo "$CONFIG" | jq -r '.is_hybrid // false')
VERIFIED=$(echo "$CONFIG" | jq -r '._verified // false')

# Validate required fields
if [[ "$HIDDEN_SIZE" == "0" || "$ATTN_HEADS" == "0" || "$LAYERS" == "0" ]]; then
    echo "Error: Configuration is incomplete. Required fields: hidden_size, num_attention_heads, num_hidden_layers"
    exit 1
fi

# Detect architecture and calculate
ARCH="Standard"
ELEMENTS=0
FORMULA=""
CONFIDENCE="low"

if [[ "$KV_LORA_RANK" != "null" && "$QK_ROPE_DIM" != "null" ]]; then
    ARCH="MLA"
    CONFIDENCE="high"
    ELEMENTS=$(echo "$LAYERS * $TOKENS * $BATCH * ($KV_LORA_RANK + $QK_ROPE_DIM) / $TP" | bc)
    FORMULA="$LAYERS × $TOKENS × $BATCH × ($KV_LORA_RANK + $QK_ROPE_DIM) ÷ $TP × $DTYPE_SIZE bytes"
elif [[ "$IS_HYBRID" == "true" ]]; then
    ARCH="Hybrid"
    CONFIDENCE="medium"
    # Estimate full attention layers (typically 1/3)
    ATTN_LAYERS=$(echo "$CONFIG" | jq -r '.attention_layer_count // int($LAYERS * 0.33)')
    if [[ "$HEAD_DIM" != "null" ]]; then
        HD="$HEAD_DIM"
    else
        HD=$(echo "$HIDDEN_SIZE / $ATTN_HEADS" | bc)
    fi
    ELEMENTS=$(echo "2 * $ATTN_LAYERS * $TOKENS * $BATCH * $KV_HEADS * $HD / $TP" | bc)
    FORMULA="2 × $ATTN_LAYERS × $TOKENS × $BATCH × $KV_HEADS × $HD ÷ $TP × $DTYPE_SIZE bytes"
elif [[ "$HEAD_DIM" != "null" ]]; then
    if [[ "$KV_HEADS" -lt "$ATTN_HEADS" ]]; then
        ARCH="GQA"
        CONFIDENCE="high"
    elif [[ "$KV_HEADS" -eq 1 ]]; then
        ARCH="MQA"
        CONFIDENCE="medium"
    fi
    ELEMENTS=$(echo "2 * $LAYERS * $TOKENS * $BATCH * $KV_HEADS * $HEAD_DIM / $TP" | bc)
    FORMULA="2 × $LAYERS × $TOKENS × $BATCH × $KV_HEADS × $HEAD_DIM ÷ $TP × $DTYPE_SIZE bytes"
else
    if [[ "$KV_HEADS" -eq "$ATTN_HEADS" ]]; then
        ARCH="MHA"
        CONFIDENCE="medium"
    elif [[ "$KV_HEADS" -eq 1 ]]; then
        ARCH="MQA"
        CONFIDENCE="medium"
    else
        ARCH="GQA"
        CONFIDENCE="medium"
    fi
    ELEMENTS=$(echo "2 * $LAYERS * $TOKENS * $BATCH * $HIDDEN_SIZE * ($KV_HEADS / $ATTN_HEADS) / $TP" | bc)
    FORMULA="2 × $LAYERS × $TOKENS × $BATCH × $HIDDEN_SIZE × ($KV_HEADS/$ATTN_HEADS) ÷ $TP × $DTYPE_SIZE bytes"
fi

# Calculate result
TOTAL_BYTES=$(echo "$ELEMENTS * $DTYPE_SIZE" | bc)
KV_CACHE_GB=$(echo "scale=4; $TOTAL_BYTES / 1073741824" | bc)
KV_CACHE_MB=$(echo "scale=2; $KV_CACHE_GB * 1024" | bc)

# Output
if [[ "$JSON_OUTPUT" == true ]]; then
    # Build JSON output
    jq -n \
        --arg model "$MODEL_NAME" \
        --arg source "$SOURCE" \
        --arg arch "$ARCH" \
        --arg conf "$CONFIDENCE" \
        --argjson tokens "$TOKENS" \
        --argjson batch "$BATCH" \
        --argjson tp "$TP" \
        --arg dtype "$DTYPE" \
        --argjson dtype_size "$DTYPE_SIZE" \
        --argjson kv_gb "$KV_CACHE_GB" \
        --argjson kv_mb "$KV_CACHE_MB" \
        --arg formula "$FORMULA" \
        --argjson verified "$VERIFIED" \
        '{
            success: true,
            model: {name: $model, source: $source, verified: $verified},
            architecture: {type: $arch, confidence: $conf},
            calculation: {tokens: $tokens, batch_size: $batch, tensor_parallelism: $tp, dtype: $dtype, dtype_size: $dtype_size},
            result: {kv_cache_gb: $kv_gb, kv_cache_mb: $kv_mb, formula: $formula}
        }'

    # Add max tokens if GPU memory provided
    if [[ -n "$GPU_MEM" ]]; then
        PER_TOKEN=$(echo "$ELEMENTS / $TOKENS" | bc)
        MAX_TOKENS=$(echo "scale=0; $GPU_MEM * 1073741824 / ($PER_TOKEN * $DTYPE_SIZE)" | bc)
        echo "\"max_tokens\": $MAX_TOKENS"
    fi
else
    # Human-readable output
    echo "============================================================"
    echo "KV Cache Calculation Result"
    echo "============================================================"
    echo ""
    echo "Model Information:"
    echo "  Name: $MODEL_NAME"
    echo "  Architecture: $ARCH ($CONFIDENCE confidence)"
    echo "  Source: $SOURCE"
    if [[ "$VERIFIED" == "true" ]]; then
        echo "  Verified: Yes"
    fi
    echo ""
    echo "Configuration Parameters:"
    echo "  Hidden Size: $HIDDEN_SIZE"
    echo "  Attention Heads: $ATTN_HEADS"
    echo "  Hidden Layers: $LAYERS"
    echo "  KV Heads: $KV_HEADS"

    if [[ "$ARCH" == "MLA" ]]; then
        echo "  KV LoRA Rank: $KV_LORA_RANK"
        echo "  QK RoPE Head Dim: $QK_ROPE_DIM"
    elif [[ "$ARCH" == "GQA" || "$ARCH" == "MQA" ]]; then
        if [[ "$HEAD_DIM" != "null" ]]; then
            echo "  Head Dim: $HEAD_DIM"
        fi
    fi

    echo ""
    echo "Calculation Inputs:"
    echo "  Tokens: $TOKENS"
    echo "  Batch Size: $BATCH"
    echo "  Tensor Parallelism: $TP"
    echo "  Data Type: $DTYPE ($DTYPE_SIZE bytes)"
    echo ""
    echo "Results:"
    echo "  KV Cache Size: $KV_CACHE_GB GB ($KV_CACHE_MB MB)"
    echo "  Formula: $FORMULA"

    if [[ "$ARCH" == "Hybrid" ]]; then
        echo "  ⚠ Warning: Hybrid architecture - result is an estimate"
    fi

    if [[ -n "$GPU_MEM" ]]; then
        PER_TOKEN=$(echo "$ELEMENTS / $TOKENS" | bc)
        MAX_TOKENS=$(echo "scale=0; $GPU_MEM * 1073741824 / ($PER_TOKEN * $DTYPE_SIZE)" | bc)
        echo ""
        echo "Max Tokens Calculation:"
        echo "  GPU Memory: $GPU_MEM GB"
        echo "  Max Tokens: $MAX_TOKENS"
    fi

    echo ""
    echo "============================================================"
fi