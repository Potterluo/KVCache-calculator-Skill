#!/usr/bin/env python3
"""
KV Cache Calculator - Python Implementation
Calculate KV Cache memory requirements for LLM inference.

Usage:
    python kvcalc.py --model "deepseek-ai/DeepSeek-V3" --tokens 4096 --dtype float16
    python kvcalc.py --model "ds-v3" --tokens 8192 --batch 2 --tp 4
    python kvcalc.py --model "https://huggingface.co/Qwen/Qwen3-32B" --tokens 4096
    python kvcalc.py --model "Qwen/Qwen3-32B" --gpu-memory 80 --dtype float16
"""

import argparse
import json
import sys
import math
import urllib.request
import urllib.parse
import urllib.error
import base64
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

# Data type sizes in bytes
DTYPE_SIZES = {
    'float32': 4,
    'float16': 2,
    'bfloat16': 2,
    'int8': 1,
    'int4': 0.5
}

# CORS proxy list for fallback
CORS_PROXIES = [
    'https://corsproxy.io/?',
    'https://api.allorigins.win/raw?url=',
]

# Organization hints for model name inference
ORG_HINTS = {
    'deepseek': 'deepseek-ai',
    'qwen': 'Qwen',
    'glm': 'zai-org',
    'llama': 'meta-llama',
    'kimi': 'moonshot',
    'minimax': 'minimax',
    'mistral': 'mistralai',
    'yi': '01-ai',
    'baichuan': 'baichuan-inc',
    'internlm': 'internlm',
}


def load_preset_configs() -> Dict:
    """Load preset model configurations from JSON file."""
    config_path = Path(__file__).parent.parent / 'references' / 'model-configs.json'
    if config_path.exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('models', {})
        except Exception as e:
            print(f"Warning: Failed to load preset configs: {e}")
    return {}


def load_aliases() -> Dict[str, str]:
    """Load model name aliases from JSON file."""
    config_path = Path(__file__).parent.parent / 'references' / 'model-configs.json'
    if config_path.exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('aliases', {})
        except Exception as e:
            print(f"Warning: Failed to load aliases: {e}")
    return {}


def normalize_model_name(name: str) -> str:
    """Normalize model name to standard format (org/model)."""
    # Handle URL format
    if name.startswith('http://') or name.startswith('https://'):
        try:
            parsed = urllib.parse.urlparse(name)
            path = parsed.path.strip('/')
            path_parts = [p for p in path.split('/') if p]

            # HuggingFace format
            if 'huggingface.co' in parsed.hostname:
                # Filter out non-model path segments
                model_parts = [p for p in path_parts if p not in
                               ['tree', 'blob', 'raw', 'commit', 'discussions', 'issues', 'pull', 'models', 'files']]
                if len(model_parts) >= 2:
                    return f"{model_parts[0]}/{model_parts[1]}"

            # ModelScope format
            elif 'modelscope.cn' in parsed.hostname:
                if path_parts[0] == 'models' and len(path_parts) >= 3:
                    return f"{path_parts[1]}/{path_parts[2]}"

        except Exception as e:
            print(f"Warning: Failed to parse URL: {e}")

    # Check aliases
    aliases = load_aliases()
    name_lower = name.lower().replace('-', '').replace(' ', '').replace('_', '')

    for alias, standard in aliases.items():
        alias_normalized = alias.lower().replace('-', '').replace(' ', '').replace('_', '')
        if alias_normalized == name_lower:
            return standard

    # Try to infer organization
    if '/' not in name:
        for hint, org in ORG_HINTS.items():
            if hint in name_lower:
                return f"{org}/{name}"

    return name


def detect_architecture(config: Dict) -> Tuple[str, str]:
    """
    Detect model architecture type and confidence level.

    Returns:
        (architecture_type, confidence)
        architecture_type: 'MLA', 'Hybrid', 'Hybrid-Sliding', 'GQA', 'MQA', 'MHA', or 'Standard'
        confidence: 'high', 'medium', or 'low'
    """
    # MLA: has kv_lora_rank and qk_rope_head_dim
    if config.get('kv_lora_rank') and config.get('qk_rope_head_dim'):
        return 'MLA', 'high'

    # Hybrid-Sliding: has layer_types with sliding_attention
    layer_types = config.get('layer_types', [])
    if layer_types:
        sliding_count = sum(1 for lt in layer_types if 'sliding' in lt.lower())
        full_count = sum(1 for lt in layer_types if 'full' in lt.lower())
        if sliding_count > 0:
            return 'Hybrid-Sliding', 'high'

    # Hybrid: is_hybrid or hybrid_layer_pattern
    if config.get('is_hybrid') or config.get('hybrid_layer_pattern'):
        return 'Hybrid', 'medium'

    # Get KV heads count
    kv_heads = config.get('num_key_value_heads', config.get('num_attention_heads', 1))
    attn_heads = config.get('num_attention_heads', 1)

    # GQA: has head_dim and kv_heads < attn_heads
    if config.get('head_dim') and kv_heads < attn_heads:
        return 'GQA', 'high'

    # MQA: kv_heads == 1
    if kv_heads == 1:
        return 'MQA', 'medium'

    # MHA: kv_heads == attn_heads
    if kv_heads == attn_heads:
        return 'MHA', 'medium'

    # Standard fallback
    return 'Standard', 'low'


def calculate_kv_cache(config: Dict, tokens: int, batch_size: int = 1,
                       tp: int = 1, dtype: str = 'float16') -> Dict[str, Any]:
    """
    Calculate KV cache size in GB.

    Args:
        config: Model configuration dictionary
        tokens: Number of tokens
        batch_size: Batch size (default 1)
        tp: Tensor parallelism (default 1)
        dtype: Data type (default float16)

    Returns:
        Dictionary with calculation results
    """
    dtype_size = DTYPE_SIZES.get(dtype, 2)

    arch_type, confidence = detect_architecture(config)

    layers = config.get('num_hidden_layers', 1)
    kv_heads = config.get('num_key_value_heads', config.get('num_attention_heads', 1))
    attn_heads = config.get('num_attention_heads', 1)
    hidden_size = config.get('hidden_size', 1)

    elements = 0
    formula_parts = []

    if arch_type == 'MLA':
        kv_lora_rank = config.get('kv_lora_rank', 512)
        qk_rope_head_dim = config.get('qk_rope_head_dim', 64)
        elements = layers * tokens * batch_size * (kv_lora_rank + qk_rope_head_dim) / tp
        formula_parts = [str(layers), str(tokens), str(batch_size),
                         f"({kv_lora_rank} + {qk_rope_head_dim})", f"÷ {tp}", f"× {dtype_size} bytes"]

    elif arch_type == 'Hybrid-Sliding':
        # Special handling for Gemma 4-like sliding+full attention architecture
        layer_types = config.get('layer_types', [])
        sliding_window = config.get('sliding_window', 1024)

        # Count sliding and full attention layers
        sliding_layers = sum(1 for lt in layer_types if 'sliding' in lt.lower())
        full_layers = sum(1 for lt in layer_types if 'full' in lt.lower())

        # Head dimensions (may differ for sliding vs full)
        head_dim = config.get('head_dim', hidden_size / attn_heads)
        global_head_dim = config.get('global_head_dim', head_dim)
        global_kv_heads = config.get('num_global_key_value_heads', kv_heads)

        # Sliding attention: KV cache limited to sliding_window tokens
        sliding_kv_tokens = min(tokens, sliding_window)
        sliding_elements = 2 * sliding_layers * sliding_kv_tokens * batch_size * kv_heads * head_dim / tp

        # Full attention: KV cache for all tokens
        full_elements = 2 * full_layers * tokens * batch_size * global_kv_heads * global_head_dim / tp

        elements = sliding_elements + full_elements
        formula_parts = [
            f"Sliding({sliding_layers}L×{sliding_kv_tokens}T×{kv_heads}KV×{int(head_dim)}D)",
            f"+ Full({full_layers}L×{tokens}T×{global_kv_heads}KV×{int(global_head_dim)}D)",
            f"÷ {tp} × {dtype_size} bytes"
        ]

    elif arch_type == 'Hybrid':
        head_dim = config.get('head_dim', hidden_size / attn_heads)
        # For hybrid, estimate based on full attention layers
        # Typically hybrid models have ~1/3 to 1/2 full attention layers
        attn_layers = config.get('attention_layer_count', layers)
        if attn_layers == layers:
            # If not specified, estimate 1/3 as full attention (conservative)
            attn_layers = int(layers * 0.33)

        elements = 2 * attn_layers * tokens * batch_size * kv_heads * head_dim / tp
        formula_parts = ["2", str(attn_layers), str(tokens), str(batch_size),
                         str(kv_heads), str(int(head_dim)), f"÷ {tp}", f"× {dtype_size} bytes"]

    elif arch_type in ['GQA', 'MQA']:
        head_dim = config.get('head_dim', hidden_size / attn_heads)
        elements = 2 * layers * tokens * batch_size * kv_heads * head_dim / tp
        formula_parts = ["2", str(layers), str(tokens), str(batch_size),
                         str(kv_heads), str(int(head_dim)), f"÷ {tp}", f"× {dtype_size} bytes"]

    else:  # MHA or Standard
        elements = 2 * layers * tokens * batch_size * hidden_size * (kv_heads / attn_heads) / tp
        formula_parts = ["2", str(layers), str(tokens), str(batch_size),
                         str(hidden_size), f"× ({kv_heads}/{attn_heads})", f"÷ {tp}", f"× {dtype_size} bytes"]

    total_bytes = elements * dtype_size
    kv_cache_gb = total_bytes / (1024 ** 3)

    formula = "KV = " + " × ".join(formula_parts)

    result = {
        'architecture': arch_type,
        'confidence': confidence,
        'kv_cache_gb': round(kv_cache_gb, 4),
        'kv_cache_mb': round(kv_cache_gb * 1024, 2),
        'formula': formula,
        'elements_per_token': elements / tokens,
        'bytes_per_token': elements * dtype_size / tokens
    }

    # Add warning for hybrid architectures
    if arch_type == 'Hybrid-Sliding':
        layer_types = config.get('layer_types', [])
        sliding_count = sum(1 for lt in layer_types if 'sliding' in lt.lower())
        full_count = sum(1 for lt in layer_types if 'full' in lt.lower())
        sliding_window = config.get('sliding_window', 1024)
        result['warning'] = f"Hybrid-Sliding: {sliding_count} sliding layers (max {sliding_window} tokens) + {full_count} full layers"
        result['sliding_layers'] = sliding_count
        result['full_layers'] = full_count
        result['sliding_window'] = sliding_window
    elif arch_type == 'Hybrid':
        result['warning'] = "Hybrid architecture - result is an estimate based on full attention layers proportion"

    return result


def fetch_from_huggingface(model_id: str) -> Optional[Dict]:
    """Fetch model config from HuggingFace."""
    url = f"https://huggingface.co/{model_id}/raw/main/config.json"

    # Try direct fetch first
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as response:
            if response.status == 200:
                return json.loads(response.read().decode('utf-8'))
    except Exception:
        pass

    # Try CORS proxies
    for proxy in CORS_PROXIES:
        try:
            proxy_url = proxy + urllib.parse.quote(url)
            req = urllib.request.Request(proxy_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as response:
                if response.status == 200:
                    return json.loads(response.read().decode('utf-8'))
        except Exception:
            continue

    return None


def fetch_from_modelscope(model_id: str) -> Optional[Dict]:
    """Fetch model config from ModelScope."""
    # ModelScope API endpoint
    url = f"https://modelscope.cn/api/v1/models/{model_id}/repo?Revision=master&FilePath=config.json"

    # Try direct fetch
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as response:
            if response.status == 200:
                data = json.loads(response.read().decode('utf-8'))
                # ModelScope returns data in different format
                if 'Data' in data and 'Content' in data['Data']:
                    # Content might be base64 encoded
                    content = data['Data']['Content']
                    try:
                        # Try direct JSON parse
                        return json.loads(content)
                    except:
                        # Try base64 decode
                        try:
                            decoded = base64.b64decode(content).decode('utf-8')
                            return json.loads(decoded)
                        except:
                            pass
                return data
    except Exception:
        pass

    # Try CORS proxies
    for proxy in CORS_PROXIES:
        try:
            proxy_url = proxy + urllib.parse.quote(url)
            req = urllib.request.Request(proxy_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode('utf-8'))
                    if 'Data' in data and 'Content' in data['Data']:
                        content = data['Data']['Content']
                        try:
                            return json.loads(content)
                        except:
                            try:
                                decoded = base64.b64decode(content).decode('utf-8')
                                return json.loads(decoded)
                            except:
                                pass
                    return data
        except Exception:
            continue

    return None


def fetch_model_config(model_id: str) -> Tuple[Optional[Dict], str]:
    """
    Fetch model config from online sources.

    Returns:
        (config, source) where source is 'huggingface', 'modelscope', or 'failed'
    """
    # Try HuggingFace first
    config = fetch_from_huggingface(model_id)
    if config:
        return config, 'huggingface'

    # Try ModelScope as fallback
    config = fetch_from_modelscope(model_id)
    if config:
        return config, 'modelscope'

    return None, 'failed'


def validate_config(config: Dict) -> bool:
    """Validate that config has minimum required fields."""
    required_fields = ['hidden_size', 'num_attention_heads', 'num_hidden_layers']

    for field in required_fields:
        if field not in config:
            return False

    return True


def calculate_max_tokens(kv_cache_gb: float, elements_per_token: float,
                         dtype_size: float, batch_size: int = 1) -> int:
    """Calculate maximum tokens that can fit in given GPU memory."""
    total_bytes = kv_cache_gb * (1024 ** 3)
    per_token_bytes = elements_per_token * dtype_size * batch_size
    max_tokens = int(total_bytes / per_token_bytes)
    return max_tokens


def format_output(model_name: str, config: Dict, calc_result: Dict,
                  args: argparse.Namespace, source: str) -> str:
    """Format output for display."""
    lines = []

    # Header
    lines.append("=" * 60)
    lines.append("KV Cache Calculation Result")
    lines.append("=" * 60)
    lines.append("")

    # Model info
    lines.append("Model Information:")
    lines.append(f"  Name: {model_name}")
    lines.append(f"  Architecture: {calc_result['architecture']} ({calc_result['confidence']} confidence)")
    lines.append(f"  Source: {source}")
    if config.get('_verified'):
        lines.append(f"  Verified: Yes ({config.get('_verified_date', 'N/A')})")
    lines.append("")

    # Configuration parameters
    lines.append("Configuration Parameters:")
    lines.append(f"  Hidden Size: {config.get('hidden_size', 'N/A')}")
    lines.append(f"  Attention Heads: {config.get('num_attention_heads', 'N/A')}")
    lines.append(f"  Hidden Layers: {config.get('num_hidden_layers', 'N/A')}")
    lines.append(f"  KV Heads: {config.get('num_key_value_heads', config.get('num_attention_heads', 'N/A'))}")

    if calc_result['architecture'] == 'MLA':
        lines.append(f"  KV LoRA Rank: {config.get('kv_lora_rank', 'N/A')}")
        lines.append(f"  QK RoPE Head Dim: {config.get('qk_rope_head_dim', 'N/A')}")
    elif calc_result['architecture'] in ['GQA', 'MQA']:
        head_dim = config.get('head_dim', config.get('hidden_size', 1) / config.get('num_attention_heads', 1))
        lines.append(f"  Head Dim: {int(head_dim)}")

    lines.append("")

    # Calculation inputs
    lines.append("Calculation Inputs:")
    lines.append(f"  Tokens: {args.tokens}")
    lines.append(f"  Batch Size: {args.batch}")
    lines.append(f"  Tensor Parallelism: {args.tp}")
    lines.append(f"  Data Type: {args.dtype} ({DTYPE_SIZES.get(args.dtype, 2)} bytes)")
    lines.append("")

    # Results
    lines.append("Results:")
    lines.append(f"  KV Cache Size: {calc_result['kv_cache_gb']} GB ({calc_result['kv_cache_mb']} MB)")
    lines.append(f"  Formula: {calc_result['formula']}")

    if calc_result.get('warning'):
        lines.append(f"  ⚠ Warning: {calc_result['warning']}")

    lines.append("")

    # Max tokens calculation if GPU memory provided
    if args.gpu_memory:
        dtype_size = DTYPE_SIZES.get(args.dtype, 2)
        max_tokens = calculate_max_tokens(
            args.gpu_memory,
            calc_result['elements_per_token'],
            dtype_size,
            args.batch
        )
        lines.append("Max Tokens Calculation:")
        lines.append(f"  GPU Memory: {args.gpu_memory} GB")
        lines.append(f"  Max Tokens: {max_tokens}")
        lines.append("")

    lines.append("=" * 60)

    return "\n".join(lines)


def format_json_output(model_name: str, config: Dict, calc_result: Dict,
                       args: argparse.Namespace, source: str) -> str:
    """Format output as JSON."""
    output = {
        'success': True,
        'model': {
            'name': model_name,
            'source': source,
            'verified': config.get('_verified', False)
        },
        'architecture': {
            'type': calc_result['architecture'],
            'confidence': calc_result['confidence'],
            'description': get_architecture_description(calc_result['architecture'])
        },
        'parameters': {
            'hidden_size': config.get('hidden_size'),
            'num_attention_heads': config.get('num_attention_heads'),
            'num_hidden_layers': config.get('num_hidden_layers'),
            'num_key_value_heads': config.get('num_key_value_heads', config.get('num_attention_heads'))
        },
        'calculation': {
            'tokens': args.tokens,
            'batch_size': args.batch,
            'tensor_parallelism': args.tp,
            'dtype': args.dtype,
            'dtype_size': DTYPE_SIZES.get(args.dtype, 2)
        },
        'result': {
            'kv_cache_gb': calc_result['kv_cache_gb'],
            'kv_cache_mb': calc_result['kv_cache_mb'],
            'formula': calc_result['formula']
        }
    }

    # Add architecture-specific parameters
    if calc_result['architecture'] == 'MLA':
        output['parameters']['kv_lora_rank'] = config.get('kv_lora_rank')
        output['parameters']['qk_rope_head_dim'] = config.get('qk_rope_head_dim')
    elif calc_result['architecture'] in ['GQA', 'MQA']:
        head_dim = config.get('head_dim', config.get('hidden_size', 1) / config.get('num_attention_heads', 1))
        output['parameters']['head_dim'] = int(head_dim)

    # Add warning if hybrid
    if calc_result.get('warning'):
        output['warnings'] = [calc_result['warning']]

    # Add max tokens if GPU memory provided
    if args.gpu_memory:
        dtype_size = DTYPE_SIZES.get(args.dtype, 2)
        output['max_tokens'] = calculate_max_tokens(
            args.gpu_memory,
            calc_result['elements_per_token'],
            dtype_size,
            args.batch
        )

    return json.dumps(output, indent=2)


def get_architecture_description(arch_type: str) -> str:
    """Get human-readable description for architecture type."""
    descriptions = {
        'MLA': 'Multi-head Latent Attention - K/V compressed into latent space',
        'GQA': 'Grouped-Query Attention - Multiple query heads share KV heads',
        'MQA': 'Multi-Query Attention - All query heads share single KV head',
        'MHA': 'Multi-Head Attention - Traditional attention with separate KV for each head',
        'Hybrid': 'Hybrid Architecture - Mix of Linear and Full Attention layers',
        'Standard': 'Standard Architecture - Traditional attention mechanism'
    }
    return descriptions.get(arch_type, 'Unknown architecture')


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Calculate KV Cache memory requirements for LLM inference.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --model "DeepSeek-V3" --tokens 4096
  %(prog)s --model "ds-v3" --tokens 8192 --batch 2 --tp 4
  %(prog)s --model "Qwen/Qwen3-32B" --tokens 4096 --dtype bfloat16
  %(prog)s --model "https://huggingface.co/Qwen/Qwen3-32B" --tokens 4096
  %(prog)s --model "llama-3.1-70b" --gpu-memory 80
        """
    )

    parser.add_argument('--model', required=True, help='Model name, URL, or alias')
    parser.add_argument('--tokens', type=int, default=4096, help='Number of tokens (default: 4096)')
    parser.add_argument('--batch', type=int, default=1, help='Batch size (default: 1)')
    parser.add_argument('--tp', type=int, default=1, help='Tensor parallelism (default: 1)')
    parser.add_argument('--dtype', default='float16',
                        choices=['float32', 'float16', 'bfloat16', 'int8', 'int4'],
                        help='Data type (default: float16)')
    parser.add_argument('--gpu-memory', type=float, help='GPU memory in GB for max tokens calculation')
    parser.add_argument('--json', action='store_true', help='Output in JSON format')
    parser.add_argument('--verbose', action='store_true', help='Show detailed output')

    args = parser.parse_args()

    # Normalize model name
    model_name = normalize_model_name(args.model)

    # Get config - prioritize local presets
    presets = load_preset_configs()
    config = presets.get(model_name)
    source = 'preset'

    if not config:
        print(f"Model '{model_name}' not found in presets. Fetching from online sources...")
        config, source = fetch_model_config(model_name)

        if not config:
            print(f"Error: Could not find model configuration for '{model_name}'")
            print("Please check the model name or provide a valid HuggingFace/ModelScope URL.")
            sys.exit(1)

        if not validate_config(config):
            print(f"Error: Configuration for '{model_name}' is incomplete")
            print(f"Required fields: hidden_size, num_attention_heads, num_hidden_layers")
            sys.exit(1)

    # Calculate KV cache
    calc_result = calculate_kv_cache(config, args.tokens, args.batch, args.tp, args.dtype)

    # Output
    if args.json:
        print(format_json_output(model_name, config, calc_result, args, source))
    else:
        print(format_output(model_name, config, calc_result, args, source))


if __name__ == '__main__':
    main()