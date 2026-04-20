# KV Cache Calculator - PowerShell Implementation
# Calculate KV Cache memory requirements for LLM inference.
#
# Usage:
#   .\kvcalc.ps1 -Model "deepseek-ai/DeepSeek-V3" -Tokens 4096 -Dtype float16
#   .\kvcalc.ps1 -Model "ds-v3" -Tokens 8192 -Batch 2 -TP 4
#   .\kvcalc.ps1 -Model "https://huggingface.co/Qwen/Qwen3-32B" -Tokens 4096
#   .\kvcalc.ps1 -Model "llama-3.1-70b" -GpuMemory 80 -Json

param(
    [Parameter(Mandatory=$true)]
    [string]$Model,

    [int]$Tokens = 4096,
    [int]$Batch = 1,
    [int]$TP = 1,
    [ValidateSet('float32', 'float16', 'bfloat16', 'int8', 'int4')]
    [string]$Dtype = 'float16',
    [double]$GpuMemory = $null,
    [switch]$Json,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host "KV Cache Calculator - PowerShell Implementation"
    Write-Host ""
    Write-Host "Usage: .\kvcalc.ps1 -Model MODEL [OPTIONS]"
    Write-Host ""
    Write-Host "Parameters:"
    Write-Host "  -Model MODEL       Model name, URL, or alias (required)"
    Write-Host "  -Tokens N          Number of tokens (default: 4096)"
    Write-Host "  -Batch N           Batch size (default: 1)"
    Write-Host "  -TP N              Tensor parallelism (default: 1)"
    Write-Host "  -Dtype TYPE        Data type: float32|float16|bfloat16|int8 (default: float16)"
    Write-Host "  -GpuMemory GB      GPU memory for max tokens calculation"
    Write-Host "  -Json              Output in JSON format"
    Write-Host "  -Help              Show this help message"
    Write-Host ""
    Write-Host "Examples:"
    Write-Host "  .\kvcalc.ps1 -Model 'DeepSeek-V3' -Tokens 4096"
    Write-Host "  .\kvcalc.ps1 -Model 'ds-v3' -Tokens 8192 -Batch 2 -TP 4"
    Write-Host "  .\kvcalc.ps1 -Model 'llama-3.1-70b' -GpuMemory 80 -Json"
    exit 0
}

# Data type sizes
$DtypeSizes = @{
    'float32' = 4
    'float16' = 2
    'bfloat16' = 2
    'int8' = 1
    'int4' = 0.5
}

$DtypeSize = $DtypeSizes[$Dtype]

# Organization hints
$OrgHints = @{
    'deepseek' = 'deepseek-ai'
    'qwen' = 'Qwen'
    'glm' = 'zai-org'
    'llama' = 'meta-llama'
    'kimi' = 'moonshot'
    'minimax' = 'minimax'
    'mistral' = 'mistralai'
    'yi' = '01-ai'
    'baichuan' = 'baichuan-inc'
    'internlm' = 'internlm'
}

# Normalize model name
function Normalize-ModelName {
    param($name)

    # Handle URLs
    if ($name -match '^https?://') {
        if ($name -match 'huggingface\.co') {
            $name = $name -replace 'https://huggingface\.co/', '' -replace '/(tree|blob|raw|files)/.*', ''
        }
        elseif ($name -match 'modelscope\.cn') {
            $name = $name -replace 'https://www\.modelscope\.cn/models/', '' -replace '/(files|tree).*', ''
        }
    }

    # Check aliases
    $nameLower = $name.ToLower().Replace('-', '').Replace(' ', '').Replace('_', '')

    switch -Regex ($nameLower) {
        'deepseekv3|dsv3' { return 'deepseek-ai/DeepSeek-V3' }
        'deepseekr1|dsr1' { return 'deepseek-ai/DeepSeek-R1' }
        'qwen3.*32b|qwen32b' { return 'Qwen/Qwen3-32B' }
        'qwen3.*14b' { return 'Qwen/Qwen3-14B' }
        'glm4' { return 'zai-org/GLM-4.5' }
        'glm5' { return 'zai-org/GLM-5' }
        'llama3.*1.*70b' { return 'meta-llama/Llama-3.1-70B-Instruct' }
        'kimik2' { return 'moonshot/Kimi-K2' }
    }

    # Infer organization
    if ($name -notmatch '/') {
        foreach ($hint in $OrgHints.Keys) {
            if ($nameLower -match $hint) {
                return "$($OrgHints[$hint])/$name"
            }
        }
    }

    return $name
}

$ModelName = Normalize-ModelName $Model

# Load preset configs
$ConfigsPath = Join-Path $PSScriptRoot "..\references\model-configs.json"
$Configs = @{}
$Config = $null
$Source = "preset"
$Verified = $false

if (Test-Path $ConfigsPath) {
    try {
        $ConfigsData = Get-Content $ConfigsPath -Raw | ConvertFrom-Json
        $Configs = $ConfigsData.models
        if ($Configs.$ModelName) {
            $Config = $Configs.$ModelName
            $Verified = $Config._verified
        }
    }
    catch {
        Write-Warning "Failed to load preset configs: $_"
    }
}

# If not in presets, fetch from online
if (-not $Config) {
    Write-Host "Model '$ModelName' not found in presets. Fetching from HuggingFace..."
    $Source = "huggingface"

    $Url = "https://huggingface.co/$ModelName/raw/main/config.json"

    try {
        $Response = Invoke-WebRequest -Uri $Url -TimeoutSec 10 -UseBasicParsing -ErrorAction Stop
        $Config = $Response.Content | ConvertFrom-Json
    }
    catch {
        # Try CORS proxy
        Write-Host "Trying CORS proxy..."
        $ProxyUrl = "https://corsproxy.io/?$([uri]::EscapeDataString($Url))"
        try {
            $Response = Invoke-WebRequest -Uri $ProxyUrl -TimeoutSec 15 -UseBasicParsing
            $Config = $Response.Content | ConvertFrom-Json
        }
        catch {
            # Try ModelScope
            Write-Host "Trying ModelScope..."
            $Source = "modelscope"
            $MSUrl = "https://modelscope.cn/api/v1/models/$ModelName/repo?Revision=master&FilePath=config.json"

            try {
                $Response = Invoke-WebRequest -Uri $MSUrl -TimeoutSec 10 -UseBasicParsing
                $MSData = $Response.Content | ConvertFrom-Json

                # Handle ModelScope response format
                if ($MSData.Data -and $MSData.Data.Content) {
                    $Content = $MSData.Data.Content
                    try {
                        $Config = $Content | ConvertFrom-Json
                    }
                    catch {
                        # Try base64 decode
                        $Decoded = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($Content))
                        $Config = $Decoded | ConvertFrom-Json
                    }
                }
            }
            catch {
                Write-Error "Could not fetch model configuration for '$ModelName'"
                Write-Host "Please check the model name or provide a valid HuggingFace/ModelScope URL."
                exit 1
            }
        }
    }
}

# Validate config
if (-not $Config.hidden_size -or -not $Config.num_attention_heads -or -not $Config.num_hidden_layers) {
    Write-Error "Configuration is incomplete. Required fields: hidden_size, num_attention_heads, num_hidden_layers"
    exit 1
}

# Extract parameters
$HiddenSize = $Config.hidden_size
$AttnHeads = $Config.num_attention_heads
$Layers = $Config.num_hidden_layers
$KVHeads = if ($Config.num_key_value_heads) { $Config.num_key_value_heads } else { $AttnHeads }
$KVLoRaRank = $Config.kv_lora_rank
$QkRopeDim = $Config.qk_rope_head_dim
$HeadDim = $Config.head_dim
$IsHybrid = $Config.is_hybrid

# Detect architecture
$Architecture = "Standard"
$Confidence = "low"
$Elements = 0
$Formula = ""
$Warning = ""

if ($KVLoRaRank -and $QkRopeDim) {
    $Architecture = "MLA"
    $Confidence = "high"
    $Elements = $Layers * $Tokens * $Batch * ($KVLoRaRank + $QkRopeDim) / $TP
    $Formula = "$Layers × $Tokens × $Batch × ($KVLoRaRank + $QkRopeDim) ÷ $TP × $DtypeSize bytes"
}
elseif ($IsHybrid -or $Config.layer_types) {
    $Architecture = "Hybrid"
    $Confidence = "medium"
    $AttnLayers = if ($Config.attention_layer_count) { $Config.attention_layer_count } else { [math]::Floor($Layers * 0.33) }
    $HD = if ($HeadDim) { $HeadDim } else { $HiddenSize / $AttnHeads }
    $Elements = 2 * $AttnLayers * $Tokens * $Batch * $KVHeads * $HD / $TP
    $Formula = "2 × $AttnLayers × $Tokens × $Batch × $KVHeads × $HD ÷ $TP × $DtypeSize bytes"
    $Warning = "Hybrid architecture - result is an estimate based on full attention layers proportion"
}
elseif ($HeadDim -and $KVHeads -lt $AttnHeads) {
    $Architecture = "GQA"
    $Confidence = "high"
    $Elements = 2 * $Layers * $Tokens * $Batch * $KVHeads * $HeadDim / $TP
    $Formula = "2 × $Layers × $Tokens × $Batch × $KVHeads × $HeadDim ÷ $TP × $DtypeSize bytes"
}
elseif ($KVHeads -eq 1) {
    $Architecture = "MQA"
    $Confidence = "medium"
    $HD = if ($HeadDim) { $HeadDim } else { $HiddenSize / $AttnHeads }
    $Elements = 2 * $Layers * $Tokens * $Batch * $KVHeads * $HD / $TP
    $Formula = "2 × $Layers × $Tokens × $Batch × $KVHeads × $HD ÷ $TP × $DtypeSize bytes"
}
elseif ($KVHeads -eq $AttnHeads) {
    $Architecture = "MHA"
    $Confidence = "medium"
    $Elements = 2 * $Layers * $Tokens * $Batch * $HiddenSize * ($KVHeads / $AttnHeads) / $TP
    $Formula = "2 × $Layers × $Tokens × $Batch × $HiddenSize × ($KVHeads/$AttnHeads) ÷ $TP × $DtypeSize bytes"
}
else {
    $Architecture = "GQA"
    $Confidence = "medium"
    $Elements = 2 * $Layers * $Tokens * $Batch * $HiddenSize * ($KVHeads / $AttnHeads) / $TP
    $Formula = "2 × $Layers × $Tokens × $Batch × $HiddenSize × ($KVHeads/$AttnHeads) ÷ $TP × $DtypeSize bytes"
}

# Calculate result
$TotalBytes = $Elements * $DtypeSize
$KVCacheGB = $TotalBytes / [math]::Pow(1024, 3)
$KVCacheMB = $KVCacheGB * 1024

# Output
if ($Json) {
    $Result = @{
        success = $true
        model = @{
            name = $ModelName
            source = $Source
            verified = $Verified
        }
        architecture = @{
            type = $Architecture
            confidence = $Confidence
            description = Get-ArchitectureDescription $Architecture
        }
        parameters = @{
            hidden_size = $HiddenSize
            num_attention_heads = $AttnHeads
            num_hidden_layers = $Layers
            num_key_value_heads = $KVHeads
        }
        calculation = @{
            tokens = $Tokens
            batch_size = $Batch
            tensor_parallelism = $TP
            dtype = $Dtype
            dtype_size = $DtypeSize
        }
        result = @{
            kv_cache_gb = [math]::Round($KVCacheGB, 4)
            kv_cache_mb = [math]::Round($KVCacheMB, 2)
            formula = $Formula
        }
    }

    # Add architecture-specific parameters
    if ($Architecture -eq "MLA") {
        $Result.parameters.kv_lora_rank = $KVLoRaRank
        $Result.parameters.qk_rope_head_dim = $QkRopeDim
    }
    elseif ($Architecture -in @("GQA", "MQA")) {
        $HD = if ($HeadDim) { $HeadDim } else { $HiddenSize / $AttnHeads }
        $Result.parameters.head_dim = [math]::Floor($HD)
    }

    # Add warning if hybrid
    if ($Warning) {
        $Result.warnings = @($Warning)
    }

    # Add max tokens if GPU memory provided
    if ($GpuMemory) {
        $PerToken = $Elements / $Tokens
        $MaxTokens = [math]::Floor($GpuMemory * [math]::Pow(1024, 3) / ($PerToken * $DtypeSize))
        $Result.max_tokens = $MaxTokens
    }

    $Result | ConvertTo-Json -Depth 10
}
else {
    Write-Host "============================================================"
    Write-Host "KV Cache Calculation Result"
    Write-Host "============================================================"
    Write-Host ""
    Write-Host "Model Information:"
    Write-Host "  Name: $ModelName"
    Write-Host "  Architecture: $Architecture ($Confidence confidence)"
    Write-Host "  Source: $Source"
    if ($Verified) {
        Write-Host "  Verified: Yes"
    }
    Write-Host ""
    Write-Host "Configuration Parameters:"
    Write-Host "  Hidden Size: $HiddenSize"
    Write-Host "  Attention Heads: $AttnHeads"
    Write-Host "  Hidden Layers: $Layers"
    Write-Host "  KV Heads: $KVHeads"

    if ($Architecture -eq "MLA") {
        Write-Host "  KV LoRA Rank: $KVLoRaRank"
        Write-Host "  QK RoPE Head Dim: $QkRopeDim"
    }
    elseif ($Architecture -in @("GQA", "MQA")) {
        $HD = if ($HeadDim) { $HeadDim } else { $HiddenSize / $AttnHeads }
        Write-Host "  Head Dim: $([math]::Floor($HD))"
    }

    Write-Host ""
    Write-Host "Calculation Inputs:"
    Write-Host "  Tokens: $Tokens"
    Write-Host "  Batch Size: $Batch"
    Write-Host "  Tensor Parallelism: $TP"
    Write-Host "  Data Type: $Dtype ($DtypeSize bytes)"
    Write-Host ""
    Write-Host "Results:"
    Write-Host "  KV Cache Size: $([math]::Round($KVCacheGB, 4)) GB ($([math]::Round($KVCacheMB, 2)) MB)"
    Write-Host "  Formula: $Formula"

    if ($Warning) {
        Write-Host "  ⚠ Warning: $Warning"
    }

    if ($GpuMemory) {
        $PerToken = $Elements / $Tokens
        $MaxTokens = [math]::Floor($GpuMemory * [math]::Pow(1024, 3) / ($PerToken * $DtypeSize))
        Write-Host ""
        Write-Host "Max Tokens Calculation:"
        Write-Host "  GPU Memory: $GpuMemory GB"
        Write-Host "  Max Tokens: $MaxTokens"
    }

    Write-Host ""
    Write-Host "============================================================"
}

function Get-ArchitectureDescription {
    param($ArchType)

    switch ($ArchType) {
        'MLA' { return 'Multi-head Latent Attention - K/V compressed into latent space' }
        'GQA' { return 'Grouped-Query Attention - Multiple query heads share KV heads' }
        'MQA' { return 'Multi-Query Attention - All query heads share single KV head' }
        'MHA' { return 'Multi-Head Attention - Traditional attention with separate KV for each head' }
        'Hybrid' { return 'Hybrid Architecture - Mix of Linear and Full Attention layers' }
        'Standard' { return 'Standard Architecture - Traditional attention mechanism' }
        default { return 'Unknown architecture' }
    }
}