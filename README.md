# Mistral FP8 to BF16 Dequantizer

A tool to dequantize FP8-quantized Mistral/Ministral models to BF16 format for GGUF conversion with llama.cpp.

## Why This Tool?

Official Mistral Instruct models (like Ministral-3-3B-Instruct-2512) are released in FP8 quantized format. llama.cpp's converter doesn't support FP8 quantization directly, requiring dequantization to BF16 first.


## Quick Start

```bash
# Install requirements
pip install torch safetensors tqdm

# Dequantize FP8 model to BF16
python3 mistral_fp8_to_bf16.py \
    --input-fp8-hf-path /path/to/fp8/model \
    --output-bf16-hf-path /path/to/output/bf16/model \
    --mistral-format

# Convert to GGUF
python3 convert_hf_to_gguf.py \
    /path/to/output/bf16/model \
    --outfile model.f16.gguf \
    --outtype f16 \
    --mistral-format
```

## Usage

### Basic Usage

```bash
python3 mistral_fp8_to_bf16.py \
    --input-fp8-hf-path <FP8_MODEL_PATH> \
    --output-bf16-hf-path <OUTPUT_PATH> \
    [--mistral-format]
```

### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--input-fp8-hf-path` | Yes | Path to FP8 quantized model directory |
| `--output-bf16-hf-path` | Yes | Path to save dequantized BF16 model |
| `--mistral-format` | No | Use Mistral format (consolidated.safetensors). **Recommended for official Mistral models** |

## Examples

### Ministral-3-3B-Instruct-2512

```bash
# Download model
huggingface-cli download mistralai/Ministral-3-3B-Instruct-2512 \
    --local-dir ./ministral-3-3b-instruct-fp8

# Dequantize
python3 mistral_fp8_to_bf16.py \
    --input-fp8-hf-path ./ministral-3-3b-instruct-fp8 \
    --output-bf16-hf-path ./ministral-3-3b-instruct-bf16 \
    --mistral-format

# Convert to GGUF
python3 convert_hf_to_gguf.py \
    ./ministral-3-3b-instruct-bf16 \
    --outfile ministral-3-3b-instruct.f16.gguf \
    --outtype f16 \
    --mistral-format
```

### HuggingFace Format Model

```bash
python3 mistral_fp8_to_bf16.py \
    --input-fp8-hf-path ./model-fp8 \
    --output-bf16-hf-path ./model-bf16
```

## How It Works

1. **Loads FP8 model**: Reads `consolidated.safetensors` (Mistral format) or `model.safetensors` (HF format)
2. **Identifies FP8 tensors**: Detects tensors with `element_size == 1 byte`
3. **Finds scales**: Locates corresponding `qscale_weight` or `activation_scale` tensors
4. **Dequantizes**: Applies formula `BF16_weight = FP8_weight × scale`
5. **Cleans metadata**: Removes all quantization config and scale tensors
6. **Saves BF16 model**: Writes clean BF16 weights ready for conversion

## Output

```
Loading /path/to/model/consolidated.safetensors...
Dequantizing FP8 tensors...
100%|██████████| 900/900 [00:01<00:00, 860.48it/s]
Saving dequantized model to /path/to/output...
Converted 182 FP8 tensors to BF16
Copying config files...
Removed quantization from params.json
Removed quantization_config from config.json

Done! BF16 model saved to: /path/to/output
```

## Requirements

- Python 3.x
- PyTorch
- safetensors
- tqdm

```bash
pip install torch safetensors tqdm
```

## Supported Models

- ✅ Ministral-3-3B-Instruct-2512 (FP8)
- ✅ Any Mistral/Ministral model with FP8 quantization
- ✅ Both HuggingFace and Mistral format models

## Troubleshooting

**"Converted 0 FP8 tensors"**
- Try with/without `--mistral-format` flag

**Gibberish output after conversion**
- Make sure to use `--mistral-format` for both dequantization AND GGUF conversion

**Missing tokenizer errors**
- Tokenizer files are automatically copied from source model

## Technical Details

### FP8 Format Detection
```python
# FP8 tensors have 1-byte element size
if weight.element_size() == 1:
    # This is an FP8 tensor
```

### Scale Tensor Naming

**Mistral format:**
```
layers.0.attention.wq.weight          # FP8 tensor
layers.0.attention.wq.qscale_weight   # Scale tensor
```

**HuggingFace format:**
```
language_model.model.layers.0.self_attn.q_proj.weight          # FP8 tensor
language_model.model.layers.0.self_attn.q_proj.activation_scale # Scale tensor
```

## Credits

Adapted from DeepSeek-V3's `fp8_cast_bf16.py` 
