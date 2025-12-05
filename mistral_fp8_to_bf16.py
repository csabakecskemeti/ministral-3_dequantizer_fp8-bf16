"""
Dequantize Ministral FP8 models to BF16
Adapted from DeepSeek's fp8_cast_bf16.py for Ministral's quantization format

This script converts FP8-quantized Ministral models back to BF16 format,
which is required for GGUF conversion since llama.cpp doesn't support FP8 quantized models.

USAGE:
------

For HuggingFace format (model.safetensors):
    python3 mistral_fp8_to_bf16.py \
        --input-fp8-hf-path /path/to/fp8/model \
        --output-bf16-hf-path /path/to/output/bf16/model

For Mistral format (consolidated.safetensors) - RECOMMENDED:
    python3 mistral_fp8_to_bf16.py \
        --input-fp8-hf-path /path/to/fp8/model \
        --output-bf16-hf-path /path/to/output/bf16/model \
        --mistral-format

EXAMPLE:
--------
    # Small model (single file): Ministral-3-3B-Instruct-2512 (FP8) to BF16
    python3 mistral_fp8_to_bf16.py \
        --input-fp8-hf-path /media/kecso/8t_nvme/mistralai.Ministral-3-3B-Instruct-2512 \
        --output-bf16-hf-path /media/kecso/8t_nvme/mistralai.Ministral-3-3B-Instruct-2512-BF16-Mistral \
        --mistral-format

    # Large model (split files): Mistral-Large-3-675B-Instruct-2512 (FP8) to BF16
    python3 mistral_fp8_to_bf16.py \
        --input-fp8-hf-path /media/kecso/8t_nvme/mistralai.Mistral-Large-3-675B-Instruct-2512 \
        --output-bf16-hf-path /media/kecso/8t_nvme/mistralai.Mistral-Large-3-675B-Instruct-2512-BF16 \
        --mistral-format

    # Then convert to GGUF
    python3 convert_hf_to_gguf.py \
        /media/kecso/8t_nvme/mistralai.Ministral-3-3B-Instruct-2512-BF16-Mistral \
        --outfile /media/kecso/8t_nvme/ministralai.Ministral-3-3B-Instruct-2512-BF16-Mistral.f16.gguf \
        --outtype f16 \
        --mistral-format

NOTES:
------
- Use --mistral-format when converting official Mistral models for better tokenizer compatibility
- The script automatically removes quantization config from params.json and config.json
- FP8 tensors are identified by element_size == 1 byte
- Dequantization formula: BF16_weight = FP8_weight * qscale_weight
- Supports both single and split safetensors files (e.g., consolidated-00001-of-00272.safetensors)
- For large models (>100B), split files are processed one-by-one to avoid memory issues
"""
import os
import json
import shutil
import glob
import re
from argparse import ArgumentParser
from tqdm import tqdm

import torch
from safetensors.torch import load_file, save_file


def dequantize_tensor(fp8_weight, scale):
    """
    Dequantize FP8 tensor using the activation scale
    """
    return fp8_weight.to(torch.bfloat16) * scale


def find_safetensor_files(model_path, prefix):
    """
    Find safetensor files (single or split)
    Returns: (is_split, list of file paths)
    """
    # Check for single file
    single_file = os.path.join(model_path, f"{prefix}.safetensors")
    if os.path.exists(single_file):
        return False, [single_file]

    # Check for split files (e.g., consolidated-00001-of-00272.safetensors)
    pattern = os.path.join(model_path, f"{prefix}-*-of-*.safetensors")
    split_files = sorted(glob.glob(pattern))

    if split_files:
        return True, split_files

    return False, []


def process_tensors(state_dict, fp8_path):
    """
    Process a single state dict, dequantizing FP8 tensors
    Returns: (new_state_dict, fp8_count)
    """
    new_state_dict = {}
    fp8_count = 0

    # Skip patterns for quantization metadata
    skip_patterns = [
        "activation_scale", "weight_scale_inv", "qscale_weight",
        "qscale_act", "fake_quantizer"
    ]

    for weight_name, weight in state_dict.items():
        # Skip quantization metadata tensors
        if any(pattern in weight_name for pattern in skip_patterns):
            continue

        # Check if this is an FP8 tensor (element_size == 1 byte)
        if weight.element_size() == 1:
            scale = None

            # For mistral format: replace .weight with .qscale_weight
            if weight_name.endswith('.weight'):
                qscale_weight_name = weight_name.replace('.weight', '.qscale_weight')
                if qscale_weight_name in state_dict:
                    scale = state_dict[qscale_weight_name]

            # For HF format: look for .activation_scale
            if scale is None:
                scale_name = f"{weight_name.rsplit('.weight', 1)[0]}.activation_scale"
                if scale_name in state_dict:
                    scale = state_dict[scale_name]

            if scale is not None:
                # Dequantize: FP8 * scale -> BF16
                new_state_dict[weight_name] = dequantize_tensor(weight, scale)
                fp8_count += 1
            else:
                print(f"Warning: Missing scale for {weight_name}, keeping as-is")
                new_state_dict[weight_name] = weight.to(torch.bfloat16)
        else:
            # Keep non-FP8 tensors as-is
            new_state_dict[weight_name] = weight

    return new_state_dict, fp8_count


def main(fp8_path, bf16_path, use_mistral_format=False):
    torch.set_default_dtype(torch.bfloat16)
    os.makedirs(bf16_path, exist_ok=True)

    # Determine file prefix
    prefix = "consolidated" if use_mistral_format else "model"

    # Find safetensor files (single or split)
    is_split, safetensor_files = find_safetensor_files(fp8_path, prefix)

    if not safetensor_files:
        print(f"Error: No {prefix}.safetensors or {prefix}-*-of-*.safetensors files found in {fp8_path}")
        return

    if is_split:
        print(f"Found {len(safetensor_files)} split safetensor files")
    else:
        print(f"Found single safetensor file: {os.path.basename(safetensor_files[0])}")

    total_fp8_tensors = 0

    # Process each file
    for idx, safetensor_file in enumerate(safetensor_files, 1):
        file_basename = os.path.basename(safetensor_file)
        print(f"\n[{idx}/{len(safetensor_files)}] Processing {file_basename}...")

        # Load file
        state_dict = load_file(safetensor_file, device="cpu")

        # Process tensors
        print(f"  Dequantizing FP8 tensors...")
        new_state_dict, fp8_count = process_tensors(state_dict, fp8_path)
        total_fp8_tensors += fp8_count

        # Save dequantized file with same naming
        output_file = os.path.join(bf16_path, file_basename)
        print(f"  Saving to {file_basename}...")
        save_file(new_state_dict, output_file)
        print(f"  Converted {fp8_count} FP8 tensors in this file")

        # Clear memory
        del state_dict, new_state_dict
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print(f"\n{'='*60}")
    print(f"Total FP8 tensors converted: {total_fp8_tensors}")
    if total_fp8_tensors == 0:
        print(f"\n⚠️  WARNING: No FP8 tensors were dequantized!")
        print(f"This could mean:")
        print(f"  1. The model uses dynamic/block quantization without per-tensor scales")
        print(f"  2. The model is already dequantized (BF16)")
        print(f"  3. Scales are stored in a different format")
        print(f"\nTensors have been copied with dtype conversion only.")
        print(f"The output may not work correctly with llama.cpp!")
    print(f"{'='*60}")

    # Copy config files
    print("Copying config files...")
    for file in ["config.json", "tokenizer.json", "tokenizer_config.json",
                 "tekken.json", "generation_config.json", "chat_template.jinja",
                 "params.json", "processor_config.json"]:
        src = os.path.join(fp8_path, file)
        if os.path.exists(src):
            shutil.copy2(src, bf16_path)

    # Update params.json to remove quantization (for mistral format)
    if use_mistral_format:
        params_file = os.path.join(bf16_path, "params.json")
        if os.path.exists(params_file):
            with open(params_file, "r") as f:
                params = json.load(f)

            # Remove quantization config
            if "quantization" in params:
                del params["quantization"]
                print("Removed quantization from params.json")

            with open(params_file, "w") as f:
                json.dump(params, f, indent=2)

    # Update config.json to remove quantization_config (for HF format)
    config_file = os.path.join(bf16_path, "config.json")
    if os.path.exists(config_file):
        with open(config_file, "r") as f:
            config = json.load(f)

        # Remove quantization config
        if "quantization_config" in config:
            del config["quantization_config"]
            print("Removed quantization_config from config.json")

        with open(config_file, "w") as f:
            json.dump(config, f, indent=2)

    print(f"\nDone! BF16 model saved to: {bf16_path}")
    if use_mistral_format:
        print("You can now convert it to GGUF using: convert_hf_to_gguf.py --mistral-format")
    else:
        print("You can now convert it to GGUF using convert_hf_to_gguf.py")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input-fp8-hf-path", type=str, required=True,
                       help="Path to FP8 quantized model")
    parser.add_argument("--output-bf16-hf-path", type=str, required=True,
                       help="Path to save dequantized BF16 model")
    parser.add_argument("--mistral-format", action="store_true",
                       help="Use Mistral format (consolidated.safetensors instead of model.safetensors)")
    args = parser.parse_args()

    main(args.input_fp8_hf_path, args.output_bf16_hf_path, args.mistral_format)
