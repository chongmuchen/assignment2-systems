"""Demonstrate rounding and observe actual autocast tensor dtypes."""

import argparse
import json

import torch
from torch import nn


def accumulation():
    cases = {
        "fp32_accumulator_fp32_operand": (torch.float32, torch.float32, False),
        "fp16_accumulator_fp16_operand": (torch.float16, torch.float16, False),
        "fp32_accumulator_fp16_operand": (torch.float32, torch.float16, False),
        "fp32_accumulator_fp16_operand_explicit_promotion": (torch.float32, torch.float16, True),
    }
    result = {}
    for name, (accumulator_dtype, operand_dtype, promote) in cases.items():
        accumulator = torch.tensor(0, dtype=accumulator_dtype)
        increment = torch.tensor(0.01, dtype=operand_dtype)
        if promote:
            increment = increment.float()
        for _ in range(1000):
            accumulator += increment
        result[name] = accumulator.item()
    return result


def autocast_dtypes(device):
    first = nn.Linear(3, 10, bias=False, device=device)
    norm = nn.LayerNorm(10, device=device)
    second = nn.Linear(10, 5, bias=False, device=device)
    inputs = torch.randn(2, 3, device=device)
    targets = torch.tensor([0, 1], device=device)
    with torch.autocast(device.type, dtype=torch.float16):
        projected = first(inputs)
        normalized = norm(projected.relu())
        logits = second(normalized)
        loss = nn.functional.cross_entropy(logits, targets)
    loss.backward()
    return {
        "device": str(device), "parameters": str(first.weight.dtype),
        "first_linear_output": str(projected.dtype), "layer_norm_output": str(normalized.dtype),
        "logits": str(logits.dtype), "loss": str(loss.dtype), "gradients": str(first.weight.grad.dtype),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toy-device", type=torch.device, help="also measure FP16 autocast dtypes on this device")
    args = parser.parse_args()
    results = {"accumulation": accumulation()}
    if args.toy_device is not None:
        results["autocast"] = autocast_dtypes(args.toy_device)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
