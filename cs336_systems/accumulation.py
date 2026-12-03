"""Demonstrate rounding in repeated low-precision additions."""

import json

import torch


def main():
    result = {}
    for accumulator_dtype, operand_dtype in ((torch.float32, torch.float32), (torch.float16, torch.float16), (torch.float32, torch.float16)):
        for initial in (0.0, 1.0):
            accumulator = torch.tensor(initial, dtype=accumulator_dtype)
            increment = torch.tensor(0.01, dtype=operand_dtype)
            for _ in range(1000):
                accumulator += increment
            result[f"{accumulator_dtype}/{operand_dtype}, initial={initial:g}"] = accumulator.item()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
