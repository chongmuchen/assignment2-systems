"""Add NVTX ranges to the model benchmark for NVIDIA Nsight Systems."""

import json
from contextlib import ExitStack

import torch

from .benchmark import parser, run


def annotate(model):
    stack = ExitStack()
    try:
        for name, module in model.named_modules():
            label = name or type(model).__name__

            def push(_module, _inputs, label=label):
                torch.cuda.nvtx.range_push(label)

            def pop(_module, _inputs, _output):
                torch.cuda.nvtx.range_pop()

            stack.callback(module.register_forward_pre_hook(push).remove)
            stack.callback(module.register_forward_hook(pop, always_call=True).remove)
        return stack
    except BaseException:
        stack.close()
        raise


def main():
    args = parser().parse_args()
    if torch.device(args.device).type != "cuda":
        raise SystemExit("Nsight tracing requires --device cuda and an NVIDIA GPU")
    with torch.autograd.profiler.emit_nvtx():
        print(json.dumps(run(args, instrumentation=annotate, region=torch.cuda.nvtx.range), indent=2))


if __name__ == "__main__":
    main()
