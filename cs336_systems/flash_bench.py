"""Compare tiled FlashAttention with eager attention."""

import json

import torch

from .attention_bench import parser, pytorch_attention, sweep
from .flash import FlashAttentionPyTorch


def main():
    cli = parser()
    cli.set_defaults(device="cuda", batch_size=1, causal=True, sequences=[128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
                     widths=[16, 32, 64, 128], precisions=["float32", "bfloat16"])
    cli.add_argument("--triton-backward", action="store_true")
    args = cli.parse_args()
    args.triton_bench = torch.device(args.device).type == "cuda"
    if args.triton_bench:
        from .flash_triton import FlashAttentionTriton

        if args.triton_backward:
            from .flash_triton_backward import FlashAttentionTritonBackward

            fused = FlashAttentionTritonBackward
        else:
            fused = FlashAttentionTriton
    else:
        if args.triton_backward:
            cli.error("--triton-backward requires CUDA")
        fused = FlashAttentionPyTorch
    impls = {"eager": pytorch_attention, fused.__name__: fused.apply}
    print(json.dumps(sweep(args, impls), indent=2))


if __name__ == "__main__":
    main()
