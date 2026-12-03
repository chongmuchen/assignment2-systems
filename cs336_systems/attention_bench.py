"""Benchmark attention latency and the allocation held just before backward."""

import argparse
import itertools
import json
import statistics
from time import perf_counter

import torch

from .benchmark import synchronize


def pytorch_attention(q, k, v, causal=False):
    scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if causal:
        query_indices = torch.arange(q.shape[-2], device=q.device)
        key_indices = torch.arange(k.shape[-2], device=k.device)
        scores = scores.masked_fill(query_indices[:, None] < key_indices[None, :], -torch.inf)
    return scores.softmax(dim=-1) @ v


def measure(attention, *, sequence, width, dtype, batch_size, device, causal, warmup, steps, triton_bench=False):
    inputs = tuple(torch.randn(batch_size, sequence, width, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    grad_out = torch.randn_like(inputs[0])
    observations = []
    if triton_bench:
        from triton.testing import do_bench
        def forward():
            return attention(*inputs, causal)

        def full():
            return torch.autograd.grad(forward(), inputs, grad_out)

        differentiable_result = forward()
        def backward():
            return torch.autograd.grad(differentiable_result, inputs, grad_out, retain_graph=True)

        return {
            "forward_ms": do_bench(forward),
            "backward_ms": do_bench(backward),
            "forward_backward_ms": do_bench(full),
            "bytes_before_backward": torch.cuda.memory_allocated(device),
        }

    for iteration in range(warmup + steps):
        synchronize(device)
        start = perf_counter()
        out = attention(*inputs, causal)
        synchronize(device)
        forward_done = perf_counter()
        allocated = None
        if device.type == "cuda":
            allocated = torch.cuda.memory_allocated(device)
        elif device.type == "mps":
            allocated = torch.mps.current_allocated_memory()
        torch.autograd.grad(out, inputs, grad_out)
        synchronize(device)
        backward_done = perf_counter()
        if iteration >= warmup:
            observations.append((forward_done - start, backward_done - forward_done, allocated))

    forward = statistics.mean(row[0] for row in observations)
    backward = statistics.mean(row[1] for row in observations)
    return {
        "forward_ms": 1000 * forward,
        "backward_ms": 1000 * backward,
        "forward_backward_ms": 1000 * (forward + backward),
        "bytes_before_backward": observations[-1][2],
    }


def sweep(args, implementations):
    device = torch.device(args.device)
    if min(args.sequences + args.widths + [args.steps, args.batch_size]) < 1 or args.warmup < 0:
        raise ValueError("attention shapes and steps must be positive, warmup must be nonnegative")
    results = []
    for (name, operation), sequence, width, precision in itertools.product(
        implementations.items(), args.sequences, args.widths, args.precisions
    ):
        result = {"implementation": name, "sequence": sequence, "width": width, "precision": precision, "batch_size": args.batch_size}
        try:
            measurements = measure(
                operation, sequence=sequence, width=width, dtype=getattr(torch, precision), batch_size=args.batch_size,
                device=device, causal=args.causal, warmup=args.warmup, steps=args.steps, triton_bench=args.triton_bench,
            )
        except RuntimeError as error:
            if not isinstance(error, torch.OutOfMemoryError) and "out of memory" not in str(error).lower():
                raise
            result["error"] = "out of memory"
        else:
            result.update(measurements)
        if result.get("error") and device.type == "cuda":
            torch.cuda.empty_cache()
        if result.get("error") and device.type == "mps":
            torch.mps.empty_cache()
        results.append(result)
    return results


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--sequences", type=int, nargs="+", default=[64, 128])
    cli.add_argument("--widths", type=int, nargs="+", default=[16, 32])
    cli.add_argument("--precisions", choices=("float32", "bfloat16", "float16"), nargs="+", default=["float32"])
    cli.add_argument("--causal", action="store_true")
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--steps", type=int, default=100)
    cli.add_argument("--compile-backend", help="also measure attention through this torch.compile backend")
    return cli


def main():
    cli = parser()
    cli.set_defaults(triton_bench=False)
    args = cli.parse_args()
    implementations = {"eager": pytorch_attention}
    if args.compile_backend:
        implementations[args.compile_backend] = torch.compile(pytorch_attention, backend=args.compile_backend)
    print(json.dumps(sweep(args, implementations), indent=2))


if __name__ == "__main__":
    main()
