"""Compare local Transformer data parallelism and gradient communication costs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

from .benchmark import make_model, parser, synchronize
from .communication import collect_rows, init_process_group, summarize
from .ddp import FlatDDP, NaiveDDP, OverlapDDP


from .fsdp import FSDP
from .sharded_optimizer import ShardedOptimizer


def make_ddp_model(model, variant, compute_dtype=None):
    if variant == "naive":
        return NaiveDDP(model)
    if variant == "flat":
        return FlatDDP(model)
    if variant == "overlap":
        return OverlapDDP(model)
    if variant == "fsdp":
        return FSDP(model, compute_dtype)
    raise ValueError(f"Unknown variant: {variant}")


def worker(rank, world, args, rendezvous, output):
    device = init_process_group(rank, world, args.backend, rendezvous)
    try:
        torch.manual_seed(args.seed + rank)
        model = make_ddp_model(make_model(args, device), args.variant, torch.bfloat16 if args.bf16 else None)
        if args.shard_optimizer:
            optimizer = ShardedOptimizer(model.parameters(), AdamW, lr=1e-4)
        else:
            optimizer = AdamW(model.parameters(), lr=1e-4)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        inputs, labels = torch.randint(args.vocab_size, (2, args.batch_size, args.context), device=device)
        timings = []
        for step in range(args.warmup + args.steps):
            optimizer.zero_grad(set_to_none=True)
            dist.barrier()
            synchronize(device)
            start = perf_counter()
            cross_entropy(model(inputs).float(), labels).backward()
            synchronize(device)
            gradients_ready = perf_counter()
            model.finish_gradient_synchronization()
            synchronize(device)
            gradients_synced = perf_counter()
            optimizer.step()
            synchronize(device)
            stop = perf_counter()
            if step >= args.warmup:
                timings.append({"step": stop - start, "gradient_wait": gradients_synced - gradients_ready, "optimizer": stop - gradients_synced})
        rows = collect_rows(timings)
        if rank == 0:
            result = summarize(rows)
            result["rank0_optimizer_state_bytes"] = sum(
                value.numel() * value.element_size()
                for state in optimizer.state.values() for value in state.values() if isinstance(value, torch.Tensor)
            )
            result["rank0_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            Path(output).write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def main():
    cli = parser()
    cli.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    cli.add_argument("--world-size", type=int, default=2)
    cli.add_argument("--variant", choices=("naive", "flat", "overlap", "fsdp"), default="naive")
    cli.add_argument("--shard-optimizer", action="store_true")
    args = cli.parse_args()
    if args.variant == "fsdp" and args.shard_optimizer:
        cli.error("FSDP already shards locally updated parameters")
    if args.bf16 and args.variant != "fsdp":
        cli.error("distributed --bf16 selects the FSDP compute and communication dtype")
    if min(args.steps, args.world_size, args.batch_size, args.context, args.vocab_size) < 1 or args.warmup < 0:
        cli.error("positive steps and shapes, and nonnegative warmup, are required")
    with TemporaryDirectory() as folder:
        rendezvous, output = Path(folder) / "store", Path(folder) / "output.json"
        mp.spawn(worker, args=(args.world_size, args, rendezvous, output), nprocs=args.world_size, join=True)
        timing = json.loads(output.read_text())
    print(json.dumps({"backend": args.backend, "variant": args.variant, "world_size": args.world_size, **timing}, indent=2))


if __name__ == "__main__":
    main()
