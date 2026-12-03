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


def make_ddp_model(model, variant):
    if variant == "naive":
        return NaiveDDP(model)
    if variant == "flat":
        return FlatDDP(model)
    if variant == "overlap":
        return OverlapDDP(model)
    raise ValueError(f"Unknown variant: {variant}")


def worker(rank, world, args, rendezvous, output):
    device = init_process_group(rank, world, args.backend, rendezvous)
    try:
        torch.manual_seed(args.seed + rank)
        model = make_ddp_model(make_model(args, device), args.variant)
        optimizer = AdamW(model.parameters(), lr=1e-4)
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
                timings.append({"step": stop - start, "gradient_wait": gradients_synced - gradients_ready})
        rows = collect_rows(timings)
        if rank == 0:
            Path(output).write_text(json.dumps(summarize(rows)))
    finally:
        dist.destroy_process_group()


def main():
    cli = parser()
    cli.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    cli.add_argument("--world-size", type=int, default=2)
    cli.add_argument("--variant", choices=("naive", "flat", "overlap"), default="naive")
    args = cli.parse_args()
    if min(args.steps, args.world_size, args.batch_size, args.context, args.vocab_size) < 1 or args.warmup < 0:
        cli.error("positive steps and shapes, and nonnegative warmup, are required")
    with TemporaryDirectory() as folder:
        rendezvous, output = Path(folder) / "store", Path(folder) / "output.json"
        mp.spawn(worker, args=(args.world_size, args, rendezvous, output), nprocs=args.world_size, join=True)
        timing = json.loads(output.read_text())
    print(json.dumps({"backend": args.backend, "variant": args.variant, "world_size": args.world_size, **timing}, indent=2))


if __name__ == "__main__":
    main()
