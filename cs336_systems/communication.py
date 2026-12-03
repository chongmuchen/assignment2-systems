"""Benchmark synchronized single-node all-reduce on Gloo or NCCL."""

import argparse
import json
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .benchmark import synchronize


def init_process_group(rank, world_size, backend, rendezvous):
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
        torch.set_num_threads(1)
    dist.init_process_group(backend, init_method=Path(rendezvous).as_uri(), rank=rank, world_size=world_size)
    return device


def collect_rows(local_rows):
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, local_rows)
    return [dict((key, max(row[key] for row in batch)) for key in batch[0]) for batch in zip(*rows, strict=True)]


def summarize(rows):
    return {key: {"median_ms": 1000 * statistics.median(row[key] for row in rows),
                  "mean_ms": 1000 * statistics.mean(row[key] for row in rows)} for key in rows[0]}


def communication_worker(rank, world_size, args, rendezvous, destination):
    device = init_process_group(rank, world_size, args.backend, rendezvous)
    results = []
    try:
        for mib in args.mib:
            tensor = torch.zeros(int(mib * 1024**2) // 4, device=device)
            data = []
            for step in range(args.warmup + args.steps):
                dist.barrier()
                synchronize(device)
                start = perf_counter()
                dist.all_reduce(tensor)
                synchronize(device)
                if step >= args.warmup:
                    data.append({"all_reduce": perf_counter() - start})
            all_rank_data = collect_rows(data)
            if rank == 0:
                results.append({"mib": mib, "world_size": world_size, **summarize(all_rank_data)})
        if rank == 0:
            Path(destination).write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--world-sizes", nargs="+", type=int, default=[2])
    parser.add_argument("--mib", nargs="+", type=float, default=[1, 10])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0 or min(args.world_sizes) < 1 or min(args.mib) * 1024**2 < 4:
        parser.error("positive sizes and steps, and nonnegative warmup, are required")
    all_results = []
    for world in args.world_sizes:
        with TemporaryDirectory() as folder:
            rendezvous, output = Path(folder) / "store", Path(folder) / "output.json"
            mp.spawn(communication_worker, args=(world, args, rendezvous, output), nprocs=world, join=True)
            all_results.extend(json.loads(output.read_text()))
    print(json.dumps({"backend": args.backend, "results": all_results}, indent=2))


if __name__ == "__main__":
    main()
