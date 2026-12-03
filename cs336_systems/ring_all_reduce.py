"""Compare chunked and full-buffer ring all-reduces using point-to-point operations."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .communication import init_process_group


def _exchange(send, receive, left, right, group):
    operations = [
        dist.P2POp(dist.irecv, receive, left, group=group),
        dist.P2POp(dist.isend, send, right, group=group),
    ]
    for work in dist.batch_isend_irecv(operations):
        work.wait()


@torch.no_grad()
def ring_all_reduce(tensor, *, algorithm="chunked", group=None):
    """Sum equally shaped tensors in-place, preserving the input view and its dtype."""
    if algorithm not in ("chunked", "alternate"):
        raise ValueError(f"Unknown ring algorithm: {algorithm}")
    world = dist.get_world_size(group)
    if world == 1 or tensor.numel() == 0:
        return tensor
    rank = dist.get_rank(group)
    left = (rank - 1) % world
    right = (rank + 1) % world
    if group is not None:
        left = dist.get_global_rank(group, left)
        right = dist.get_global_rank(group, right)
    flat = tensor.contiguous().view(-1)
    if algorithm == "alternate":
        outgoing = flat.clone()
        incoming = torch.empty_like(outgoing)
        for _ in range(world - 1):
            _exchange(outgoing, incoming, left, right, group)
            flat.add_(incoming)
            outgoing, incoming = incoming, outgoing
    else:
        width = (flat.numel() + world - 1) // world
        padded = flat.new_zeros(width * world)
        padded[: flat.numel()].copy_(flat)
        chunks = padded.view(world, width)
        incoming = torch.empty_like(chunks[0])
        for step in range(world - 1):
            src = (rank - step - 1) % world
            dst = (rank - step - 2) % world
            _exchange(chunks[src], incoming, left, right, group)
            chunks[dst].add_(incoming)
        for step in range(world - 1):
            src = (rank - step) % world
            dst = (rank - step - 1) % world
            _exchange(chunks[src], chunks[dst], left, right, group)
        flat.copy_(padded[: flat.numel()])
    tensor.copy_(flat.view_as(tensor))
    return tensor


def _worker(rank, world, backend, elements, rendezvous):
    device = init_process_group(rank, world, backend, rendezvous)
    try:
        values = torch.arange(elements, device=device, dtype=torch.float32) * 0.25 + rank
        reference = values.clone()
        dist.all_reduce(reference)
        for algorithm in ("chunked", "alternate"):
            backing = values.new_empty(2 * values.numel())
            candidate = backing[::2]
            candidate.copy_(values)
            ring_all_reduce(candidate, algorithm=algorithm)
            torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--world-sizes", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--elements", type=int, default=17)
    args = parser.parse_args()
    if min(args.world_sizes) < 1 or args.elements < 1:
        parser.error("world size and element count must be positive")
    for world in args.world_sizes:
        with TemporaryDirectory() as folder:
            store = Path(folder) / "store"
            mp.spawn(_worker, args=(world, args.backend, args.elements, store), nprocs=world, join=True)
    print(json.dumps({"backend": args.backend, "world_sizes": args.world_sizes, "elements": args.elements,
                      "exact_match": ["chunked", "alternate"]}, indent=2))


if __name__ == "__main__":
    main()
