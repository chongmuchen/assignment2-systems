"""Benchmark a full FSDP training step with tiled attention and chunked logits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import MethodType

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import cross_entropy
from torch.utils.checkpoint import checkpoint

from .benchmark import synchronize
from .checkpointing import checkpoint_layers
from .communication import collect_rows, init_process_group, summarize
from .flash import FlashAttentionPyTorch
from .fsdp import FSDP


def replace_attention(layer, attention):
    def forward(module, x, token_positions=None):
        q, k, v = [
            project(x).unflatten(-1, (module.num_heads, module.d_k)).transpose(-2, -3)
            for project in (module.q_proj, module.k_proj, module.v_proj)
        ]
        if module.positional_encoder is not None:
            if token_positions is not None:
                token_positions = token_positions.unsqueeze(-2)
            q = module.positional_encoder(q, token_positions).to(v.dtype)
            k = module.positional_encoder(k, token_positions).to(v.dtype)
        result = attention(q, k, v, True)
        return module.output_proj(result.transpose(-2, -3).flatten(-2))

    layer.forward = MethodType(forward, layer)


class LeaderboardTransformer(BasicsTransformerLM):
    def forward(self, tokens, targets=None, *, checkpoint_chunk=0, loss_chunk=0):
        hidden = checkpoint_layers(self.layers, self.token_embeddings(tokens), chunk=checkpoint_chunk)
        hidden = self.ln_final(hidden)
        if targets is None:
            return self.lm_head(hidden)

        hidden = hidden.flatten(0, -2)
        targets = targets.flatten()
        if not loss_chunk:
            return cross_entropy(self.lm_head(hidden).float(), targets)

        def chunk_loss(values, labels):
            return cross_entropy(self.lm_head(values).float(), labels) * labels.numel()

        chunks = zip(hidden.split(loss_chunk), targets.split(loss_chunk), strict=True)
        return sum(checkpoint(chunk_loss, values, labels, use_reentrant=False) for values, labels in chunks) / targets.numel()


def worker(rank, world, args, rendezvous, output):
    device = init_process_group(rank, world, args.backend, rendezvous)
    try:
        if device.type == "cuda":
            from .flash_triton import FlashAttentionTriton

            attention, compute_dtype = FlashAttentionTriton.apply, torch.bfloat16
        else:
            attention, compute_dtype = FlashAttentionPyTorch.apply, None
        torch.manual_seed(42 + rank)
        with torch.device(device):
            model = LeaderboardTransformer(
                vocab_size=args.vocab_size, context_length=args.context, d_model=args.d_model,
                d_ff=args.d_ff, num_heads=args.num_heads, num_layers=args.num_layers,
            )
        for block in model.layers:
            replace_attention(block.attn, attention)
        fsdp = FSDP(model, compute_dtype)
        optimizer = AdamW(fsdp.parameters(), lr=1e-4)
        tokens, labels = torch.randint(args.vocab_size, (2, args.local_batch_size, args.context), device=device)
        rows = []
        final_loss = None
        for iteration in range(args.warmup + args.steps):
            optimizer.zero_grad(set_to_none=True)
            dist.barrier()
            synchronize(device)
            start = perf_counter()
            loss = fsdp(tokens, labels, checkpoint_chunk=args.checkpoint_chunk, loss_chunk=args.loss_chunk)
            loss.backward()
            fsdp.finish_gradient_synchronization()
            optimizer.step()
            synchronize(device)
            elapsed = perf_counter() - start
            if iteration >= args.warmup:
                rows.append({"training_step": elapsed})
            final_loss = loss.detach()
        results = summarize(collect_rows(rows))
        if rank == 0:
            Path(output).write_text(json.dumps({"timing": results, "rank0_final_loss": final_loss.item()}))
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("short", "b200"), default="short")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--local-batch-size", type=int, default=1)
    args = parser.parse_args()
    if min(args.steps, args.world_size, args.local_batch_size) < 1 or args.warmup < 0:
        parser.error("positive steps, worker count and batch size are required; warmup can be zero")
    if args.profile == "b200":
        args.backend = "nccl"
        args.context, args.vocab_size, args.d_model, args.d_ff, args.num_layers, args.num_heads = (32768, 151936, 4096, 11008, 34, 32)
        args.checkpoint_chunk, args.loss_chunk = 1, 256
    else:
        args.backend = "gloo"
        args.context, args.vocab_size, args.d_model, args.d_ff, args.num_layers, args.num_heads = (32, 512, 64, 192, 2, 4)
        args.checkpoint_chunk, args.loss_chunk = 1, 16
    with TemporaryDirectory() as folder:
        rendezvous, output = Path(folder) / "store", Path(folder) / "output.json"
        mp.spawn(worker, args=(args.world_size, args, rendezvous, output), nprocs=args.world_size, join=True)
        result = json.loads(output.read_text())
    print(json.dumps({"config": vars(args), **result}, indent=2))


if __name__ == "__main__":
    main()
