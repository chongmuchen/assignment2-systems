"""Time the bundled Transformer on generated tokens."""

import argparse
import json
import statistics
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

from .checkpointing import checkpoint_layers, checkpoint_prefix, checkpoint_sublayers

MODEL_SIZES = {
    "debug": (64, 192, 2, 4),
    "small": (768, 3072, 12, 12),
    "medium": (1024, 4096, 24, 16),
    "large": (1280, 5120, 36, 20),
    "xl": (2560, 10240, 32, 32),
    "10b": (4608, 12288, 50, 36),
}


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class CheckpointTransformer(BasicsTransformerLM):
    def forward(self, token_ids):
        hidden = self.token_embeddings(token_ids)
        if torch.is_grad_enabled() and self.checkpoint_prefix:
            hidden = checkpoint_prefix(self.layers, hidden)
        elif torch.is_grad_enabled() and self.checkpoint_sublayers:
            hidden = checkpoint_sublayers(self.layers, hidden)
        elif torch.is_grad_enabled():
            hidden = checkpoint_layers(self.layers, hidden, chunk=self.checkpoint_chunk, recursive=self.recursive_checkpoint)
        else:
            for layer in self.layers:
                hidden = layer(hidden)
        return self.lm_head(self.ln_final(hidden))


def make_model(args, device):
    defaults = dict(zip(("d_model", "d_ff", "num_layers", "num_heads"), MODEL_SIZES[args.size], strict=True))
    config = {key: getattr(args, key) if getattr(args, key) is not None else value for key, value in defaults.items()}
    with torch.device(device):
        model_type = CheckpointTransformer if args.checkpoint_chunk or args.recursive_checkpoint or args.checkpoint_sublayers or args.checkpoint_prefix else BasicsTransformerLM
        model = model_type(vocab_size=args.vocab_size, context_length=args.context, **config)
    if isinstance(model, CheckpointTransformer):
        model.checkpoint_chunk = args.checkpoint_chunk
        model.checkpoint_sublayers = args.checkpoint_sublayers
        model.checkpoint_prefix = args.checkpoint_prefix
        model.recursive_checkpoint = args.recursive_checkpoint
    return model


def make_training_step(model, optimizer, inputs, targets, device, args, *, region=nullcontext):
    parameter_storages = set()
    if args.saved_activations:
        parameter_storages = {tensor.untyped_storage().data_ptr() for tensor in (*model.parameters(), *model.buffers())}

    def step():
        recorded = {}
        optimizer.zero_grad(set_to_none=True)
        synchronize(device)
        started = previous = perf_counter()
        autocast = torch.autocast(device.type, dtype=torch.bfloat16) if args.bf16 else nullcontext()
        storages = {}

        def record_saved(tensor):
            storage = tensor.untyped_storage()
            key = storage.data_ptr()
            if key not in parameter_storages:
                storages[key] = storage.nbytes()
            return tensor

        saved = torch.autograd.graph.saved_tensors_hooks(record_saved, lambda tensor: tensor) if args.saved_activations else nullcontext()
        with region("forward"), torch.set_grad_enabled(args.mode != "forward"), autocast, saved:
            logits = model(inputs)
        recorded["retained_before_backward_bytes"] = sum(storages.values()) if args.saved_activations else None
        synchronize(device)
        current = perf_counter()
        recorded["forward"] = current - previous
        previous = current

        if args.mode != "forward":
            with region("loss_backward"):
                loss = cross_entropy(logits.float(), targets)
                loss.backward()
            synchronize(device)
            current = perf_counter()
            recorded["loss_backward"] = current - previous
            previous = current
        if args.mode == "train":
            with region("optimizer"):
                optimizer.step()
            synchronize(device)
            current = perf_counter()
            recorded["optimizer"] = current - previous
        recorded["step"] = current - started
        return recorded

    return step


def run(args, *, instrumentation=None, region=nullcontext):
    if args.warmup < 0 or min(args.steps, args.batch_size, args.context, args.vocab_size) < 1:
        raise ValueError("steps, shape, and vocabulary must be positive; warmup must be nonnegative")
    if sum(bool(value) for value in (args.checkpoint_chunk, args.recursive_checkpoint, args.checkpoint_sublayers, args.checkpoint_prefix)) > 1:
        raise ValueError("choose a single checkpointing strategy")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model = make_model(args, device)
    if args.compile_backend:
        model = torch.compile(model, backend=args.compile_backend)
    optimizer = AdamW(model.parameters(), lr=1e-4)
    inputs, targets = torch.randint(args.vocab_size, (2, args.batch_size, args.context), device=device)
    step = make_training_step(model, optimizer, inputs, targets, device, args, region=region)
    with instrumentation(model) if instrumentation else nullcontext():
        for _ in range(args.warmup):
            step()
        memory_profile = args.memory_snapshot
        if memory_profile and device.type != "cuda":
            raise ValueError("the CUDA allocation snapshot requires --device cuda")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if memory_profile:
            torch.cuda.memory._record_memory_history(max_entries=1_000_000)
        try:
            with region("measured"):
                rows = [step() for _ in range(args.steps)]
        finally:
            if memory_profile:
                try:
                    memory_profile.parent.mkdir(parents=True, exist_ok=True)
                    torch.cuda.memory._dump_snapshot(str(memory_profile))
                finally:
                    torch.cuda.memory._record_memory_history(enabled=None)
    return {
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "mps_final_allocated_bytes": torch.mps.current_allocated_memory() if device.type == "mps" else None,
        "device": str(device),
        "model": model.config,
        "batch_size": args.batch_size,
        "mode": args.mode,
        "checkpoint_chunk": args.checkpoint_chunk,
        "recursive_checkpoint": args.recursive_checkpoint,
        "checkpoint_sublayers": args.checkpoint_sublayers,
        "checkpoint_prefix": args.checkpoint_prefix,
        "retained_before_backward_bytes": rows[-1]["retained_before_backward_bytes"],
        "precision": "bf16 autocast" if args.bf16 else "fp32",
        "warmup": args.warmup,
        "steps": args.steps,
        "milliseconds": {
            key: {"mean": 1000 * statistics.mean(values), "stdev": 1000 * statistics.pstdev(values)}
            for key in rows[0]
            if key != "retained_before_backward_bytes" and (values := [row[key] for row in rows])
        },
    }


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--size", choices=MODEL_SIZES, default="debug")
    cli.add_argument("--mode", choices=("forward", "forward-backward", "train"), default="train")
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--context", type=int, default=512)
    cli.add_argument("--vocab-size", type=int, default=10000)
    cli.add_argument("--warmup", type=int, default=5)
    cli.add_argument("--steps", type=int, default=10)
    cli.add_argument("--compile-backend", help="torch.compile backend, for example inductor")
    cli.add_argument("--checkpoint-chunk", type=int, default=0)
    cli.add_argument("--recursive-checkpoint", action="store_true")
    cli.add_argument("--checkpoint-sublayers", action="store_true")
    cli.add_argument("--checkpoint-prefix", action="store_true")
    cli.add_argument("--saved-activations", action="store_true", help="count unique non-parameter storage retained by the forward pass")
    cli.add_argument("--memory-snapshot", type=Path, help="CUDA allocation history for memory_viz")
    cli.add_argument("--bf16", action="store_true", help="run the forward pass under BF16 autocast")
    cli.add_argument("--seed", type=int, default=42)
    for name in ("d-model", "d-ff", "num-layers", "num-heads"):
        cli.add_argument(f"--{name}", type=int)
    return cli


def main():
    print(json.dumps(run(parser().parse_args()), indent=2))


if __name__ == "__main__":
    main()
