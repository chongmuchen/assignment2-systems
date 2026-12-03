"""Layer-group and recursive activation checkpointing."""

from contextlib import nullcontext

import torch
from torch.utils.checkpoint import checkpoint


def checkpoint_layers(layers, hidden, *, chunk=0, recursive=False):
    if chunk < 0 or (chunk and recursive):
        raise ValueError("choose either a positive chunk size or recursive checkpointing")

    def apply_range(x, start, end):
        for index in range(start, end):
            x = layers[index](x)
        return x

    def apply_tree(x, start, end):
        if end - start <= 1:
            return apply_range(x, start, end)
        middle = (start + end) // 2
        x = checkpoint(lambda value: apply_tree(value, start, middle), x, use_reentrant=False)
        return apply_tree(x, middle, end)

    if recursive:
        return apply_tree(hidden, 0, len(layers))
    if not chunk:
        return apply_range(hidden, 0, len(layers))
    for start in range(0, len(layers), chunk):
        end = min(start + chunk, len(layers))
        hidden = checkpoint(lambda x, start=start, end=end: apply_range(x, start, end), hidden, use_reentrant=False)
    return hidden


def checkpoint_sublayers(layers, hidden):
    """Checkpoint each attention and feed-forward residual sublayer independently."""
    for layer in layers:
        def attention(x, layer=layer):
            return x + layer.attn(layer.ln1(x))

        def feed_forward(x, layer=layer):
            return x + layer.ffn(layer.ln2(x))

        hidden = checkpoint(attention, hidden, use_reentrant=False)
        hidden = checkpoint(feed_forward, hidden, use_reentrant=False)
    return hidden


class _RecomputePrefix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, layers, *parameters):
        ctx.layers = layers
        ctx.parameter_positions = {id(parameter): index for index, parameter in enumerate(parameters)}
        ctx.device_type = hidden.device.type
        ctx.autocast_dtype = torch.get_autocast_dtype(ctx.device_type) if torch.is_autocast_enabled(ctx.device_type) else None
        ctx.save_for_backward(hidden, *parameters)
        for layer in layers:
            hidden = layer(hidden)
        return hidden

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        original, *parameters = ctx.saved_tensors
        parameter_grads = [None] * len(parameters)
        autocast = torch.autocast(ctx.device_type, dtype=ctx.autocast_dtype) if ctx.autocast_dtype is not None else nullcontext()
        with autocast:
            for index in range(len(ctx.layers) - 1, -1, -1):
                with torch.no_grad():
                    hidden = original.detach()
                    for previous in range(index):
                        hidden = ctx.layers[previous](hidden)
                hidden = hidden.detach().requires_grad_(True)
                layer = ctx.layers[index]
                local = tuple(parameter for parameter in layer.parameters() if parameter.requires_grad)
                with torch.enable_grad():
                    result = layer(hidden)
                grad, *local_grads = torch.autograd.grad(result, (hidden, *local), grad, allow_unused=True)
                for parameter, derivative in zip(local, local_grads, strict=True):
                    if derivative is None:
                        continue
                    position = ctx.parameter_positions[id(parameter)]
                    if parameter_grads[position] is None:
                        parameter_grads[position] = derivative
                    else:
                        parameter_grads[position].add_(derivative)
        return grad, None, *parameter_grads


def checkpoint_prefix(layers, hidden):
    """Recompute deterministic layer prefixes to retain only one input activation."""
    parameters = tuple(parameter for parameter in layers.parameters() if parameter.requires_grad)
    return _RecomputePrefix.apply(hidden, layers, *parameters)
