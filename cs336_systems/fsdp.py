"""Shard matrix weights, materialize layer weights temporarily, and reduce their gradients."""

from contextlib import nullcontext
from dataclasses import dataclass
from types import MethodType

import torch
import torch.distributed as dist
from cs336_basics.model import Embedding, Linear
from torch import nn


@dataclass
class _Shard:
    parameter: nn.Parameter
    shape: torch.Size
    numel: int
    compute_dtype: torch.dtype


class _ShardedLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, master, gathered, owner, shard, embedding, padding_idx):
        ctx.owner = owner
        ctx.shard = shard
        ctx.embedding = embedding
        ctx.padding_idx = padding_idx
        ctx.save_for_backward(inputs)
        if embedding:
            return gathered[inputs]
        return inputs.to(gathered.dtype) @ gathered.T

    @staticmethod
    def backward(ctx, grad_output):
        (inputs,) = ctx.saved_tensors
        owner, shard = ctx.owner, ctx.shard
        grad_input = None
        if not ctx.embedding and ctx.needs_input_grad[0]:
            weight = owner._full_weight(shard)
            grad_input = (grad_output @ weight).to(inputs.dtype)
        if ctx.needs_input_grad[1]:
            d_out = grad_output.reshape(-1, grad_output.size(-1))
            if ctx.embedding:
                full_grad = grad_output.new_zeros(shard.shape)
                indices = inputs.reshape(-1)
                if ctx.padding_idx is not None:
                    allowed = indices != ctx.padding_idx
                    indices, d_out = indices[allowed], d_out[allowed]
                full_grad.index_add_(0, indices, d_out)
            else:
                x = inputs.reshape(-1, inputs.size(-1)).to(grad_output.dtype)
                full_grad = d_out.T @ x
            owner._reduce_gradient(shard, full_grad)
        return grad_input, None, None, None, None, None, None


class FSDP(nn.Module):
    """Wrap a module containing custom or PyTorch linear and embedding layers.

    All ranks must execute matching layer and backward order. The full CPU gradient is
    reduced by Gloo as a portability path; NCCL uses reduce-scatter into each master shard.
    """

    def __init__(self, module, compute_dtype=None):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.backend = dist.get_backend()
        first_parameter = next(module.parameters(), None)
        self._device_type = first_parameter.device.type if first_parameter is not None else "cpu"
        self._compute_dtype = compute_dtype
        self._shards = {}
        self._replicated = []
        self._pending_gradients = []
        self._prefetch = None
        self._current_order = []
        self._expected_order = []
        original_shards = {}
        with torch.no_grad():
            if self.world_size > 1:
                for value in (*module.parameters(), *module.buffers()):
                    dist.broadcast(value, src=0)
            for layer in module.modules():
                if not isinstance(layer, (Embedding, Linear, nn.Embedding, nn.Linear)):
                    continue
                original = layer.weight
                shard = original_shards.get(id(original))
                if shard is None:
                    flat = original.detach().float().reshape(-1)
                    width = (flat.numel() + self.world_size - 1) // self.world_size
                    start = self.rank * width
                    actual = flat[start : start + width]
                    local = flat.new_zeros(width)
                    local[: actual.numel()].copy_(actual)
                    shard = _Shard(nn.Parameter(local, requires_grad=original.requires_grad), original.shape,
                                   original.numel(), compute_dtype or original.dtype)
                    original_shards[id(original)] = shard
                    self._shards[shard.parameter] = shard
                layer.weight = shard.parameter
                self._patch_layer(layer, shard)
                self._expected_order.append(layer)
        self._replicated = [parameter for parameter in module.parameters() if parameter not in self._shards]

    def _patch_layer(self, layer, shard):
        embedding = isinstance(layer, (Embedding, nn.Embedding))
        if isinstance(layer, nn.Embedding) and (layer.max_norm is not None or layer.scale_grad_by_freq or layer.sparse):
            raise ValueError("sharded nn.Embedding supports dense gradients without max_norm or gradient frequency scaling")

        def forward(layer, inputs):
            gathered = self._forward_weight(layer, shard)
            output = _ShardedLayer.apply(inputs, layer.weight, gathered, self, shard, embedding, getattr(layer, "padding_idx", None))
            bias = getattr(layer, "bias", None)
            return output if bias is None else output + bias.to(output.dtype)

        layer.forward = MethodType(forward, layer)

    def _start_gather(self, shard, dtype):
        local = shard.parameter.detach().to(dtype).contiguous()
        if self.world_size == 1:
            return local, None, None
        full = local.new_empty(local.numel() * self.world_size)
        work = dist.all_gather_into_tensor(full, local, async_op=True)
        return full, work, local

    @staticmethod
    def _finish_gather(shard, delivery):
        full, work, _local = delivery
        if work is not None:
            work.wait()
        return full[: shard.numel].view(shard.shape)

    def _full_weight(self, shard):
        return self._finish_gather(shard, self._start_gather(shard, shard.compute_dtype))

    def _forward_weight(self, layer, shard):
        previous = self._prefetch
        self._prefetch = None
        if previous is not None:
            expected, delivery = previous
            prefetched = self._finish_gather(self._shards[expected.weight], delivery)
            weight = prefetched if expected is layer else self._full_weight(shard)
        else:
            weight = self._full_weight(shard)
        index = len(self._current_order)
        self._current_order.append(layer)
        if index + 1 < len(self._expected_order) and layer is self._expected_order[index]:
            following = self._expected_order[index + 1]
            next_shard = self._shards[following.weight]
            self._prefetch = (following, self._start_gather(next_shard, next_shard.compute_dtype))
        return weight

    def _reduce_gradient(self, shard, full_gradient):
        flat = full_gradient.reshape(-1).float().contiguous()
        width = shard.parameter.numel()
        if flat.numel() != width * self.world_size:
            flat = torch.nn.functional.pad(flat, (0, width * self.world_size - flat.numel()))
        if self.world_size == 1:
            output, work = flat, None
        elif self.backend == "nccl":
            output = flat.new_empty(width)
            work = dist.reduce_scatter_tensor(output, flat, async_op=True)
        else:
            output = flat.narrow(0, self.rank * width, width)
            work = dist.all_reduce(flat, async_op=True)
        self._pending_gradients.append((shard.parameter, output, work, flat))
        if len(self._pending_gradients) > 2:
            # Retain at most two full gradient buffers while communication catches up.
            self._finalize_reduction(self._pending_gradients.pop(0))

    def forward(self, *inputs, **kwargs):
        self._current_order = []
        autocast = nullcontext()
        if self._compute_dtype in (torch.float16, torch.bfloat16):
            autocast = torch.autocast(self._device_type, dtype=self._compute_dtype, cache_enabled=False)
        try:
            with autocast:
                return self.module(*inputs, **kwargs)
        finally:
            if self._prefetch is not None:
                layer, delivery = self._prefetch
                self._finish_gather(self._shards[layer.weight], delivery)
                self._prefetch = None
            self._expected_order = self._current_order

    @torch.no_grad()
    def _finalize_reduction(self, pending):
        parameter, gradient, work, _allocation = pending
        if work is not None:
            work.wait()
        averaged = gradient / self.world_size
        if parameter.grad is None:
            parameter.grad = averaged
        else:
            parameter.grad.add_(averaged)

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        for pending in self._pending_gradients:
            self._finalize_reduction(pending)
        self._pending_gradients.clear()
        if self.world_size > 1:
            for parameter in self._replicated:
                if parameter.grad is not None:
                    dist.all_reduce(parameter.grad)
                    parameter.grad.div_(self.world_size)

    @torch.no_grad()
    def gather_full_params(self):
        result = {}
        for name, parameter in self.module.named_parameters():
            shard = self._shards.get(parameter)
            if shard is None:
                result[name] = parameter.detach().clone()
            else:
                result[name] = self._finish_gather(shard, self._start_gather(shard, torch.float32))
        return result
