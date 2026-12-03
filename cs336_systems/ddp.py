"""Data parallelism with an explicit gradient synchronization boundary."""

import torch
import torch.distributed as dist
from torch import nn


class NaiveDDP(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        with torch.no_grad():
            for tensor in (*module.parameters(), *module.buffers()):
                dist.broadcast(tensor, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        if self.world_size == 1:
            return
        for parameter in self.module.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(self.world_size)


class FlatDDP(NaiveDDP):
    """Pack gradients of the same device and dtype into one collective."""

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        if self.world_size == 1:
            return
        by_type = {}
        for parameter in self.module.parameters():
            if parameter.grad is not None:
                gradient = parameter.grad
                by_type.setdefault((gradient.device, gradient.dtype), []).append(gradient)
        for gradients in by_type.values():
            packed = torch.cat([gradient.reshape(-1) for gradient in gradients])
            dist.all_reduce(packed)
            packed.div_(self.world_size)
            for gradient, reduced in zip(gradients, packed.split([g.numel() for g in gradients]), strict=True):
                gradient.copy_(reduced.view(gradient.shape))


class OverlapDDP(NaiveDDP):
    """Start each collective as soon as autograd has accumulated its leaf gradient."""

    def __init__(self, module):
        super().__init__(module)
        self.pending = []
        if self.world_size > 1:
            for parameter in self.module.parameters():
                if parameter.requires_grad:
                    parameter.register_post_accumulate_grad_hook(self._launch)

    @torch.no_grad()
    def _launch(self, parameter):
        gradient = parameter.grad
        if not gradient.is_contiguous():
            gradient = gradient.contiguous()
            parameter.grad = gradient
        self.pending.append((dist.all_reduce(gradient, async_op=True), gradient))

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        for handle, gradient in self.pending:
            handle.wait()
            gradient.div_(self.world_size)
        self.pending.clear()
