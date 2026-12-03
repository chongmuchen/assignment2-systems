"""Replicate weights while partitioning the optimizer's FP32 state by parameter."""

import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    def __init__(self, params, optimizer_cls, **kwargs):
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self._owned_groups = []
        self._owners = {}
        self.local = None
        super().__init__(params, kwargs)
        self.local = optimizer_cls(self._owned_groups, **kwargs)
        self.state = self.local.state
        self._copy_group_options(self.local.param_groups, self.param_groups)

    @staticmethod
    def _copy_group_options(source, target):
        for orig, dest in zip(source, target, strict=True):
            dest.update((key, value) for key, value in orig.items() if key != "params")

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        owned = []
        for parameter in group["params"]:
            owner = len(self._owners) % self.world_size
            self._owners[parameter] = owner
            if owner == self.rank:
                owned.append(parameter)
        local_group = {**group, "params": owned}
        if self.local is None:
            self._owned_groups.append(local_group)
        else:
            self._copy_group_options(self.param_groups[:-1], self.local.param_groups)
            self.local.add_param_group(local_group)
            self._copy_group_options(self.local.param_groups, self.param_groups)

    def step(self, closure=None, **kwargs):
        self._copy_group_options(self.param_groups, self.local.param_groups)
        result = self.local.step(closure=closure, **kwargs) if closure is not None else self.local.step(**kwargs)
        if self.world_size > 1:
            with torch.no_grad():
                for parameter, owner in self._owners.items():
                    dist.broadcast(parameter, src=owner)
        return result

    def state_dict(self):
        self._copy_group_options(self.param_groups, self.local.param_groups)
        return {"rank": self.rank, "world_size": self.world_size, "local": self.local.state_dict()}

    def load_state_dict(self, state_dict):
        if (state_dict["rank"], state_dict["world_size"]) != (self.rank, self.world_size):
            raise ValueError("load each optimizer checkpoint on the same rank and world size")
        self.local.load_state_dict(state_dict["local"])
        self.state = self.local.state
        self._copy_group_options(self.local.param_groups, self.param_groups)
