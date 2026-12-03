"""Tiled online softmax and the recomputed FlashAttention backward equations."""

import torch


def _accumulation_type(tensor):
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _causal_mask(scores, query_positions):
    key_positions = torch.arange(scores.size(-1), device=scores.device)
    return scores.masked_fill(query_positions[:, None] < key_positions[None, :], -torch.inf)


def online_forward(q, k, v, is_causal, tile=32):
    dtype = _accumulation_type(q)
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    scale = q.size(-1) ** -0.5
    values, normalizers = [], []

    for query_start in range(0, q.size(-2), tile):
        query = q[..., query_start : query_start + tile, :]
        max_score = query.new_full(query.shape[:-1], -torch.inf)
        denominator = torch.zeros_like(max_score)
        numerator = query.new_zeros((*query.shape[:-1], v.size(-1)))
        query_positions = torch.arange(query_start, query_start + query.size(-2), device=q.device)
        key_limit = min(k.size(-2), query_start + tile) if is_causal else k.size(-2)
        for key_start in range(0, key_limit, tile):
            key = k[..., key_start : key_start + tile, :]
            value = v[..., key_start : key_start + tile, :]
            scores = (query @ key.transpose(-1, -2)) * scale
            if is_causal:
                scores = _causal_mask(scores, query_positions - key_start)
            next_max = torch.maximum(max_score, scores.amax(dim=-1))
            old_scale = (max_score - next_max).exp()
            weights = (scores - next_max.unsqueeze(-1)).exp()
            denominator = denominator * old_scale + weights.sum(dim=-1)
            numerator = numerator * old_scale.unsqueeze(-1) + weights @ value
            max_score = next_max
        values.append(numerator / denominator.unsqueeze(-1))
        normalizers.append(max_score + denominator.log())
    return torch.cat(values, dim=-2), torch.cat(normalizers, dim=-1)


def _backward_block(q, k, v, out, grad, lse, query_positions, causal):
    scale = q.size(-1) ** -0.5
    scores = (q @ k.transpose(-1, -2)) * scale
    if causal:
        scores = _causal_mask(scores, query_positions)
    probabilities = (scores - lse.unsqueeze(-1)).exp()
    correction = (out * grad).sum(dim=-1, keepdim=True)
    grad_scores = probabilities * (grad @ v.transpose(-1, -2) - correction) * scale
    return grad_scores @ k, grad_scores.transpose(-1, -2) @ q, probabilities.transpose(-1, -2) @ grad


_compiled_backward = None


def recompute_backward(q, k, v, out, grad, lse, causal):
    global _compiled_backward
    operation = _backward_block
    if q.is_cuda:
        if _compiled_backward is None:
            _compiled_backward = torch.compile(_backward_block)
        operation = _compiled_backward

    dtype = _accumulation_type(q)
    qf, kf, vf, outf, gradf = (tensor.to(dtype) for tensor in (q, k, v, out, grad))
    query_grads = []
    dk, dv = torch.zeros_like(kf), torch.zeros_like(vf)
    for start in range(0, q.size(-2), 128):
        end = min(start + 128, q.size(-2))
        positions = torch.arange(start, end, device=q.device)
        dq_tile, dk_tile, dv_tile = operation(
            qf[..., start:end, :], kf, vf, outf[..., start:end, :], gradf[..., start:end, :],
            lse[..., start:end], positions, causal,
        )
        query_grads.append(dq_tile)
        dk.add_(dk_tile)
        dv.add_(dv_tile)
    return torch.cat(query_grads, dim=-2).to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


class FlashAttentionPyTorch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        output, lse = online_forward(q, k, v, is_causal)
        ctx.save_for_backward(q, k, v, output, lse)
        ctx.is_causal = is_causal
        return output.to(q.dtype)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse = ctx.saved_tensors
        results = recompute_backward(q, k, v, out, grad, lse, ctx.is_causal)
        return (*results, None)[: len(ctx.needs_input_grad)]
