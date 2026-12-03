"""CUDA FlashAttention with Triton forward and a recomputed backward."""

import torch
import triton
import triton.language as tl

from .flash import FlashAttentionPyTorch


@triton.jit
def flash_forward(
    Q, K, V, Output, LogSumExp, n_queries, n_keys, stride_qb, stride_kb, stride_vb,
    stride_qq, stride_qd, stride_kk, stride_kd, stride_vk, stride_vd,
    HEAD: tl.constexpr, D: tl.constexpr, Q_TILE: tl.constexpr, K_TILE: tl.constexpr,
    SCALE: tl.constexpr, CAUSAL: tl.constexpr,
):
    query_tile = tl.program_id(0)
    batch = tl.program_id(1)
    q_start = query_tile * Q_TILE
    query = tl.make_block_ptr(
        Q + batch * stride_qb, (n_queries, HEAD), (stride_qq, stride_qd),
        (q_start, 0), (Q_TILE, D), (1, 0),
    )
    key = tl.make_block_ptr(
        K + batch * stride_kb, (n_keys, HEAD), (stride_kk, stride_kd),
        (0, 0), (K_TILE, D), (1, 0),
    )
    value = tl.make_block_ptr(
        V + batch * stride_vb, (n_keys, HEAD), (stride_vk, stride_vd),
        (0, 0), (K_TILE, D), (1, 0),
    )
    queries = tl.load(query, boundary_check=(0, 1), padding_option="zero")
    positions = q_start + tl.arange(0, Q_TILE)
    maximum = tl.full((Q_TILE,), -float("inf"), tl.float32)
    normalizer = tl.full((Q_TILE,), 0.0, tl.float32)
    accumulator = tl.full((Q_TILE, D), 0.0, tl.float32)
    limit = tl.minimum(n_keys, q_start + Q_TILE) if CAUSAL else n_keys

    for tile in range(tl.cdiv(limit, K_TILE)):
        keys = tl.load(key, boundary_check=(0, 1), padding_option="zero")
        values = tl.load(value, boundary_check=(0, 1), padding_option="zero")
        key_positions = tile * K_TILE + tl.arange(0, K_TILE)
        scores = tl.dot(queries, tl.trans(keys), input_precision="ieee") * SCALE
        allowed = key_positions[None, :] < n_keys
        if CAUSAL:
            allowed = allowed & (positions[:, None] >= key_positions[None, :])
        scores = tl.where(allowed, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        previous_weight = tl.exp(maximum - next_max)
        probabilities = tl.exp(scores - next_max[:, None])
        normalizer = previous_weight * normalizer + tl.sum(probabilities, axis=1)
        accumulator = tl.dot(
            probabilities.to(values.dtype), values,
            acc=accumulator * previous_weight[:, None], input_precision="ieee",
        )
        maximum = next_max
        key = tl.advance(key, (K_TILE, 0))
        value = tl.advance(value, (K_TILE, 0))

    features = tl.arange(0, D)
    output = accumulator / normalizer[:, None]
    tl.store(
        Output + ((batch * n_queries + positions[:, None]) * HEAD + features[None, :]),
        output, mask=(positions[:, None] < n_queries) & (features[None, :] < HEAD),
    )
    tl.store(LogSumExp + batch * n_queries + positions, maximum + tl.log(normalizer), mask=positions < n_queries)


class FlashAttentionTriton(FlashAttentionPyTorch):
    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        if not q.is_cuda:
            raise ValueError("Triton FlashAttention requires CUDA tensors")
        if q.size(-1) != k.size(-1) or q.size(-1) != v.size(-1):
            raise ValueError("Triton kernel uses the same query, key, and value feature width")
        width = q.size(-1)
        queries, keys = q.size(-2), k.size(-2)
        q_flat = q.reshape(-1, queries, width)
        k_flat = k.reshape(-1, keys, width)
        v_flat = v.reshape(-1, keys, width)
        output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        tile = 32
        flash_forward[(triton.cdiv(queries, tile), q_flat.size(0))](
            q_flat, k_flat, v_flat, output, lse, queries, keys,
            q_flat.stride(0), k_flat.stride(0), v_flat.stride(0),
            *q_flat.stride()[1:], *k_flat.stride()[1:], *v_flat.stride()[1:],
            width, max(16, triton.next_power_of_2(width)), tile, tile, width ** -0.5, is_causal,
        )
        ctx.save_for_backward(q, k, v, output, lse)
        ctx.is_causal = is_causal
        return output
