"""Two-pass Triton FlashAttention backward without atomics."""

import torch
import triton
import triton.language as tl

from .flash_triton import FlashAttentionTriton


@triton.jit
def _matrix_tile(pointer, batch, rows, columns, length, WIDTH: tl.constexpr):
    offsets = (batch * length + rows[:, None]) * WIDTH + columns[None, :]
    valid = (rows[:, None] < length) & (columns[None, :] < WIDTH)
    return tl.load(pointer + offsets, valid, other=0)


@triton.jit
def _probability_grad(q, k, v, grad, lse, correction, q_pos, k_pos,
                      n_query, n_key, SCALE: tl.constexpr, CAUSAL: tl.constexpr):
    valid = (q_pos[:, None] < n_query) & (k_pos[None, :] < n_key)
    if CAUSAL:
        valid &= q_pos[:, None] >= k_pos[None, :]
    scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
    probabilities = tl.exp(tl.where(valid, scores, -float("inf")) - lse[:, None])
    grad_probabilities = tl.dot(grad, tl.trans(v), input_precision="ieee")
    grad_scores = probabilities * (grad_probabilities - correction[:, None])
    return probabilities, grad_scores


@triton.jit
def correction_kernel(Output, Grad, Correction, n_query, WIDTH: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr):
    batch = tl.program_id(1)
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    features = tl.arange(0, D)
    output = _matrix_tile(Output, batch, rows, features, n_query, WIDTH).to(tl.float32)
    grad = _matrix_tile(Grad, batch, rows, features, n_query, WIDTH).to(tl.float32)
    tl.store(Correction + batch * n_query + rows, tl.sum(output * grad, axis=1), rows < n_query)


@triton.jit
def grad_query_kernel(Q, K, V, Grad, Lse, Correction, DQ, n_query, n_key,
                      WIDTH: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr,
                      SCALE: tl.constexpr, CAUSAL: tl.constexpr):
    batch = tl.program_id(1)
    query_start = tl.program_id(0) * TILE
    queries = query_start + tl.arange(0, TILE)
    features = tl.arange(0, D)
    query = _matrix_tile(Q, batch, queries, features, n_query, WIDTH)
    grad = _matrix_tile(Grad, batch, queries, features, n_query, WIDTH)
    lse = tl.load(Lse + batch * n_query + queries, queries < n_query, other=0)
    correction = tl.load(Correction + batch * n_query + queries, queries < n_query, other=0)
    acc = tl.full((TILE, D), 0.0, tl.float32)
    limit = tl.minimum(n_key, query_start + TILE) if CAUSAL else n_key

    for key_tile in range(tl.cdiv(limit, TILE)):
        keys = key_tile * TILE + tl.arange(0, TILE)
        key = _matrix_tile(K, batch, keys, features, n_key, WIDTH)
        value = _matrix_tile(V, batch, keys, features, n_key, WIDTH)
        _, grad_scores = _probability_grad(query, key, value, grad, lse, correction, queries, keys,
                                          n_query, n_key, SCALE, CAUSAL)
        acc = tl.dot(grad_scores.to(key.dtype), key, acc=acc, input_precision="ieee")

    offsets = (batch * n_query + queries[:, None]) * WIDTH + features[None, :]
    valid = (queries[:, None] < n_query) & (features[None, :] < WIDTH)
    tl.store(DQ + offsets, acc * SCALE, valid)


@triton.jit
def grad_key_value_kernel(Q, K, V, Grad, Lse, Correction, DK, DV, n_query, n_key,
                          WIDTH: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr,
                          SCALE: tl.constexpr, CAUSAL: tl.constexpr):
    batch = tl.program_id(1)
    key_tile = tl.program_id(0)
    keys = key_tile * TILE + tl.arange(0, TILE)
    features = tl.arange(0, D)
    key = _matrix_tile(K, batch, keys, features, n_key, WIDTH)
    value = _matrix_tile(V, batch, keys, features, n_key, WIDTH)
    key_acc = tl.full((TILE, D), 0.0, tl.float32)
    value_acc = tl.full((TILE, D), 0.0, tl.float32)
    first = key_tile if CAUSAL else 0

    for query_tile in range(first, tl.cdiv(n_query, TILE)):
        queries = query_tile * TILE + tl.arange(0, TILE)
        query = _matrix_tile(Q, batch, queries, features, n_query, WIDTH)
        grad = _matrix_tile(Grad, batch, queries, features, n_query, WIDTH)
        lse = tl.load(Lse + batch * n_query + queries, queries < n_query, other=0)
        correction = tl.load(Correction + batch * n_query + queries, queries < n_query, other=0)
        probabilities, grad_scores = _probability_grad(query, key, value, grad, lse, correction,
                                                       queries, keys, n_query, n_key, SCALE, CAUSAL)
        key_acc = tl.dot(tl.trans(grad_scores).to(query.dtype), query, acc=key_acc, input_precision="ieee")
        value_acc = tl.dot(tl.trans(probabilities).to(grad.dtype), grad, acc=value_acc, input_precision="ieee")

    offsets = (batch * n_key + keys[:, None]) * WIDTH + features[None, :]
    valid = (keys[:, None] < n_key) & (features[None, :] < WIDTH)
    tl.store(DK + offsets, key_acc * SCALE, valid)
    tl.store(DV + offsets, value_acc, valid)


class FlashAttentionTritonBackward(FlashAttentionTriton):
    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse = ctx.saved_tensors
        width = q.size(-1)
        n_query, n_key = q.size(-2), k.size(-2)
        batch = q.numel() // (n_query * width)
        q_c, k_c, v_c, out_c, grad_c, lse_c = [tensor.contiguous() for tensor in (q, k, v, out, grad, lse)]
        dq, dk, dv = [torch.empty_like(tensor) for tensor in (q_c, k_c, v_c)]
        correction = torch.empty_like(lse_c)
        tile = 32
        d = max(16, triton.next_power_of_2(width))
        q_grid = triton.cdiv(n_query, tile), batch
        k_grid = triton.cdiv(n_key, tile), batch
        correction_kernel[q_grid](out_c, grad_c, correction, n_query, width, d, tile)
        inputs = (q_c, k_c, v_c, grad_c, lse_c, correction)
        config = (n_query, n_key, width, d, tile, width ** -0.5, ctx.is_causal)
        grad_query_kernel[q_grid](*inputs, dq, *config)
        grad_key_value_kernel[k_grid](*inputs, dk, dv, *config)
        return (dq, dk, dv, None)[: len(ctx.needs_input_grad)]
