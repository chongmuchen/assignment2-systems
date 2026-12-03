"""Numerically verify the tiled backward or compile its CUDA kernels offline."""

import argparse
import json

import torch


@torch.no_grad()
def tiled_reference(q, k, v, output, lse, grad, causal, tile=32):
    dq, dk, dv = [torch.zeros_like(tensor) for tensor in (q, k, v)]
    scale = q.size(-1) ** -0.5
    row_correction = (output * grad).sum(dim=-1, keepdim=True)
    for query_start in range(0, q.size(-2), tile):
        i = slice(query_start, query_start + tile)
        query_positions = torch.arange(query_start, min(i.stop, q.size(-2)), device=q.device)
        for key_start in range(0, k.size(-2), tile):
            j = slice(key_start, key_start + tile)
            key_positions = torch.arange(key_start, min(j.stop, k.size(-2)), device=k.device)
            scores = (q[..., i, :] @ k[..., j, :].transpose(-1, -2)) * scale
            if causal:
                scores.masked_fill_(query_positions[:, None] < key_positions[None, :], -torch.inf)
            probability = (scores - lse[..., i, None]).exp()
            grad_scores = probability * (grad[..., i, :] @ v[..., j, :].transpose(-1, -2) - row_correction[..., i, :])
            dq[..., i, :].add_(grad_scores @ k[..., j, :], alpha=scale)
            dk[..., j, :].add_(grad_scores.transpose(-1, -2) @ q[..., i, :], alpha=scale)
            dv[..., j, :].add_(probability.transpose(-1, -2) @ grad[..., i, :])
    return dq, dk, dv


def verify(device):
    if device == "cuda":
        from .flash_triton_backward import FlashAttentionTritonBackward

    maximum = 0.0
    cases = 0
    torch.manual_seed(42)
    for nq, nk, d in ((33, 65, 16), (65, 33, 24), (128, 128, 64)):
        for causal in (False, True):
            inputs = [
                torch.randn(2, length, d, device=device, requires_grad=True)
                for length in (nq, nk, nk)
            ]
            q, k, v = inputs
            upstream = torch.randn_like(q)
            scores = (q @ k.transpose(-1, -2)) * (d ** -0.5)
            if causal:
                q_positions = torch.arange(nq, device=device)
                k_positions = torch.arange(nk, device=device)
                scores = scores.masked_fill(q_positions[:, None] < k_positions[None, :], -torch.inf)
            output = scores.softmax(-1) @ v
            grads = torch.autograd.grad(output, inputs, upstream)
            if device == "cuda":
                tiled_output = FlashAttentionTritonBackward.apply(*inputs, causal)
                actual = torch.autograd.grad(tiled_output, inputs, upstream)
                torch.testing.assert_close(tiled_output, output, atol=3e-4, rtol=3e-4)
            else:
                actual = tiled_reference(q, k, v, output, scores.logsumexp(-1), upstream, causal)
            for grad_actual, grad_expected in zip(actual, grads, strict=True):
                torch.testing.assert_close(grad_actual, grad_expected, atol=4e-4, rtol=4e-4)
                maximum = max(maximum, (grad_actual - grad_expected).abs().max().item())
            cases += 1
    return {"device": device, "implementation": "triton" if device == "cuda" else "torch tile equations",
            "cases": cases, "maximum_absolute_gradient_error": maximum}


def compile_offline(arch):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from .flash_triton import flash_forward
    from .flash_triton_backward import correction_kernel, grad_key_value_kernel, grad_query_kernel

    target = GPUTarget("cuda", arch, 32)
    checked = []
    for data_type in ("fp32", "bf16"):
        for causal in (False, True):
            configurations = (
                (flash_forward, {"HEAD": 64, "D": 64, "Q_TILE": 32, "K_TILE": 32, "SCALE": 0.125, "CAUSAL": causal}),
                (correction_kernel, {"WIDTH": 64, "D": 64, "TILE": 32}),
                (grad_query_kernel, {"WIDTH": 64, "D": 64, "TILE": 32, "SCALE": 0.125, "CAUSAL": causal}),
                (grad_key_value_kernel, {"WIDTH": 64, "D": 64, "TILE": 32, "SCALE": 0.125, "CAUSAL": causal}),
            )
            for kernel, constants in configurations:
                signature = {
                    name: "*fp32" if name in ("Lse", "Correction", "LogSumExp")
                    else f"*{data_type}" if name[0].isupper()
                    else "i32"
                    for name in kernel.arg_names if name not in constants
                }
                code = triton.compile(ASTSource(kernel, signature=signature, constexprs=constants), target=target)
                checked.append({"kernel": kernel.__name__, "dtype": data_type, "causal": causal, "ptx_bytes": len(code.asm["ptx"])})
    return {"architecture": arch, "compiled": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compile-arch", type=int, help="compile an explicit CUDA architecture, for example 100")
    args = parser.parse_args()
    result = verify(args.device) if args.compile_arch is None else compile_offline(args.compile_arch)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
