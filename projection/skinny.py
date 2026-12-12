"""BF16 small-M projection using FP32 vector products and reductions.

One CTA handles BN output columns, reusing its weight tile across M rows.
The full reduction dimension is resident in registers; no padded tensor-core
M tile, scratch buffer, atomic add, or separate reduction launch is needed.
Dispatch must restrict shapes to numerically/performance-validated plans.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def l40_skinny_gemv(
    X,
    W,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    XS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    columns = tl.program_id(0) * BN + tl.arange(0, BN)
    reduction = tl.arange(0, BK)
    w = tl.load(
        W + columns[:, None] * K + reduction[None, :],
        (columns[:, None] < N) & (reduction[None, :] < K),
        other=0,
    ).to(tl.float32)
    for row in tl.static_range(M):
        x = tl.load(X + row * XS + reduction, reduction < K, other=0).to(tl.float32)
        y = tl.sum(w * x[None, :], axis=1)
        tl.store(Y + row * N + columns, y, columns < N)


def linear(x, weight, bn=4, warps=4):
    assert x.ndim == weight.ndim == 2 and x.shape[1] == weight.shape[1]
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.stride(1) == 1 and weight.is_contiguous()
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    l40_skinny_gemv[(triton.cdiv(n, bn),)](
        x, weight, out, n, k, m, x.stride(0), bn, triton.next_power_of_2(k), num_warps=warps
    )
    return out
