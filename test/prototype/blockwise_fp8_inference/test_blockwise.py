# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from packaging import version

triton = pytest.importorskip("triton", reason="Triton required to run this test")

from torchao.prototype.blockwise_fp8_inference.kernels import fp8_blockwise_act_quant
from torchao.quantization.quantize_.workflows.float8.kernels import _blockwise_fp8_gemm
from torchao.utils import is_sm_at_least_90

BLOCKWISE_SIZE_MNK = [
    (2, 512, 128),
    (3, 2048, 2048),
    (4, 3584, 640),
    (13, 8704, 8576),
    (26, 18944, 1664),
    (67, 6656, 1408),
]


def _weight_quant_reference(w: torch.Tensor, block_size: int, dtype: torch.dtype):
    # Eager reference for block_size x block_size blockwise fp8 weight quant,
    # matching the semantics used by _blockwise_fp8_gemm's b/b_scale operands.
    n, k = w.shape
    wr = w.reshape(n // block_size, block_size, k // block_size, block_size)
    s = wr.abs().amax(dim=(1, 3), keepdim=True).float() / 448.0
    w_q = (wr / s).to(dtype).reshape(n, k)
    return w_q, s.reshape(n // block_size, k // block_size)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    version.parse(triton.__version__) < version.parse("3.3.0"),
    reason="Triton version < 3.3.0, test skipped",
)
@pytest.mark.skipif(not is_sm_at_least_90(), reason="Requires CUDA capability >= 9.0")
@pytest.mark.parametrize("M, N, K", BLOCKWISE_SIZE_MNK)
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_blockwise_fp8_gemm(M, N, K, dtype):
    A = torch.randn(M, K).cuda()
    B = torch.randn(N, K).cuda()
    C = A @ B.T
    A_q, A_s = fp8_blockwise_act_quant(A, dtype=dtype)
    B_q, B_s = _weight_quant_reference(B, block_size=128, dtype=dtype)
    C_q = _blockwise_fp8_gemm(A_q, A_s, B_q, B_s)
    assert C_q.dtype == torch.bfloat16, "unsupported"
    error = torch.linalg.vector_norm(C - C_q) / torch.linalg.vector_norm(C)
    print(f"Relative Error: {error.item():.6f}")

    assert error < 0.1, "Quantize gemm error is too high"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    version.parse(triton.__version__) < version.parse("3.3.0"),
    reason="Triton version < 3.3.0, test skipped",
)
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0) < (8, 9)
    or torch.cuda.get_device_properties(0).total_memory < 8 * 1024**3,
    reason="Requires CUDA capability >= 8.9 and >= 8 GB memory",
)
@pytest.mark.parametrize(
    "M, N, K",
    [
        # Output offset overflow: M * N >= 2**31
        (65537, 32768, 128),
        # Activation offset overflow: M * K >= 2**31
        (262145, 128, 8192),
    ],
)
def test_blockwise_fp8_gemm_int64_offsets(M, N, K):
    """Regression test for int32 offset overflow in blockwise_fp8_gemm_kernel (#5203)."""
    block_size = 128
    a = torch.ones((M, K), device="cuda", dtype=torch.float8_e4m3fn)
    a[-1] = 2.0
    b = torch.ones((N, K), device="cuda", dtype=torch.float8_e4m3fn)
    a_s = torch.ones((M, K // block_size), device="cuda", dtype=torch.float32)
    b_s = torch.ones(
        (N // block_size, K // block_size), device="cuda", dtype=torch.float32
    )

    c = _blockwise_fp8_gemm(a, a_s, b, b_s, block_size)
    torch.cuda.synchronize()

    assert c.shape == (M, N)
    assert c.dtype == torch.bfloat16
    # Verify both the first row and the final row past the 2**31 element boundary.
    assert c[0, 0].item() == float(K)
    assert c[-1, 0].item() == float(2 * K)
    assert c[-1, -1].item() == float(2 * K)
