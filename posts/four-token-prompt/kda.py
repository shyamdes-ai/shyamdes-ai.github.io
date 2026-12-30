import torch
from minimal import inputs, row_sum
from vllm.models.glm5next.amd.ops.third_party.kda.kernels import (
    chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra as kernel,
)

# Skip the variable-length heuristic and the autotuner, leaving the stock JIT function.
jit = kernel.fn.fn
q = inputs()
k = torch.ones_like(q)
g = torch.zeros_like(q, dtype=torch.float32)
beta = torch.ones(16, device="cuda")
lengths = torch.tensor([0, 16], dtype=torch.int32, device="cuda")
chunks = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")
scale = 128**-0.5


def run(warps):
    a, aqk = torch.zeros((2, 16, 64), device="cuda")
    jit[(1, 1, 1)](
        q, k, g, beta, a, aqk, scale, lengths, chunks, 16,
        H=1, K=128, BT=64, BC=16, BK=128, IS_VARLEN=True, num_warps=warps,
    )
    return aqk[0, 0].item()


for warps in (1, 2, 4, 8):
    # Unit keys and zero gates make Aqk[0, 0] the scaled sum of the first query.
    sums = torch.empty(16, device="cuda")
    row_sum[(1,)](q, sums, num_warps=warps)
    result = run(warps)
    assert result == run(warps)
    assert result == (sums[0] * scale).item()
    print(f"{warps} warps, Aqk[0, 0] = {result:.12g}, row sum = {sums[0].item():.12g}")
