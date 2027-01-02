"""Compare the same KDA prefill after fresh tuning on a short first batch."""
import itertools
import sys

import torch
from vllm.models.glm5next.amd.ops.third_party.kda.kernels import (
    chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra as kernel,
    chunk_kda_with_fused_gate,
)


def prefill(*lengths):
    # The same draw order and shapes as the issue's repro.py.
    rng = torch.Generator(device="cuda").manual_seed(0)
    tokens = sum(lengths)

    def randn(*shape):
        return torch.randn(*shape, generator=rng, device="cuda")

    return chunk_kda_with_fused_gate(
        q=randn(1, tokens, 16, 128).bfloat16(),
        k=randn(1, tokens, 16, 128).bfloat16(),
        v=randn(1, tokens, 16, 128).bfloat16(),
        raw_g=randn(1, tokens, 16, 128).bfloat16(),
        beta=randn(1, tokens, 16).sigmoid(),
        A_log=torch.rand(1, 1, 16, 1, generator=rng, device="cuda") * 2.7,
        g_bias=randn(16 * 128) * 0.1,
        initial_state=torch.zeros(len(lengths), 16, 128, 128, device="cuda"),
        cu_seqlens=torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device="cuda"),
        output_final_state=True, use_qk_l2norm_in_kernel=True,
        safe_gate=True, lower_bound=-5.0, checkpoint_state=None, checkpoint_offsets=None,
    )


tuner = kernel.fn
tuner.cache_results = False  # Avoid loading a prior winner from disk.
tuner.cache.clear()
ref, ref_state = prefill(64, 2600)
print("Reference tuned on 2664 tokens", tuner.best_config.num_warps, "warps")
for n in map(int, sys.argv[1:] or [4] * 10):
    tuner.cache.clear()  # Simulate a new first encounter for this kernel only.
    prefill(n)
    winner = tuner.best_config.num_warps
    timing = tuner.configs_timings
    out, state = prefill(64, 2600)
    assert tuner.configs_timings is timing and tuner.best_config.num_warps == winner
    assert torch.equal(state.view(torch.int32), ref_state.view(torch.int32))
    changed = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
    print("First batch", n, "warps", winner, "changed outputs", changed)
