import torch
import triton
import triton.language as tl


@triton.jit
def row_sum(x, out):
    row = tl.arange(0, 16)
    col = tl.arange(0, 128)
    block = tl.load(x + row[:, None] * 128 + col[None, :])
    tl.store(out + row, tl.sum(block.to(tl.float32), axis=1))


def inputs():
    x = torch.zeros((16, 128), device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 1
    x[0, 1] = -1
    x[0, 4] = 2**-24
    return x


if __name__ == "__main__":
    x = inputs()
    for warps in (1, 2, 4, 8):
        results = torch.empty((2, 16), device="cuda", dtype=torch.float32)
        for out in results:
            row_sum[(1,)](x, out, num_warps=warps)
        assert torch.equal(results[0].view(torch.int32), results[1].view(torch.int32))
        print(f"{warps} warps, row zero = {results[0, 0].item():.12g}")
