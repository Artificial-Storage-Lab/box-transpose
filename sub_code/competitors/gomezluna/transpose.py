from __future__ import annotations

from math import prod
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from decomposition import plan_nd

HERE = Path(__file__).resolve().parent
MAX_PACKED_WIDTH = 256

_kernels = None


def _load_kernels():
    global _kernels
    if _kernels is None:
        build_dir = HERE / "_build"
        build_dir.mkdir(exist_ok=True)
        _kernels = load(
            name="gomezluna_nd_kernel",
            sources=[str(HERE / "kernel.cu")],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _kernels


def run_stage(flat: torch.Tensor, batch: int, P: int, Q: int, W: int, mode: str) -> int:
    kernels = _load_kernels()
    if mode == "bs":
        kernels.bs(flat, batch, P, Q, W)
        return 0
    else:
        n_words = batch * ((P * Q + 31) // 32)
        done = torch.zeros(n_words, dtype=torch.int32, device=flat.device)
        if W <= MAX_PACKED_WIDTH:
            kernels.pttwac_packed(flat, done, batch, P, Q, W)
        else:
            kernels.pttwac(flat, done, batch, P, Q, W)
        return n_words * 4


PAD_CHUNK = 1 << 18


def peak_elements(p: dict) -> int:
    cur = list(p["shape"])
    peak = prod(cur)
    for group in p["swap_groups"]:
        k = group["k"]
        for stage in group["stages"]:
            if stage[4] == "pad":
                cur[k], cur[k + 1] = stage[5][0], stage[5][1]
                peak = max(peak, prod(cur))
        cur[k], cur[k + 1] = group["P_final"], group["Q_final"]
        peak = max(peak, prod(cur))
    return peak


def _pad_inplace(buf: torch.Tensor, cur_shape: list[int], k: int, P_pad: int, Q_pad: int) -> None:
    batch = prod(cur_shape[:k]) if k > 0 else 1
    P, Q = cur_shape[k], cur_shape[k + 1]
    W = prod(cur_shape[k + 2:]) if k + 2 < len(cur_shape) else 1
    QW, QpW = Q * W, Q_pad * W
    total = batch * P * QW

    if (P_pad, Q_pad) != (P, Q):
        for lo in range(((total - 1) // PAD_CHUNK) * PAD_CHUNK, -1, -PAD_CHUNK):
            hi = min(lo + PAD_CHUNK, total)
            vals = buf[lo:hi].clone()
            idx = torch.arange(lo, hi, device=buf.device, dtype=torch.int64)
            block = idx.div(QW, rounding_mode="floor")
            off = idx - block * QW
            b = block.div(P, rounding_mode="floor")
            dst = (b * P_pad + (block - b * P)) * QpW + off
            buf[dst] = vals
    cur_shape[k], cur_shape[k + 1] = P_pad, Q_pad


def transpose_nd(data: torch.Tensor, p: dict) -> tuple[torch.Tensor, list[int], int, int]:
    cur_shape = list(p["shape"])
    elem_bytes = data.element_size()
    n = data.numel()

    peak = peak_elements(p)
    pad_overhead_bytes = (peak - n) * elem_bytes
    if peak > n:
        buf = torch.empty(peak, dtype=data.dtype, device=data.device)
        buf[:n] = data.view(-1)
    else:
        buf = data.view(-1)
    peak_aux = 0

    for group in p["swap_groups"]:
        k = group["k"]
        for stage in group["stages"]:
            batch, P, Q, W, mode, extra = stage
            if mode == "pad":
                P_pad, Q_pad, stage_k = extra
                assert stage_k == k
                _pad_inplace(buf, cur_shape, k, P_pad, Q_pad)
            else:
                aux = run_stage(buf, batch, P, Q, W, mode)
                peak_aux = max(peak_aux, aux)
        cur_shape[k], cur_shape[k + 1] = group["P_final"], group["Q_final"]

    return buf[:prod(cur_shape)], cur_shape, peak_aux, pad_overhead_bytes


def permute_nd(tensor: torch.Tensor, perm: list[int]) -> tuple[torch.Tensor, dict]:
    shape = list(tensor.shape)
    p = plan_nd(shape, perm)
    buf = tensor.contiguous().view(-1).clone()
    out_buf, cur_shape, aux_bytes, pad_bytes = transpose_nd(buf, p)
    padded = out_buf.view(cur_shape)
    target = p["target_shape"]
    result = padded[tuple(slice(0, s) for s in target)]
    return result, {"plan": p, "aux_bytes": aux_bytes, "pad_overhead_bytes": pad_bytes}
