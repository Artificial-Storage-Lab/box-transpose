from __future__ import annotations

import random
import time
from math import prod
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from gkkleaders import gkkleaders
from decomposition import classify, fuse_groups, group_remap, plan_swaps

HERE = Path(__file__).resolve().parent

_kernels = None


def _load_kernels():
    global _kernels
    if _kernels is None:
        build_dir = HERE / "_build"
        build_dir.mkdir(exist_ok=True)
        _kernels = load(
            name="gustavson_nd_kernel",
            sources=[str(HERE / "kernel.cu")],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _kernels


def run_gkkleaders(m: int, n: int):
    Mg, Ng = n, m
    t0 = time.perf_counter()
    S, lengths = gkkleaders(Mg, Ng)
    gkk_time_s = time.perf_counter() - t0
    return Mg, Ng, Mg * Ng - 1, S, lengths, gkk_time_s


def max_segments_per_cycle(block: dict, budget_bytes: int | None) -> int | None:
    if budget_bytes is None:
        return None
    return max(1, budget_bytes // (3 * 8 + block["W"] * 4))


def split_into_segments(Ng: int, q: int, S: set, lengths: dict, target_segments: int,
                        include_fixed: bool = False, max_per_cycle: int | None = None):
    nontrivial = [(s, lengths[s]) for s in S if lengths[s] > 1]
    total_len = sum(ell for _, ell in nontrivial) or 1

    seg_s, seg_len, seg_pred, cycle_first_index = [], [], [], []
    for s, ell in nontrivial:
        p = max(1, min(ell, round(target_segments * ell / total_len)))
        if max_per_cycle is not None:
            p = max(1, min(p, max_per_cycle))
        xs = sorted(random.Random(s).sample(range(ell), p)) if p < ell else list(range(ell))
        s_list = [pow(Ng, x, q) * s % q for x in xs]
        base = len(seg_s)
        cycle_first_index.append(base)
        for i in range(p):
            prev_x = xs[i - 1] if i > 0 else xs[-1] - ell
            length_i = xs[i] - prev_x
            pred_local = (i - 1) % p
            seg_s.append(s_list[i])
            seg_len.append(length_i)
            seg_pred.append(base + pred_local)

    if include_fixed:
        for s in sorted(x for x in S if lengths[x] == 1):
            cycle_first_index.append(len(seg_s))
            seg_s.append(s)
            seg_len.append(1)
            seg_pred.append(len(seg_s) - 1)
    return seg_s, seg_len, seg_pred, cycle_first_index


def plan_batches(n_segments: int, cycle_first_index: list[int], max_segments: int | None):
    if max_segments is None or max_segments >= n_segments:
        return [(0, n_segments)]
    bounds = list(cycle_first_index) + [n_segments]
    batches = []
    lo = 0
    for i in range(len(cycle_first_index)):
        if bounds[i + 1] - lo > max_segments and bounds[i] > lo:
            batches.append((lo, bounds[i]))
            lo = bounds[i]
    if lo < n_segments:
        batches.append((lo, n_segments))
    return batches


def segment_bytes(block: dict) -> int:
    return 3 * 8 + block["batch"] * block["W"] * 4


def tile_for_budget(block: dict, n_segments: int, budget_bytes: int | None):
    batch, W = block["batch"], block["W"]
    if budget_bytes is None:
        return n_segments, batch
    one_seg_one_batch = 3 * 8 + W * 4
    max_segments = max(1, min(n_segments, budget_bytes // one_seg_one_batch))
    carry_room = budget_bytes - max_segments * 3 * 8
    per_batch = max_segments * W * 4
    batch_tile = max(1, min(batch, carry_room // per_batch if per_batch else batch))
    return max_segments, batch_tile


def apply_square_block(flat: torch.Tensor, block: dict) -> int:
    kernels = _load_kernels()
    kernels.square_swap(flat, block["batch"], block["M"], block["W"])
    return 0


def stage_segments(seg_s, seg_len, seg_pred):
    return (torch.tensor(seg_s, dtype=torch.int64),
            torch.tensor(seg_len, dtype=torch.int64),
            torch.tensor(seg_pred, dtype=torch.int64))


def apply_block(flat: torch.Tensor, block: dict, seg_s, seg_len, seg_pred,
                cycle_first_index, Mg: int, q: int, budget_bytes: int | None = None,
                remap: dict | None = None, staged=None) -> int:
    remap = remap or {"dim": [], "src": [], "dst": []}
    rmap_dim = torch.tensor(remap["dim"], dtype=torch.int64)
    rmap_src = torch.tensor(remap["src"], dtype=torch.int64)
    rmap_dst = torch.tensor(remap["dst"], dtype=torch.int64)

    n_segments = len(seg_s)
    batch, W = block["batch"], block["W"]
    if n_segments == 0 or batch == 0:
        return 0
    kernels = _load_kernels()
    dev = flat.device

    max_segments, batch_tile = tile_for_budget(block, n_segments, budget_bytes)
    batches = plan_batches(n_segments, cycle_first_index,
                           None if budget_bytes is None else max_segments)

    host_s, host_len, host_pred = staged if staged is not None else\
        stage_segments(seg_s, seg_len, seg_pred)

    MN = q + 1
    peak_bytes = 0
    for lo, hi in batches:
        count = hi - lo
        seg_s_t = host_s[lo:hi].to(dev)
        seg_len_t = host_len[lo:hi].to(dev)
        seg_pred_t = (host_pred[lo:hi] - lo).to(dev)

        for b0 in range(0, batch, batch_tile):
            nb = min(batch_tile, batch - b0)
            B = torch.empty(count * nb * W, dtype=torch.float32, device=dev)
            kernels.gather(flat, seg_s_t, B, count, nb, MN, W, b0)
            kernels.shift(flat, seg_s_t, seg_len_t, seg_pred_t, B, Mg, q, count, nb, W,
                          rmap_dim, rmap_src, rmap_dst, b0)
            peak_bytes = max(peak_bytes, count * (3 * 8 + nb * W * 4))
            del B

        del seg_s_t, seg_len_t, seg_pred_t

    return peak_bytes


def transpose_inplace(data: torch.Tensor, shape: list[int], perm: list[int],
                       target_segments: int, budget_bytes: int | None = None) -> dict:
    groups = fuse_groups(plan_swaps(shape, perm))

    flat = data.view(-1)
    total_gkk_time_s = 0.0
    total_aux_bytes = 0
    total_n_segments = 0
    n_square_blocks = 0

    for group in groups:
        block = group[0]
        if block["square"]:
            total_aux_bytes = max(total_aux_bytes, apply_square_block(flat, block))
            n_square_blocks += 1
            continue
        Mg, Ng, q, S, lengths, gkk_time_s = run_gkkleaders(block["M"], block["N"])
        remap = group_remap(group)
        seg_s, seg_len, seg_pred, cycle_first_index = split_into_segments(
            Ng, q, S, lengths, target_segments, include_fixed=bool(remap["dim"]))
        aux_bytes = apply_block(flat, block, seg_s, seg_len, seg_pred,
                                cycle_first_index, Mg, q, budget_bytes, remap)
        total_gkk_time_s += gkk_time_s
        total_aux_bytes = max(total_aux_bytes, aux_bytes)
        total_n_segments += len(seg_s)

    return {"gkk_time_s": total_gkk_time_s, "n_segments": total_n_segments,
            "aux_bytes": total_aux_bytes, "passes": len(groups),
            "n_swaps": sum(len(g) for g in groups),
            "n_blocks": len(groups), "n_square_blocks": n_square_blocks,
            "single_pass": classify(shape, perm)["applicable"]}
