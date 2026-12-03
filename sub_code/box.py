from __future__ import annotations

import heapq
from dataclasses import dataclass
from math import gcd, prod
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

MAX_SWAPS = 6
KERNEL_SOURCE = Path(__file__).resolve().parent / "box.cu"
_extension = None


@dataclass(frozen=True)
class Swap:
    d_pre: int
    rows: int
    cols: int
    d_post: int
    bytes_moved: int


@dataclass(frozen=True)
class Plan:
    swaps: tuple[Swap, ...]
    elements: int
    elem_bytes: int

    @property
    def moved_ratio(self) -> float:
        return sum(swap.bytes_moved for swap in self.swaps) / (2 * self.elements * self.elem_bytes)


def swap_between(axes, shape, i, j, k, elem_bytes):
    sizes = [shape[axis] for axis in axes]
    rows, cols = prod(sizes[i:j]), prod(sizes[j:k])
    d_pre, d_post = prod(sizes[:i]), prod(sizes[k:])
    moved_cells = rows * cols - (gcd(rows - 1, cols - 1) + 1)
    if moved_cells == 0:
        return None
    after = axes[:i] + axes[j:k] + axes[i:j] + axes[k:]
    return after, Swap(d_pre, rows, cols, d_post, 2 * elem_bytes * d_pre * moved_cells * d_post)


def plan_permute(shape, perm, elem_bytes=4, max_swaps=MAX_SWAPS) -> Plan | None:
    shape, perm = tuple(shape), tuple(perm)
    rank = len(shape)
    start = tuple(range(rank))
    cost = {start: 0}
    previous = {}
    frontier = [(0, start)]
    while frontier:
        current_cost, axes = heapq.heappop(frontier)
        if current_cost != cost[axes]:
            continue
        if axes == perm:
            break
        for i in range(rank - 1):
            for j in range(i + 1, rank):
                for k in range(j + 1, rank + 1):
                    step = swap_between(axes, shape, i, j, k, elem_bytes)
                    if step is None:
                        continue
                    after, swap = step
                    new_cost = current_cost + swap.bytes_moved
                    if new_cost < cost.get(after, float("inf")):
                        cost[after] = new_cost
                        previous[after] = (axes, swap)
                        heapq.heappush(frontier, (new_cost, after))
    if perm not in cost:
        return None
    swaps = []
    axes = perm
    while axes != start:
        axes, swap = previous[axes]
        swaps.append(swap)
    if len(swaps) > max_swaps:
        return None
    return Plan(tuple(reversed(swaps)), prod(shape), elem_bytes)


def apply_plan(tensor: torch.Tensor, plan: Plan) -> None:
    global _extension
    if _extension is None:
        _extension = load(name="box_transpose", sources=[str(KERNEL_SOURCE)], extra_cuda_cflags=["-O3"])
    for swap in plan.swaps:
        _extension.box_swap(tensor, swap.d_pre, swap.rows, swap.cols, swap.d_post)
