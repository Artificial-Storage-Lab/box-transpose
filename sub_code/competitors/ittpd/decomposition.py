from __future__ import annotations

from collections import deque
from functools import lru_cache


def _kind(i: int, k: int, r: int) -> str:
    if i == 0 and k == r:
        return "21"
    if i == 0:
        return "213"
    if k == r:
        return "132"
    return "1324"


def decompose_pre(perm: list[int]) -> list[tuple[int, int, int, str]]:
    r = len(perm)
    order = list(range(r))
    target = list(perm)
    ops: list[tuple[int, int, int, str]] = []

    while order != target:
        i = next(t for t in range(r) if order[t] != target[t])
        v = target[i]
        p = order.index(v)
        assert p > i, "first-mismatch invariant violated -- not a valid permutation?"

        L = 1
        while (i + L < r and p + L < r
               and target[i + L] == v + L and order[p + L] == v + L):
            L += 1

        j, k = p, p + L
        ops.append((i, j, k, _kind(i, k, r)))
        order = order[:i] + order[j:k] + order[i:j] + order[k:]

    return ops


def decompose_post(perm: list[int]) -> list[tuple[int, int, int, str]]:
    r = len(perm)
    order = list(range(r))
    target = list(perm)
    ops: list[tuple[int, int, int, str]] = []

    while order != target:
        e = max(t for t in range(r) if order[t] != target[t])
        p = order.index(target[e])
        assert p < e, "last-mismatch invariant violated -- not a valid permutation?"

        L = 1
        while p - L >= 0 and e - L >= 0 and order[p - L] == target[e - L]:
            L += 1

        i, j, k = p - L + 1, p + 1, e + 1
        ops.append((i, j, k, _kind(i, k, r)))
        order = order[:i] + order[j:k] + order[i:j] + order[k:]

    return ops


_OPTIMAL_MAX_RANK = 7


@lru_cache(maxsize=None)
def decompose_optimal(perm: tuple) -> tuple | None:
    r = len(perm)
    if r > _OPTIMAL_MAX_RANK:
        return None
    start, goal = tuple(range(r)), tuple(perm)
    if start == goal:
        return ()

    prev: dict[tuple, tuple] = {start: None}
    frontier = deque([start])
    while frontier:
        s = frontier.popleft()
        for i in range(r):
            for j in range(i + 1, r):
                for k in range(j + 1, r + 1):
                    nxt = s[:i] + s[j:k] + s[i:j] + s[k:]
                    if nxt in prev:
                        continue
                    prev[nxt] = (s, i, j, k)
                    if nxt == goal:
                        ops = []
                        cur = nxt
                        while prev[cur] is not None:
                            s0, a, b, c = prev[cur]
                            ops.append((a, b, c, _kind(a, c, r)))
                            cur = s0
                        return tuple(reversed(ops))
                    frontier.append(nxt)
    return None


def replay(shape: tuple, ops: list, merge_fn=None, target: list | None = None):
    r = len(shape)
    order = list(range(r))
    target = list(target if target is not None else [])
    out = []
    idx = 0
    while idx < len(ops):
        if merge_fn is not None and target and idx < len(ops) - 1 and order != target:
            p = next(t for t in range(r) if order[t] != target[t])
            merged = merge_fn(order, target, p)
            if merged is not None:
                j, k = merged
                cur = [shape[order[t]] for t in range(r)]
                out.append((_prod(cur[:p]), _prod(cur[p:j]), _prod(cur[j:k]), _prod(cur[k:]),
                            _kind(p, k, r)))
                return out

        (i, j, k, kind) = ops[idx]
        cur = [shape[order[t]] for t in range(r)]
        out.append((_prod(cur[:i]), _prod(cur[i:j]), _prod(cur[j:k]), _prod(cur[k:]), kind))
        order = order[:i] + order[j:k] + order[i:j] + order[k:]
        idx += 1
    return out


def _prod(values) -> int:
    total = 1
    for value in values:
        total *= int(value)
    return total


def choose(perm: list[int], shape: tuple | None = None, cost_fn=None,
           merge_fn=None) -> list[tuple[int, int, int, str]]:
    pre = decompose_pre(perm)
    if shape is None or cost_fn is None:
        return pre

    candidates = [pre]
    for extra in (decompose_post(perm), decompose_optimal(tuple(perm))):
        if extra is not None and list(extra) not in [list(c) for c in candidates]:
            candidates.append(list(extra))
    if len(candidates) == 1:
        return pre

    best, best_key = None, None
    for ops in candidates:
        prims = replay(shape, ops, merge_fn, perm)
        costs = [cost_fn(*p) for p in prims]
        nonlin = sum(1 for is_lin, _ in costs if not is_lin)
        aux = max((a for _, a in costs), default=0)
        key = (nonlin, aux, len(prims))
        if best_key is None or key < best_key:
            best, best_key = ops, key
    return best


decompose = decompose_pre


if __name__ == "__main__":
    ops = decompose_pre([3, 4, 2, 0, 1])
    print("pre-order ops (0-indexed i,j,k,kind):", ops)
    assert ops == [(0, 3, 5, "21"), (2, 4, 5, "132")], ops
    print("  matches the paper's pre-order example exactly.")

    ops = decompose_post([2, 4, 3, 0, 1])
    print("post-order ops (0-indexed i,j,k,kind):", ops)
    assert ops == [(0, 2, 5, "21"), (1, 2, 3, "1324")], ops
    print("  matches the paper's post-order example exactly.")


def split_variant(shape: tuple, perm: list[int], axis: int, nb: int):
    r = len(shape)
    if axis < 0 or axis >= r or nb < 2 or shape[axis] % nb:
        return None
    m = shape[axis] // nb

    new_shape = tuple(shape[:axis]) + (nb, m) + tuple(shape[axis + 1:])

    def relabel(j: int) -> int:
        return j if j < axis else j + 1

    new_perm: list[int] = []
    for j in perm:
        if j == axis:
            new_perm += [axis, axis + 1]
        else:
            new_perm.append(relabel(j))

    order = list(range(r + 1))
    ops: list[tuple[int, int, int, str]] = []

    if axis != 0:
        ops.append((0, axis, axis + 1, _kind(0, axis + 1, r + 1)))
        order = order[axis:axis + 1] + order[0:axis] + order[axis + 1:]

    sub_target = [x for x in new_perm if x != axis]
    pos = {lab: t for t, lab in enumerate(order[1:])}
    sigma = [pos[lab] for lab in sub_target]
    for (i, j, k, _kd) in decompose_pre(sigma):
        ops.append((i + 1, j + 1, k + 1, _kind(i + 1, k + 1, r + 1)))
    order = [order[0]] + sub_target

    p = new_perm.index(axis)
    if p != 0:
        ops.append((0, 1, p + 1, _kind(0, p + 1, r + 1)))
        order = order[1:p + 1] + order[0:1] + order[p + 1:]

    assert order == new_perm, f"partition plan does not reach the target: {order} != {new_perm}"
    return new_shape, new_perm, ops


def split_candidates(shape: tuple, perm: list[int], max_nb: int = 64):
    for axis in dict.fromkeys((0, perm[0])):
        s = shape[axis]
        nb = 2
        while nb <= max_nb:
            if s % nb == 0 and s // nb >= 1:
                v = split_variant(shape, perm, axis, nb)
                if v is not None:
                    yield (axis, nb) + v
            nb += 1
