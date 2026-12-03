from __future__ import annotations

from math import prod


def find_blocks(perm: list[int]) -> list[tuple[int, int]]:
    R = len(perm)
    blocks = []
    a = 0
    while a < R:
        lo = hi = perm[a]
        b = a
        while not (lo == a and hi == b):
            b += 1
            lo = min(lo, perm[b])
            hi = max(hi, perm[b])
        blocks.append((a, b))
        a = b + 1
    return blocks


def _rotation_shift(perm: list[int], a: int, b: int) -> int | None:
    L = b - a + 1
    s = (perm[a] - a) % L
    for i in range(L):
        if (perm[a + i] - a) % L != (i + s) % L:
            return None
    return s


def classify(shape: list[int], perm: list[int]) -> dict:
    R = len(perm)
    assert sorted(perm) == list(range(R)), f"not a permutation: {perm}"
    blocks_pos = find_blocks(perm)
    out_blocks = []
    for (a, b) in blocks_pos:
        L = b - a + 1
        if L == 1:
            continue
        s = _rotation_shift(perm, a, b)
        if s is None:
            return {
                "applicable": False,
                "reason": f"axis positions [{a},{b}] (a length-{L} group) mix "
                          f"with each other in a way that isn't a pure rotation "
                          f"-- perm restricted to them is {perm[a:b+1]}, relative "
                          f"to base {a}",
                "blocks": blocks_pos,
            }
        if s == 0:
            continue
        M = prod(shape[a:a + s])
        N = prod(shape[a + s:b + 1])
        batch = prod(shape[:a]) if a > 0 else 1
        W = prod(shape[b + 1:]) if b + 1 < R else 1
        out_blocks.append({"a": a, "b": b, "L": L, "shift": s, "M": M, "N": N,
                            "batch": batch, "W": W, "square": M == N})
    return {"applicable": True, "blocks": blocks_pos, "rotations": out_blocks}


def _swap_record(cur_shape: list[int], a: int, b: int, s: int) -> dict:
    M = prod(cur_shape[a:a + s])
    N = prod(cur_shape[a + s:b + 1])
    return {"a": a, "b": b, "L": b - a + 1, "shift": s, "M": M, "N": N,
            "batch": prod(cur_shape[:a]), "W": prod(cur_shape[b + 1:]),
            "square": M == N, "shape_before": list(cur_shape),
            "noop": M == 1 or N == 1}


def _apply_rotation(order: list, a: int, b: int, s: int) -> list:
    L = b - a + 1
    return order[:a] + [order[a + (i + s) % L] for i in range(L)] + order[b + 1:]


def plan_swaps(shape: list[int], perm: list[int]) -> list[dict]:
    R = len(perm)
    assert sorted(perm) == list(range(R)), f"not a permutation: {perm}"
    order = list(range(R))
    cur_shape = list(shape)
    swaps: list[dict] = []

    guard = 0
    while order != list(perm):
        guard += 1
        assert guard <= R * R, f"decomposition did not terminate on {perm}"
        at = {axis: i for i, axis in enumerate(order)}
        rel = [at[p] for p in perm]

        emitted = False
        for (a, b) in find_blocks(rel):
            if b == a:
                continue
            s = _rotation_shift(rel, a, b)
            if s is None or s == 0:
                continue
            swaps.append(_swap_record(cur_shape, a, b, s))
            order = _apply_rotation(order, a, b, s)
            cur_shape = _apply_rotation(cur_shape, a, b, s)
            emitted = True
            break
        if emitted:
            continue

        i = next(j for j in range(R) if rel[j] != j)
        k = rel[i]
        swaps.append(_swap_record(cur_shape, k - 1, k, 1))
        order = _apply_rotation(order, k - 1, k, 1)
        cur_shape = _apply_rotation(cur_shape, k - 1, k, 1)

    return [sw for sw in swaps if not sw["noop"]]


def fuse_groups(swaps: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    i = 0
    while i < len(swaps):
        outer = swaps[i]
        group = [outer]
        j = i + 1
        if not outer["square"]:
            while j < len(swaps) and swaps[j]["a"] > outer["b"]:
                group.append(swaps[j])
                j += 1
        groups.append(group)
        i = j
    return groups


def group_remap(group: list[dict]) -> dict:
    outer = group[0]
    trailing = outer["shape_before"][outer["b"] + 1:]
    if len(group) == 1 or not trailing:
        return {"dim": [], "src": [], "dst": []}

    base = outer["b"] + 1
    order = list(range(len(trailing)))
    tshape = list(trailing)
    for inner in group[1:]:
        a, b, s = inner["a"] - base, inner["b"] - base, inner["shift"]
        order = _apply_rotation(order, a, b, s)
        tshape = _apply_rotation(tshape, a, b, s)

    src_stride, dst_stride = [0] * len(trailing), [0] * len(trailing)
    for i in range(len(trailing)):
        src_stride[i] = prod(trailing[i + 1:])
    for slot, axis in enumerate(order):
        dst_stride[axis] = prod(tshape[slot + 1:])
    return {"dim": list(trailing), "src": src_stride, "dst": dst_stride}


def passes(shape: list[int], perm: list[int]) -> int:
    return len(fuse_groups(plan_swaps(shape, perm)))


if __name__ == "__main__":
    assert classify([2, 3, 4], [2, 0, 1])["applicable"]
    assert classify([2, 3], [1, 0])["applicable"]
    assert classify([2, 3, 4, 5], [3, 0, 1, 2])["applicable"]
    assert classify([2, 3, 4, 5], [1, 2, 3, 0])["applicable"]

    r = classify([5, 2, 3], [0, 2, 1])
    assert r["applicable"] and len(r["rotations"]) == 1
    assert r["rotations"][0] == {"a": 1, "b": 2, "L": 2, "shift": 1, "M": 2, "N": 3, "batch": 5, "W": 1, "square": False}

    r = classify([2, 3, 4, 5], [1, 0, 3, 2])
    assert r["applicable"] and len(r["rotations"]) == 2
    assert r["rotations"][0] == {"a": 0, "b": 1, "L": 2, "shift": 1, "M": 2, "N": 3, "batch": 1, "W": 20, "square": False}
    assert r["rotations"][1] == {"a": 2, "b": 3, "L": 2, "shift": 1, "M": 4, "N": 5, "batch": 6, "W": 1, "square": False}

    r = classify([3, 4, 5], [0, 1, 2])
    assert r["applicable"] and r["rotations"] == []

    r = classify([2, 3, 4], [2, 1, 0])
    assert not r["applicable"], r

    r = classify([2, 3, 4, 5], [3, 1, 2, 0])
    assert not r["applicable"], r

    r = classify([2, 3, 4, 5], [1, 2, 0, 3])
    assert r["applicable"] and len(r["rotations"]) == 1
    assert r["rotations"][0]["a"] == 0 and r["rotations"][0]["b"] == 2

    import itertools

    def replay(shape, perm):
        order = list(range(len(perm)))
        cur = list(shape)
        for sw in plan_swaps(shape, perm):
            a, b, s = sw["a"], sw["b"], sw["shift"]
            assert sw["M"] == prod(cur[a:a + s]) and sw["N"] == prod(cur[a + s:b + 1])
            assert sw["batch"] == prod(cur[:a]) and sw["W"] == prod(cur[b + 1:])
            order = _apply_rotation(order, a, b, s)
            cur = _apply_rotation(cur, a, b, s)
        assert order == list(perm), (shape, perm, order)
        assert cur == [shape[p] for p in perm], (shape, perm, cur)

    for R in (2, 3, 4, 5):
        shape = [2, 3, 4, 5, 7][:R]
        for perm in itertools.permutations(range(R)):
            replay(shape, list(perm))
    print(f"plan_swaps composes correctly on every permutation up to rank 5")

    for R in (2, 3, 4, 5):
        shape = [2, 3, 4, 5, 7][:R]
        for perm in itertools.permutations(range(R)):
            c = classify(shape, list(perm))
            if c["applicable"]:
                assert len(plan_swaps(shape, list(perm))) == len(c["rotations"]), (shape, perm)
    print("single-swap cases stay single-swap under composition")

    assert len(plan_swaps([2, 3, 4], [2, 1, 0])) == 2
    assert len(plan_swaps([2, 3, 4, 5], [3, 1, 2, 0])) == 3

    assert len(plan_swaps([2, 3, 4, 5], [1, 0, 3, 2])) == 2
    assert passes([2, 3, 4, 5], [1, 0, 3, 2]) == 1
    assert passes([2, 3, 4], [2, 1, 0]) == 2
    print("fusion groups match their Section 2.2 rule")

    import numpy as np

    def run_pass(flat, group):
        outer = group[0]
        batch, M, N, W = outer["batch"], outer["M"], outer["N"], outer["W"]
        rm = group_remap(group)
        view = flat.reshape(batch, M * N, W)
        out = np.empty_like(view)
        if rm["dim"]:
            w = np.arange(W)
            g = np.zeros(W, dtype=np.int64)
            for d, s, t in zip(rm["dim"], rm["src"], rm["dst"]):
                g += ((w // s) % d) * t
        else:
            g = np.arange(W)
        for i in range(M):
            for j in range(N):
                out[:, j * M + i, g] = view[:, i * N + j, :]
        return out.reshape(-1)

    def full_check(shape, perm):
        a = np.arange(prod(shape)).reshape(shape)
        want = np.ascontiguousarray(a.transpose(perm)).reshape(-1)
        flat = a.reshape(-1).copy()
        for group in fuse_groups(plan_swaps(shape, perm)):
            flat = run_pass(flat, group)
        assert np.array_equal(flat, want), (shape, perm)

    for R in (2, 3, 4, 5):
        shape = [2, 3, 4, 5, 3][:R]
        for perm in itertools.permutations(range(R)):
            full_check(shape, list(perm))
    full_check([2, 3, 3, 4, 2], [1, 0, 3, 4, 2])
    full_check([3, 4, 2, 5], [1, 0, 3, 2])
    full_check([3, 2, 5, 2, 2, 4], [0, 3, 1, 2, 5, 4])
    print("fused-pass data model reproduces permute() on every case tried")

    assert classify([5, 5], [1, 0])["rotations"][0]["square"] is True
    assert classify([5, 7], [1, 0])["rotations"][0]["square"] is False
    r = classify([2, 3, 6], [2, 0, 1])
    assert r["rotations"][0]["M"] == r["rotations"][0]["N"] == 6
    assert r["rotations"][0]["square"] is True

    print("decomposition.py self-checks passed")
