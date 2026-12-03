from __future__ import annotations

from math import prod

MIN_SUPERELEMENT = 24


def _device_lm_size() -> int:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).shared_memory_per_block_optin // 4
    except Exception:
        pass
    return 25_344


LM_SIZE = _device_lm_size()

MAX_PAD_ELEMENTS = 2_000_000_000


def _device_pad_cap() -> int:
    try:
        import torch
        if torch.cuda.is_available():
            half = torch.cuda.get_device_properties(0).total_memory // 2 // 4
            return min(MAX_PAD_ELEMENTS, half)
    except Exception:
        pass
    return MAX_PAD_ELEMENTS


PAD_CAP = _device_pad_cap()


def _factors(n: int) -> list[int]:
    fs = []
    d = 1
    while d * d <= n:
        if n % d == 0:
            fs.append(d)
            if d != n // d:
                fs.append(n // d)
        d += 1
    return sorted(fs)


def _exact_superelement(dim: int, min_val: int, max_val: int) -> int | None:
    if max_val <= min_val:
        return None
    for f in _factors(dim):
        if min_val <= f < max_val:
            return f
    return None


def choose_superelement_size(dim: int, min_val: int, max_val: int) -> tuple[int, int] | None:
    if max_val <= min_val:
        return None
    d = dim
    while True:
        f = _exact_superelement(d, min_val, max_val)
        if f is not None:
            return f, d
        d += 1


def plan_exact(M: int, N: int, lm_size: int = LM_SIZE) -> dict | None:
    max_super = int(lm_size ** 0.5)
    if max_super <= MIN_SUPERELEMENT:
        return None

    m = _exact_superelement(M, MIN_SUPERELEMENT, max_super)
    n = _exact_superelement(N, MIN_SUPERELEMENT, max_super)
    if m is None and n is None:
        return None

    return _build_plan(M, N, M, N, m, n, lm_size, max_super)


def plan_padded(M: int, N: int, lm_size: int = LM_SIZE) -> dict | None:
    max_super = int(lm_size ** 0.5)
    if max_super <= MIN_SUPERELEMENT:
        return None

    m, M_pad = choose_superelement_size(M, MIN_SUPERELEMENT, max_super)
    n, N_pad = choose_superelement_size(N, MIN_SUPERELEMENT, max_super)

    return _build_plan(M, N, M_pad, N_pad, m, n, lm_size, max_super)


def _build_plan(M: int, N: int, M_pad: int, N_pad: int, m: int | None, n: int | None,
                 lm_size: int, max_super: int) -> dict | None:
    if m is not None and m * N < lm_size:
        Mp = M_pad // m
        return {
            "M": M, "N": N, "M_pad": M_pad, "N_pad": N, "m": m, "n": n, "Mp": Mp, "Np": None,
            "sequence": "2.1",
            "stages": [
                (Mp, m, N, 1, "bs"),
                (1, Mp, N, m, "pttwac"),
            ],
        }
    if n is not None and M * n < lm_size:
        Np = N_pad // n
        return {
            "M": M, "N": N, "M_pad": M, "N_pad": N_pad, "m": m, "n": n, "Mp": None, "Np": Np,
            "sequence": "2.2",
            "stages": [
                (1, M, Np, n, "pttwac"),
                (Np, M, n, 1, "bs"),
            ],
        }
    if m is not None and n is not None and m < n:
        Mp, Np = M_pad // m, N_pad // n
        return {
            "M": M, "N": N, "M_pad": M_pad, "N_pad": N_pad, "m": m, "n": n, "Mp": Mp, "Np": Np,
            "sequence": "3.1",
            "stages": [
                (1, M_pad, Np, n, "pttwac"),
                (Np * Mp, m, n, 1, "bs"),
                (Np, Mp, n, m, "pttwac"),
            ],
        }
    if m is not None and n is not None:
        Mp, Np = M_pad // m, N_pad // n
        return {
            "M": M, "N": N, "M_pad": M_pad, "N_pad": N_pad, "m": m, "n": n, "Mp": Mp, "Np": Np,
            "sequence": "3.2",
            "stages": [
                (Mp, m, Np, n, "pttwac"),
                (Mp * Np, m, n, 1, "bs"),
                (1, Mp, N_pad, m, "pttwac"),
            ],
        }
    return None


def adjacent_swap_network(perm: list[int]) -> list[int]:
    R = len(perm)
    labels = list(range(R))
    swaps = []
    for target_pos in range(R):
        want = perm[target_pos]
        j = labels.index(want, target_pos)
        for k in range(j - 1, target_pos - 1, -1):
            swaps.append(k)
            labels[k], labels[k + 1] = labels[k + 1], labels[k]
    return swaps


def plan_nd(shape: list[int], perm: list[int], lm_size: int = LM_SIZE, use_padding: bool = True) -> dict:
    network = adjacent_swap_network(perm)
    cur = list(shape)
    flat_stages = []
    swap_groups = []
    swap_log = []

    for k in network:
        batch = prod(cur[:k]) if k > 0 else 1
        P, Q = cur[k], cur[k + 1]
        outer_W = prod(cur[k + 2:]) if k + 2 < len(cur) else 1
        group_stages = []

        if P == 1 or Q == 1:
            swap_log.append({"k": k, "P": P, "Q": Q, "outer_W": outer_W, "route": "noop"})
            cur[k], cur[k + 1] = Q, P
            swap_groups.append({"k": k, "P_final": Q, "Q_final": P, "stages": group_stages})
            continue

        budget = max(1, lm_size // outer_W)
        eligible = outer_W * MIN_SUPERELEMENT * MIN_SUPERELEMENT <= lm_size

        sub = None
        if eligible:
            sub = plan_padded(P, Q, lm_size=budget) if use_padding else plan_exact(P, Q, lm_size=budget)

        if sub is not None:
            padded_total = batch * sub["M_pad"] * sub["N_pad"] * outer_W
            if padded_total > PAD_CAP:
                sub = None

        if sub is not None:
            P_pad, Q_pad = sub["M_pad"], sub["N_pad"]
            if P_pad != P or Q_pad != Q:
                pad_stage = (batch, P, Q, outer_W, "pad", (P_pad, Q_pad, k))
                flat_stages.append(pad_stage)
                group_stages.append(pad_stage)
                swap_log.append({"k": k, "P": P, "Q": Q, "outer_W": outer_W,
                                  "route": "pad", "P_pad": P_pad, "Q_pad": Q_pad})
            for (sb, sp, sq, sw, mode) in sub["stages"]:
                stage = (batch * sb, sp, sq, outer_W * sw, mode, None)
                flat_stages.append(stage)
                group_stages.append(stage)
            swap_log.append({"k": k, "P": P_pad, "Q": Q_pad, "outer_W": outer_W, "route": sub["sequence"]})
            cur[k], cur[k + 1] = Q_pad, P_pad
            swap_groups.append({"k": k, "P_final": Q_pad, "Q_final": P_pad, "stages": group_stages})
        else:
            stage = (batch, P, Q, outer_W, "pttwac", None)
            flat_stages.append(stage)
            group_stages.append(stage)
            swap_log.append({"k": k, "P": P, "Q": Q, "outer_W": outer_W, "route": "direct"})
            cur[k], cur[k + 1] = Q, P
            swap_groups.append({"k": k, "P_final": Q, "Q_final": P, "stages": group_stages})

    return {
        "shape": list(shape), "perm": list(perm), "final_shape": cur,
        "target_shape": [shape[p] for p in perm],
        "network": network, "stages": flat_stages, "swap_groups": swap_groups, "swap_log": swap_log,
    }


if __name__ == "__main__":
    p = plan_nd([1250, 320, 50, 5], [0, 3, 2, 1])
    print(p["final_shape"], p["target_shape"])
    for s in p["swap_log"]:
        print(s)
