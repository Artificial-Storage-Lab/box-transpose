from __future__ import annotations

import math
from math import gcd
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

import decomposition

HERE = Path(__file__).resolve().parent

TILE_FLOATS = 4096

MIN_BATCH_FLOATS = 1 << 16

ROW_GATHER_BYTES = 2 << 20

_BLOCK = 2 << 20


def alloc_bytes(nbytes: int) -> int:
    if nbytes <= 0:
        return 0
    if nbytes <= (1 << 20):
        return -(-nbytes // 512) * 512
    return -(-nbytes // _BLOCK) * _BLOCK


def budget_floats(max_aux_bytes) -> int:
    if not max_aux_bytes:
        return 0
    b = int(max_aux_bytes)
    return (b // _BLOCK * _BLOCK if b > _BLOCK else b) // 4

STEP_C2R_ROT, STEP_C2R_SHF, STEP_R2C_ROT, STEP_R2C_SHF = 0, 1, 2, 3

_kernels = None
_smem_floats = None


def _load_kernels():
    global _kernels
    if _kernels is None:
        build_dir = HERE / "_build"
        build_dir.mkdir(exist_ok=True)
        _kernels = load(
            name="ittpd_kernel",
            sources=[str(HERE / "kernel.cu")],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_dir),
            verbose=False,
        )
    return _kernels


def smem_floats() -> int:
    global _smem_floats
    if _smem_floats is None:
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        opt_in = getattr(p, "shared_memory_per_block_optin", None) or p.shared_memory_per_block
        _smem_floats = int(opt_in) // 4
    return _smem_floats


def _product(values) -> int:
    total = 1
    for value in values:
        total *= int(value)
    return total


def _tile(inst_floats: int, n_inst: int) -> int:
    return max(1, min(n_inst, TILE_FLOATS // max(1, inst_floats)))


def _batch_size(inst_floats: int, n_inst: int, budget: int, bound: int) -> int:
    inst = max(1, inst_floats)
    t = min(max(1, MIN_BATCH_FLOATS // inst), max(1, bound // inst), n_inst)
    if budget:
        t = min(t, max(1, budget // inst))
    return max(1, t)


def use_r2c(M: int, K: int, W: int) -> bool:
    cap = smem_floats()
    if M * W > cap and K * W <= cap:
        return True
    if K * W > cap and M * W <= cap:
        return False
    return M < K


def fits_on_chip(M: int, K: int, W: int) -> bool:
    return max(M, K) * W <= smem_floats()


def find_single_swap_merge(order: list[int], target: list[int], p: int) -> tuple[int, int] | None:
    r = len(order)
    k = r
    while k > p and order[k - 1] == target[k - 1]:
        k -= 1

    val = target[p]
    j = None
    for t in range(p, k):
        if order[t] == val:
            j = t
            break
    if j is None:
        return None

    if order[j:k] + order[p:j] == target[p:k]:
        return j, k
    return None


def _mmi(x: int, y: int) -> int:
    return 0 if y <= 1 else pow(x % y, -1, y)


def _run_step(k, flat, batch, Mp, Kp, W, param, step, budget, is_row):
    inst = (Kp if is_row else Mp) * W
    n_inst = batch * (Mp if is_row else Kp)
    bound = max(Mp, Kp) * W
    cap = smem_floats()

    if inst <= cap:
        T = _tile(inst, n_inst)
        if is_row:
            k.row_onchip(flat, batch, Mp, Kp, W, param, T, 1 if step == STEP_R2C_SHF else 0)
        else:
            k.col_onchip(flat, batch, Mp, Kp, W, param, T, step)
        return 0

    T = _batch_size(inst, n_inst, budget, bound)
    buf = torch.empty(T * inst, dtype=torch.float32, device=flat.device)
    r2c = 1 if step == STEP_R2C_SHF else 0
    gather = is_row and not r2c and W == 1 and inst * 4 > ROW_GATHER_BYTES
    if gather:
        c = math.gcd(Mp, Kp)
        ainv = _mmi(Mp // c, Kp // c)
    for g0 in range(0, n_inst, T):
        n = min(T, n_inst - g0)
        if gather:
            k.row_batch_gather(flat, buf, batch, Mp, Kp, W, param, c, ainv, g0, n)
        elif is_row:
            k.row_batch(flat, buf, batch, Mp, Kp, W, param, g0, n, r2c)
        else:
            k.col_batch(flat, buf, batch, Mp, Kp, W, param, g0, n, step)
    del buf
    return alloc_bytes(T * inst * 4)


def primitive_mode(batch: int, M: int, K: int, W: int, kind: str,
                   max_aux_bytes: float | None) -> tuple[str, int, int]:
    cap = smem_floats()
    budget = budget_floats(max_aux_bytes)

    if kind != "21" and M * K <= cap:
        return "linearize_onchip", 0, _tile(M * K, batch * W)

    r2c = use_r2c(M, K, W)
    Mp, Kp = (K, M) if r2c else (M, K)
    col_inst, row_inst = Mp * W, Kp * W
    bound = max(Mp, Kp) * W

    extension_bytes = 0
    if col_inst > cap:
        extension_bytes = max(extension_bytes,
                              alloc_bytes(_batch_size(col_inst, batch * Kp, budget, bound) * col_inst * 4))
    if row_inst > cap:
        extension_bytes = max(extension_bytes,
                              alloc_bytes(_batch_size(row_inst, batch * Mp, budget, bound) * row_inst * 4))

    if kind != "21" and extension_bytes > 0:
        lin_inst = M * K
        if budget and lin_inst <= budget and lin_inst <= bound:
            T = _batch_size(lin_inst, batch * W, budget, bound)
            lin_bytes = alloc_bytes(T * lin_inst * 4)
            if lin_bytes <= max_aux_bytes and lin_bytes <= extension_bytes:
                return "linearize_global", lin_bytes, T

    return ("onchip" if extension_bytes == 0 else "global"), extension_bytes, 0


def linear_and_aux(batch: int, M: int, K: int, W: int, kind: str,
                   max_aux_bytes: float | None) -> tuple[bool, int]:
    mode, aux, _ = primitive_mode(batch, M, K, W, kind, max_aux_bytes)
    return mode.startswith("linearize"), aux


def apply_primitive(flat: torch.Tensor, batch: int, M: int, K: int, W: int, kind: str,
                    max_aux_bytes: float | None) -> dict:
    k = _load_kernels()
    budget = budget_floats(max_aux_bytes)
    mode, _, lin_T = primitive_mode(batch, M, K, W, kind, max_aux_bytes)

    if mode == "linearize_onchip":
        k.lin_onchip(flat, batch, M, K, W, lin_T)
        return {"mode": mode, "aux_bytes": 0}

    if mode == "linearize_global":
        T = lin_T
        buf = torch.empty(T * M * K, dtype=torch.float32, device=flat.device)
        for g0 in range(0, batch * W, T):
            k.lin_batch(flat, buf, batch, M, K, W, g0, min(T, batch * W - g0))
        del buf
        return {"mode": mode, "aux_bytes": alloc_bytes(T * M * K * 4)}

    r2c = use_r2c(M, K, W)
    Mp, Kp = (K, M) if r2c else (M, K)
    c = math.gcd(Mp, Kp)
    a_factor, b = Mp // c, Kp // c

    aux = 0
    if r2c:
        aux = max(aux, _run_step(k, flat, batch, Mp, Kp, W, a_factor, STEP_R2C_SHF, budget, False))
        aux = max(aux, _run_step(k, flat, batch, Mp, Kp, W, b, STEP_R2C_SHF, budget, True))
        if c > 1:
            aux = max(aux, _run_step(k, flat, batch, Mp, Kp, W, b, STEP_R2C_ROT, budget, False))
    else:
        if c > 1:
            aux = max(aux, _run_step(k, flat, batch, Mp, Kp, W, b, STEP_C2R_ROT, budget, False))
        aux = max(aux, _run_step(k, flat, batch, Mp, Kp, W, b, STEP_C2R_SHF, budget, True))
        aux = max(aux, _run_step(k, flat, batch, Mp, Kp, W, a_factor, STEP_C2R_SHF, budget, False))

    return {"mode": "onchip" if aux == 0 else "global", "aux_bytes": aux,
            "direction": "r2c" if r2c else "c2r"}


def _replay_ops(shape: tuple, ops: list):
    r = len(shape)
    order = list(range(r))
    out = []
    for (i, j, k, kind) in ops:
        cur = [shape[order[t]] for t in range(r)]
        out.append((_product(cur[:i]), _product(cur[i:j]), _product(cur[j:k]),
                    _product(cur[k:]), kind))
        order = order[:i] + order[j:k] + order[i:j] + order[k:]
    return out


def plan_cost(prims, max_aux_bytes) -> tuple[int, int]:
    aux = trav = 0
    for (b, M, K, W, kind) in prims:
        mode, a, _ = primitive_mode(b, M, K, W, kind, max_aux_bytes)
        aux = max(aux, a)
        trav += 1 if mode.startswith("linearize") else (3 if gcd(M, K) > 1 else 2)
    return aux, trav


def choose_partition(shape: tuple, perm: tuple, max_aux_bytes: float | None,
                     default_aux: int):
    if not max_aux_bytes or default_aux <= max_aux_bytes:
        return None
    best_key = best = None
    for axis, nb, s2, p2, ops2 in decomposition.split_candidates(shape, list(perm)):
        aux, trav = plan_cost(_replay_ops(s2, ops2), max_aux_bytes)
        key = (aux > max_aux_bytes, trav, nb, aux)
        if best_key is None or key < best_key:
            best_key, best = key, (s2, p2, ops2, axis, nb, aux)
    if best is None or best[5] >= default_aux:
        return None
    return best


def transpose_inplace(data: torch.Tensor, orig_shape: tuple, perm: tuple,
                      max_aux_bytes: float | None = None) -> list[dict]:
    r = len(orig_shape)
    order = list(range(r))
    target = list(perm)
    ops = decomposition.choose(
        target, tuple(orig_shape),
        cost_fn=lambda b, M, K, W, kind: linear_and_aux(b, M, K, W, kind, max_aux_bytes),
        merge_fn=find_single_swap_merge)
    flat = data.view(-1)

    default_prims = decomposition.replay(orig_shape, ops, find_single_swap_merge, target)
    default_aux, _ = plan_cost(default_prims, max_aux_bytes)
    chosen = choose_partition(orig_shape, perm, max_aux_bytes, default_aux)
    if chosen is not None:
        s2, p2, ops2, axis, nb, _aux = chosen
        steps = []
        r2 = len(s2)
        order2 = list(range(r2))
        for (i, j, k, kind) in ops2:
            cur = [s2[order2[t]] for t in range(r2)]
            batch = _product(cur[:i]); M = _product(cur[i:j])
            K = _product(cur[j:k]);    W = _product(cur[k:])
            diag = apply_primitive(flat, batch, M, K, W, kind, max_aux_bytes)
            diag.update({"kind": kind, "batch": batch, "M": M, "K": K, "W": W,
                         "split_axis": axis, "n_b": nb})
            steps.append(diag)
            order2 = order2[:i] + order2[j:k] + order2[i:j] + order2[k:]
        assert order2 == list(p2), "partitioned plan did not reach the target order"
        return steps

    steps = []
    idx = 0
    while order != target:
        p = next(t for t in range(r) if order[t] != target[t])
        if idx < len(ops) - 1:
            merge = find_single_swap_merge(order, target, p)
            if merge is not None:
                j, k = merge
                cur_shape = [orig_shape[order[t]] for t in range(r)]
                batch = _product(cur_shape[:p])
                M = _product(cur_shape[p:j])
                K = _product(cur_shape[j:k])
                W = _product(cur_shape[k:])
                if p == 0 and k == r:
                    kind = "21"
                elif p == 0:
                    kind = "213"
                elif k == r:
                    kind = "132"
                else:
                    kind = "1324"
                diag = apply_primitive(flat, batch, M, K, W, kind, max_aux_bytes)
                diag.update({"kind": f"merged_{kind}", "batch": batch, "M": M, "K": K, "W": W,
                             "n_merged": len(ops) - idx})
                steps.append(diag)
                order = list(target)
                break

        (i, j, k, kind) = ops[idx]
        cur_shape = [orig_shape[order[t]] for t in range(r)]
        batch = _product(cur_shape[:i])
        M = _product(cur_shape[i:j])
        K = _product(cur_shape[j:k])
        W = _product(cur_shape[k:])
        diag = apply_primitive(flat, batch, M, K, W, kind, max_aux_bytes)
        diag.update({"kind": kind, "batch": batch, "M": M, "K": K, "W": W})
        steps.append(diag)
        order = order[:i] + order[j:k] + order[i:j] + order[k:]
        idx += 1

    assert order == list(perm), "decomposition did not reach the target order"
    return steps
