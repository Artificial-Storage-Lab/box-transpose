from __future__ import annotations

from itertools import product
from math import gcd

from number_theory import factorize, totient_pe, multiplicative_order, primitive_root


def _divisors(q: int) -> list[int]:
    factors = factorize(q)
    divs = [1]
    for p, e in factors.items():
        divs = [d * p ** k for d in divs for k in range(e + 1)]
    return sorted(divs)


def _lcm_with_byproducts(Ks: list[int]) -> tuple[int, list[int]]:
    ell = 1
    Ls = []
    for K in Ks:
        L = gcd(ell, K)
        Ls.append(L)
        ell = (K * ell) // L
    return ell, Ls


def _lemma_4_3(n: int, e1: int) -> tuple[int, int]:
    pe1 = 1 << e1
    nhat1 = n % pe1
    if nhat1 % 4 == 1:
        return 0, (nhat1 - 1) // 4
    return 1, (pe1 - nhat1 - 1) // 4


def _build_slots(m: int, n: int, q: int, e: dict[int, int]):
    slots = []
    for p in sorted(e):
        ei = e[p]
        pe = p ** ei
        Mi = q // pe
        if p != 2:
            Ni = totient_pe(p, ei)
            Ki = multiplicative_order(n, p, ei)
            di = Ni // Ki
            gi = (n % pe) if di == 1 else primitive_root(p, ei)
            slots.append({
                "p": p, "ei": ei, "Mi": Mi, "n": n,
                "Ks": [Ki], "Ns": [Ni],
                "Vfunc": lambda s, gi=gi, Mi=Mi, q=q: Mi * pow(gi, s[0], q) % q,
            })
        else:
            N0 = min(ei, 2)
            N1 = max(2 ** (ei - 2), 1) if ei >= 2 else 1
            n0, k = _lemma_4_3(n, ei)
            d0 = gcd(n0, N0) if n0 != 0 else N0
            K0 = N0 // d0
            d1 = gcd(k, N1)
            K1 = N1 // d1
            slots.append({
                "p": 2, "ei": ei, "Mi": Mi, "n": n,
                "Ks": [K0, K1], "Ns": [N0, N1],
                "Vfunc": lambda s, Mi=Mi, q=q, pe=pe:
                    Mi * (pow(pe - 1, s[0], pe) * pow(5, s[1], pe) % pe) % q,
            })
    return slots


def _leaders_for_subproblem(q: int, slots: list[dict], f: dict[int, int]) -> tuple[set[int], int]:
    active = [s for s in slots if f[s["p"]] > 0]
    if not active:
        return set(), 1

    Kf_per_slot = []
    for slot in active:
        p, ei, fi, n = slot["p"], slot["ei"], f[slot["p"]], slot["n"]
        if p != 2:
            K = slot["Ks"][0]
            for _ in range(ei - fi):
                K = K if K < p else K // p
            Kf_per_slot.append([K])
        else:
            N0 = min(fi, 2)
            N1 = max(2 ** (fi - 2), 1) if fi >= 2 else 1
            n0, k = _lemma_4_3(n, fi) if fi >= 1 else (0, 0)
            d0 = gcd(n0, N0) if n0 != 0 else N0
            d1 = gcd(k, N1) if k != 0 else N1
            Kf_per_slot.append([N0 // d0, N1 // d1])

    flat_Ks = [K for Kfs in Kf_per_slot for K in Kfs]
    ellv, flat_Ls = _lcm_with_byproducts(flat_Ks)

    ranges_per_slot = []
    idx = 0
    for slot, Kfs in zip(active, Kf_per_slot):
        p, ei, fi = slot["p"], slot["ei"], f[slot["p"]]
        dims = []
        for j, K in enumerate(Kfs):
            L = flat_Ls[idx]; idx += 1
            if p != 2:
                Ni_fi = totient_pe(p, fi)
            else:
                Ni_fi = min(fi, 2) if j == 0 else max(2 ** (fi - 2), 1) if fi >= 2 else 1
            di_fi = Ni_fi // K
            dims.append(range(di_fi * L))
        ranges_per_slot.append(dims)

    leaders = set()
    for combo in product(*[product(*dims) for dims in ranges_per_slot]):
        acc = 0
        for slot, idx_tuple in zip(active, combo):
            p, ei, fi = slot["p"], slot["ei"], f[slot["p"]]
            Vhat = (p ** (ei - fi)) * slot["Vfunc"](idx_tuple) % q
            acc = (acc + Vhat) % q
        leaders.add(acc)
    return leaders, ellv


def gkkleaders(m: int, n: int) -> tuple[set[int], dict[int, int]]:
    q = m * n - 1
    if q == 0:
        return {0}, {0: 1}
    e = factorize(q)
    slots = _build_slots(m, n, q, e)

    S: set[int] = {0, q}
    lengths: dict[int, int] = {0: 1, q: 1}

    for v in _divisors(q):
        if v == q:
            continue
        v_factors = factorize(v)
        f = {p: e[p] - v_factors.get(p, 0) for p in e}
        leaders_v, ellv = _leaders_for_subproblem(q, slots, f)
        for s in leaders_v:
            lengths[s] = ellv
        S |= leaders_v

    return S, lengths


def gkkleaders_odd(m: int, n: int) -> tuple[set[int], dict[int, int]]:
    return gkkleaders(m, n)


def brute_force_cycles(m: int, n: int) -> list[list[int]]:
    q = m * n - 1
    seen = [False] * (q + 1)
    cycles = []
    for start in range(q + 1):
        if seen[start]:
            continue
        cyc = [start]
        seen[start] = True
        cur = start if start in (0, q) else (start * n) % q
        while cur != start:
            cyc.append(cur)
            seen[cur] = True
            cur = cur if cur in (0, q) else (cur * n) % q
        cycles.append(cyc)
    return cycles


def is_valid_leader_set(m: int, n: int, S: set[int], lengths: dict[int, int]) -> bool:
    cycles = brute_force_cycles(m, n)
    for cyc in cycles:
        hits = S & set(cyc)
        if len(hits) != 1:
            return False
        leader = next(iter(hits))
        if lengths.get(leader) != len(cyc):
            return False
    return True


if __name__ == "__main__":
    S, lengths = gkkleaders(2, 8)
    print("2x8:", sorted(S))
    assert S == {0, 15, 8, 14, 3, 5}, S
    assert is_valid_leader_set(2, 8, S, lengths)

    q = 2 * 53 - 1
    e = factorize(q)
    slots = _build_slots(2, 53, q, e)
    leaders_v1, ell1 = _leaders_for_subproblem(q, slots, {p: e[p] for p in e})
    print("2x53 main subproblem:", sorted(leaders_v1), "ell=", ell1)
    assert ell1 == 12, ell1
    paper_cycles_containing = [{1, 53, 79, 92, 46, 23, 64, 32, 16, 8, 4, 2},
                               {22, 11, 58, 29, 67, 86, 43, 74, 37, 71, 88, 44},
                               {31, 68, 34, 17, 61, 83, 94, 47, 76, 38, 19, 62},
                               {52, 26, 13, 59, 82, 41, 73, 89, 97, 101, 103, 104}]
    for cyc in paper_cycles_containing:
        assert len(leaders_v1 & cyc) == 1, (cyc, leaders_v1)

    print("gkkleaders.py worked-example checks passed")
