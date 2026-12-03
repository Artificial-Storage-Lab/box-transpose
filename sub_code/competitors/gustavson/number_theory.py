from __future__ import annotations

from math import gcd


def factorize(k: int) -> dict[int, int]:
    factors: dict[int, int] = {}
    d = 2
    kk = k
    while d * d <= kk:
        while kk % d == 0:
            factors[d] = factors.get(d, 0) + 1
            kk //= d
        d += 1 if d == 2 else 2
    if kk > 1:
        factors[kk] = factors.get(kk, 0) + 1
    return factors


def totient_pe(p: int, e: int) -> int:
    return p ** (e - 1) * (p - 1)


def multiplicative_order(n: int, p: int, e: int) -> int:
    pe = p ** e
    phi = totient_pe(p, e)
    x = phi
    for r in factorize(phi):
        while x % r == 0:
            c = pow(n, x // r, pe)
            if c == 1:
                x //= r
            else:
                break
    return x


def primitive_root(p: int, e: int) -> int:
    phi_p = p - 1
    prime_factors_of_phi_p = list(factorize(phi_p).keys())
    g = 2
    while True:
        if all(pow(g, phi_p // r, p) != 1 for r in prime_factors_of_phi_p):
            if e >= 2 and pow(g, phi_p, p * p) == 1:
                g = g + p
            return g
        g += 1


if __name__ == "__main__":
    assert factorize(105) == {3: 1, 5: 1, 7: 1}
    assert factorize(15) == {3: 1, 5: 1}
    assert totient_pe(3, 1) == 2
    assert totient_pe(5, 1) == 4
    assert totient_pe(7, 1) == 6
    assert multiplicative_order(53, 3, 1) == 2
    assert multiplicative_order(53, 5, 1) == 4
    assert multiplicative_order(53, 7, 1) == 3
    print("number_theory.py self-checks passed")
