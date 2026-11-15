"""Registered group-sequential looks (release PROTOCOL gates 1a.1 and 2.1): their seed counts and the level each
spends."""

import math


def look_schedule(n0, cap):
    """The registered looks: n_k = ⌈n0·2^(k/2)⌉ (exactly: the least n with n² ≥ n0²·2^k), k = 0, 1, … while ≤ ``cap``.
    Refused unless 2 ≤ n0 ≤ cap (from n0 = 2 on the looks strictly increase)."""
    if not 2 <= n0 <= cap:
        raise ValueError(f"n0 {n0}, cap {cap}: the looks need 2 ≤ n0 ≤ cap")
    looks = []
    while (n := math.isqrt(n0 * n0 * 2 ** len(looks) - 1) + 1) <= cap:
        looks.append(n)
    return looks


def look_level(share, k):
    """The level look k spends of ``share``: share / 2^(k+1), so all looks together spend less than the share
    (`claims.SPENT_LEVEL`)."""
    return share / 2 ** (k + 1)
