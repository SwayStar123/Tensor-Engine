"""Second moments of a rank-one write to a recurrent matrix, with optional decay and erasure."""
from __future__ import annotations

import math

from ..errors import FirstStepRefused
from . import term


def slots(rec):
    """After scan.rank_one: optional strength on the write, erasure on the carry and decay on the state."""
    carry, update = rec.next.args
    erase = isinstance(carry, term.Co) and carry.fn == "sub"
    names = ("q", "k", "v") + ("beta",) * isinstance(update.args[0], term.Co)
    return names + ("decay",) * (len(rec.at) > len(names)), erase


def moments(rec: term.Rec, op, xs, ctx):
    """Init moments, exact for independent q, k, v, beta and decay, keys and gates i.i.d. across positions, key
    channels exchangeable and sign-symmetric (independence and exchangeability: `INDEPENDENT_INPUTS`), ||k|| = K
    fixed; source correlations across positions are read as 0 (a lower rho). Per channel c of a gate law atom
    (`gate_laws`, `channel_law`; else one pooled atom, `POOLED_GATE_ENERGY`), E[S_t S_t^T] is diagonal:
    sigma_c,t = lam g_c sigma_c,(t-1) + kap sum_j g_j sigma_j,(t-1) + E[beta^2] K^2 v^2 / dk, g_c = E[alpha_c^2];
    erasure: lam = 1 - 2 E[beta] K^2 / dk + 2 kap,
    kap = E[beta^2] K^4 / (dk (dk + 2)) (else lam = 1, kap = 0), so one law gives g psi, psi = lam + dk kap, with
    gamma = rho^2 (1 - h / r) at r = dk for fixed gates. The sum over a head's channels is read at the law's mean
    (`CHANNEL_COUPLING`: exact for one law or a per-head decay). E[S_u | S_t] = (E[alpha_c] phi)^(u - t) S_t per
    channel, phi = 1 - E[beta] K^2 / dk (else 1); a pooled gate's mean is rho^1/2 rms. The energies average over
    the atoms. The one-law sigma recursion is verified in Lean for random gates and a fixed key norm
    (`DeltaMemory.erasure_predict_sigma`, under its hypotheses: isotropic unit-key directions, inputs independent
    across positions, centred values, one E[A^2] per channel); the iterated mean, the channel laws and the
    aggregation are not. g psi > 1 (a state growing with T) is refused."""
    import numpy as np
    from ..primitives.delta_rule import _atoms, _grows, gate_laws
    names, erase = slots(rec)
    key = rec.at[1].labels[-1]
    channel = "decay" in names and key in rec.at[-1].labels
    s = dict(zip(names, xs, strict=True))
    dk = ctx.numel((key.dim,))
    (q, rho_q), (k, rho_k), (v, rho_v) = s["q"], s["k"], s["v"]
    beta, rho_beta = s.get("beta", (1.0, 1.0))
    alpha, rho_alpha = s.get("decay", (1.0, 1.0))
    T = ctx.seq_len
    if T == 1:          # o = beta (q . k) v, independent factors (as `mul`): no gate law read
        return q * k * v * beta * math.sqrt(dk), rho_beta * rho_q * rho_k * rho_v
    for name, (rms, rho) in (("beta", (beta, rho_beta)), ("decay", (alpha, rho_alpha))):
        if rho < 0 or (rho == 0 and rms > 0):
            raise FirstStepRefused(f"{op.output.name}: the {name} gate's rho {rho:g} at RMS {rms:g} is not a "
                                   "nonnegative gate i.i.d. across positions, which the init moments read")
    laws = gate_laws(op)
    wb, mbs, sbs = _atoms(laws.get("beta"), (beta, rho_beta), ctx)
    wa, mas, sas = _atoms(laws.get("decay"), (alpha, rho_alpha), ctx)
    key = dk * k ** 2                                           # K^2

    def recursion(mb, sb):
        """kap, lam and phi at the beta atoms' mean and mean square."""
        if not erase:
            return np.zeros_like(sb), np.ones_like(sb), np.ones_like(sb)
        kap = sb * key ** 2 / (dk * (dk + 2))
        return kap, 1 - 2 * mb * key / dk + 2 * kap, 1 - mb * key / dk
    mean_field = channel
    # the radius rises with lam, kap and E[alpha^2], so the moments' enclosures decide it at their growing ends
    kap, lam, _ = recursion(mbs[0], sbs[2])
    if _grows(lam, dk * kap, sas[2], wa, mean_field):
        raise FirstStepRefused(f"{op.output.name}: the state's energy step has radius > 1 (E[alpha^2] psi > 1 "
                               "for one law), a state growing geometrically with the sequence (no "
                               "contraction), which the scan's rules do not read")
    (kap, lam, phi), sb, ma, sa = recursion(mbs[1], sbs[1]), sbs[1], mas[1], sas[1]
    inject = (sb / beta ** 2 if beta > 0 else np.ones_like(sb))[:, None]
    carry = phi[:, None] * ma[None, :]
    weight = wb[:, None] * wa[None, :]
    sigma, total = [], np.zeros_like(weight)
    for _ in range(T):
        coupled = (total * sa) @ wa if mean_field else None
        total = (lam[:, None] * sa * total + dk * kap[:, None] * (coupled[:, None] if mean_field else sa * total)
                 + inject)
        sigma.append(total)
    across, tail = np.zeros_like(weight), np.zeros_like(weight)      # tail: sum_{u > t} carry^(u - t)
    for power_at in reversed(sigma):
        across += 2 * power_at * tail
        tail = carry * (1 + tail)
    power = float((weight * sum(sigma)).sum()) / T
    return (q * k * v * beta * math.sqrt(dk * power),
            rho_q * float((weight * across).sum()) / (T * (T - 1) * power))
