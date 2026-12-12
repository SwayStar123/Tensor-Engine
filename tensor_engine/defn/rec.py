"""Second moments of a rank-one write to a recurrent matrix, with optional decay and erasure."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..errors import FirstStepRefused
from . import term as t


@dataclass(frozen=True)
class Write:
    inputs: dict[str, int]
    erase: bool
    channel: bool
    key: t.Label


def rank_one(rec: t.Rec) -> Write | None:
    """Recognise q . S' with S' = D S [- b k (k . D S)] + b k v, sharing the very same k and b."""
    match rec.out, rec.next:
        case (t.Ein(args=(q, new)), t.Co(fn="add", args=(old, t.Co(fn="mul", args=(write, v))))):
            if new is not rec.next:
                return None
        case _:
            return None
    slots = {"q": q, "v": v}
    match write:
        case t.Co(fn="mul", args=(beta, k)):
            slots["beta"] = beta
        case _:
            k = write
    slots["k"] = k
    erase = isinstance(old, t.Co) and old.fn == "sub"
    if erase:
        match old.args:
            case (carry, t.Co(fn="mul", args=(w, t.Ein(args=(key, stored)) as read))):
                if w is not write or key is not k or stored is not carry or read.labels != v.labels:
                    return None
                old = carry
            case _:
                return None
    match old:
        case t.Co(fn="mul", args=(decay, state)):
            slots["decay"] = decay
        case _:
            state = old
    if state is not rec.state or q.labels != k.labels or rec.out.labels != v.labels:
        return None
    lead, axis = k.labels[:-1], k.labels[-1]
    if (v.labels[:-1] != lead or state.labels != (*k.labels, v.labels[-1]) or axis in v.labels
            or "beta" in slots and slots["beta"].labels != lead
            or "decay" in slots and slots["decay"].labels not in (lead, k.labels)):
        return None
    args = dict(zip(rec.at, rec.args, strict=True))
    if set(slots.values()) != set(args) or len(slots) != len(args) or not all(isinstance(a, t.Input) for a in rec.args):
        return None
    return Write({name: args[slot].index for name, slot in slots.items()}, erase,
                 "decay" in slots and axis in slots["decay"].labels, axis)


def moments(step: Write, op, xs, ctx):
    """Init moments, exact for independent q, k, v, beta and decay, keys and gates i.i.d. across positions, key
    channels exchangeable and sign-symmetric (independence and exchangeability: `INDEPENDENT_INPUTS`), ||k|| = K
    fixed; source correlations across positions are read as 0 (a lower rho). Per channel c of a gate law atom
    (`gate_laws`, `channel_law`; else one pooled atom, `POOLED_GATE_ENERGY`), E[S_t S_t^T] is diagonal:
    sigma_c,t = lam g_c sigma_c,(t-1) + kap sum_j g_j sigma_j,(t-1) + E[beta^2] K^2 v^2 / dk, g_c = E[alpha_c^2];
    erasure: lam = 1 - 2 E[beta] K^2 / dk + 2 kap,
    kap = E[beta^2] K^4 / (dk (dk + 2)) (else lam = 1, kap = 0), so one law gives g psi, psi = lam + dk kap, P54's
    gamma = rho^2 (1 - h / r) at r = dk for fixed gates. The sum over a head's channels is read at the law's mean
    (`CHANNEL_COUPLING`: exact for one law or a per-head decay). E[S_u | S_t] = (E[alpha_c] phi)^(u - t) S_t per
    channel, phi = 1 - E[beta] K^2 / dk (else 1); a pooled gate's mean is rho^1/2 rms. The energies average over
    the atoms. The one-law sigma recursion is verified in Lean for random gates and a fixed key norm
    (`DeltaMemory.erasure_predict_sigma`, under its hypotheses: isotropic unit-key directions, inputs independent
    across positions, centred values, one E[A^2] per channel); the iterated mean, the channel laws and the
    aggregation are not. g psi > 1 (a state growing with T) is refused."""
    import numpy as np
    from ..primitives.delta_rule import _atoms, _grows, gate_laws
    s = {name: xs[i] for name, i in step.inputs.items()}
    dk = ctx.numel((step.key.dim,))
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
        if not step.erase:
            return np.zeros_like(sb), np.ones_like(sb), np.ones_like(sb)
        kap = sb * key ** 2 / (dk * (dk + 2))
        return kap, 1 - 2 * mb * key / dk + 2 * kap, 1 - mb * key / dk
    mean_field = step.channel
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
