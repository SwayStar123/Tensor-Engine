"""Post-stratification of a stream's first-step replicas (`tp.kappa` under `DataLaw.stream`): a held position's stratum
is its bigram's count among the step batch's (input, target) pairs and its input id's count among the step inputs,
binned as #466's text strata (`BIGRAMS`, `INPUTS`). The weights are the strata's law under window sampling, enumerated
from the stream (`enclosed`); before sampling, rare cells merge into bins the replicas cover (`bins`); each replica a
cluster, the estimate's error is the delete-one-replica jackknife's (`pseudo`)."""
from __future__ import annotations

import functools
import math

import numpy as np
import torch
from scipy import stats

from ..assumptions import DataLaw, Stated
from ..errors import LimitRefusal

BIGRAMS = (0, 1, 2, 4, 8, 16)       # lower edges of the n_bg bins, the last open
INPUTS = (0, 1, 3, 9, 33, 129)      # lower edges of the n_in bins, the last open
TOLERANCE = 1e-13                   # a rare bigram's proved truncation bound (L1 over the cells)
CHUNK = 1 << 22                     # occurrences per pass
IDS = 4096                          # input ids per pass
BATCH = 1 << 15                     # bigrams per expansion
FAILURE = 1e-3                      # the chosen bound on the probability that some bin is not covered
CONTRIBUTORS = 2                    # a bin's effective replicas (n_B^2 / sum_r n_rB^2): one leaves it no spread

def enclosed(radius: float, replicas: int, positions: int, failure: float, correction: float) -> Stated:
    """What the strata's weights rest on, with their proved L1 enclosure ``radius`` (`weights`), the bins (`bins`) at
    ``replicas`` of ``positions`` held positions with their coverage ``failure`` bound, and the estimator (`pseudo`)
    whose bias ``correction`` moved its columns by at most that many standard errors."""
    return Stated(
        "kappa stream strata",
        "`tp.kappa` under a token stream post-stratifies the held positions on (n_bg, n_in), their bigram's count among "
        "the step's (input, target) pairs and their input id's among the step inputs. The weights are the strata's law "
        "under window sampling, enumerated from the stream: the held pair (x, y) at its circular bigram frequency, "
        "independent of the R step windows, each adding its (c_x, c_xy) at a uniform start (every start enumerated), "
        "the R-fold convolution exact. A rare bigram's expansion in the part of its window law touching (x, y) stops "
        f"where the proved tail sum_k C(R, k) (2q)^k (q that part's mass) is below {TOLERANCE:g}: the weights are exact "
        f"within the pi-weighted sum of those tails ({radius:.2g}, L1) and float rounding. Each replica is a cluster: "
        "a bin B's estimate is its pooled mean m_B = T_B / n_B over the N = "
        f"{replicas} replicas, the estimate sum_B w_B m_B, and its standard error and O(1/N) ratio bias the "
        "delete-one-replica jackknife's (pseudo-values N theta - (N - 1) theta_(-r), their mean bias-corrected: the "
        f"correction moved a column by at most {correction:.2g} standard errors; the remainder is O(1/N^2), not "
        "bounded; both asymptotic in the replicas holding each bin, uncalibrated near the floor). A bin is covered "
        f"when its effective replicas n_B^2 / sum_r n_rB^2 (by leverage) reach {CONTRIBUTORS}, which makes its "
        "spread defined, not calibrated; with {positions} held positions per replica that holds wherever {needed(positions)} replicas "
        "hold one. Before sampling, the cells merge into bins from these weights alone: while the lightest bin's "
        f"P(Bin(N, w_B - radius) < {needed(positions)}) is above {FAILURE:g} / (the cells of positive weight), it joins "
        "the bin of the nearest other cell of positive weight (same n_bg bin first). Each replica's first held "
        "position falls in B with probability w_B, independently (seeded pseudo-random) across replicas, so some bin "
        f"goes uncovered with probability at most the sum of those tails, {failure:.2g}, and then the estimate refuses: "
        "it is read given coverage. Any partition fixed before sampling keeps sum_B w_B E[row | B] = E[row]")


def uncovered(thin: float, failure: float) -> str:
    """Why a post-stratified estimate refuses: some bin of weight has too few effective replicas."""
    return (f"bins of weight {thin:.3g} had fewer than {CONTRIBUTORS} effective replicas (n_B^2 / sum_r n_rB^2), an "
            f"event of probability at most {failure:.3g} (`bins`): their means carry no measured sampling spread")


def needed(positions: int) -> int:
    """The fewest replicas holding positions in a bin that give it `CONTRIBUTORS` effective replicas however each
    splits its ``positions``: the effective count is quasi-concave, so its least is at j replicas holding all of them
    and the rest one."""
    k = CONTRIBUTORS
    while any((j * positions + k - j) ** 2 < CONTRIBUTORS * (j * positions ** 2 + k - j) for j in range(1, k)):
        k += 1
    return k


def bins(weight: np.ndarray, radius: float, replicas: int, positions: int) -> tuple[torch.Tensor, np.ndarray, float]:
    """(each flat cell's bin, named by its heaviest cell; the bins' weights on those cells; the bound on the chance
    that some bin is not covered at ``replicas`` of ``positions`` held positions), the rule of `enclosed`: a function
    of the exact ``weight`` and its enclosure ``radius`` alone, fixed before any sample."""
    w = weight.reshape(-1)
    live = np.flatnonzero(w > 0)
    of = np.arange(len(w))
    row, col = of // len(INPUTS), of % len(INPUTS)
    def mass(heads):
        return np.array([w[of == h].sum() for h in heads])
    def miss(heads):        # per bin, P(fewer than `needed` replicas' first held positions fall in it), bounded
        return stats.binom.cdf(needed(positions) - 1, replicas, np.maximum(0.0, mass(heads) - radius))
    while len(heads := np.unique(of[live])) > 1 and (miss(heads) > FAILURE / len(live)).any():
        light = heads[np.argmin(mass(heads))]
        inside, outside = live[of[live] == light], live[of[live] != light]
        far = np.abs(row[outside] - row[inside][:, None]) * len(w) + np.abs(col[outside] - col[inside][:, None])
        of[of == light] = of[outside[np.argmin(far.min(0))]]
    for h in np.unique(of[live]):
        members = np.flatnonzero(of == h)
        of[members] = members[np.argmax(w[members])]
    heads = np.unique(of[live])
    binned = np.zeros_like(w)
    binned[heads] = mass(heads)
    return torch.as_tensor(of), binned.reshape(weight.shape), float(min(1.0, miss(heads).sum()))


def _bin(edges: tuple, count) -> np.ndarray:
    return np.searchsorted(edges, count, side="right") - 1


_LOW = np.eye(len(BIGRAMS) - 1)[_bin(BIGRAMS, np.arange(BIGRAMS[-1]))]     # n_bg 0..15 onto the bins below the last
_LO, _HI = np.array(INPUTS), np.array(INPUTS[1:] + (2 * INPUTS[-1] + 2,))  # n_in bins [lo, hi), the last open


def weights(data: DataLaw, rows: int, seq_len: int) -> tuple[np.ndarray, float]:
    """(the strata's weights, n_bg bin x n_in bin, for step batches of ``rows`` windows of ``seq_len`` pairs; their
    proved L1 enclosure radius)."""
    if data.stream.ids is None:
        raise ValueError("DataLaw.stream: a recorded stream holds only its digest, not the bigrams its strata read")
    if not 0 < seq_len < len(data.stream):
        raise ValueError(f"DataLaw.stream: windows of {seq_len} pairs on a stream of {len(data.stream)}")
    return _weights(data.stream, rows, seq_len, TOLERANCE)


@functools.lru_cache(maxsize=4)
def _weights(stream, rows: int, seq_len: int, tolerance: float) -> tuple[np.ndarray, float]:
    """w(cell) = sum_(x,y) pi(x, y) P(sum_r (c_x, c_xy)(s_r) in cell), the s_r i.i.d. uniform window starts: per
    bigram the R-th power of its window law G = F_x + Delta (F_x at c_xy = 0, Delta the touching windows D less their
    image at c_xy = 0), n_bg truncated below 16, the last n_bg row F_x^R's n_in law less the others. A rare bigram sums
    C(R, k) F_x^(R-k) Delta^k to its order (``tolerance``); the rest sum C(R, K) H^(R-K) D^K, H = F_x - D at c_xy = 0,
    exactly (D^K has n_bg >= K)."""
    n, order = len(stream), min(rows, BIGRAMS[-1] - 1)
    out, radius = np.zeros((len(BIGRAMS), len(INPUTS))), 0.0
    for laws, row, pi, bigram, i, j, length in _window_laws(stream.ids, seq_len):
        tail = _tails(rows, np.bincount(bigram, weights=length) / n, order)
        rare = (tail <= tolerance).any(1)
        k = np.where(rare, np.argmax(tail <= tolerance, 1), order)
        powers = _powers(laws / n, rows, int(k[rare].max(initial=0)))
        cells = np.zeros((len(pi), len(BIGRAMS) - 1, len(INPUTS)))
        for members, entries, tall, wide in _groups(bigram, i, j, rare, k):
            at = np.searchsorted(members, bigram[entries])
            low = j[entries] < BIGRAMS[-1]
            pert = np.bincount(((at * (tall + 1) + i[entries]) * (wide + 1) + j[entries])[low],
                               weights=length[entries][low], minlength=len(members) * (tall + 1) * (wide + 1)
                               ).astype(float).reshape(len(members), tall + 1, wide + 1)    # none low: int zeros
            touching = np.bincount(at * (seq_len + 1) + i[entries], weights=length[entries],
                                   minlength=len(members) * (seq_len + 1)).reshape(len(members), -1)
            if rare[members[0]]:
                pert[:, :, 0] -= touching[:, :tall + 1]
                survival = powers[row[members], :k[members[0]] + 1]
            else:
                survival = _powers((laws[row[members]] - touching) / n, rows, order)
            cells[members] = _expansion(pert / n, survival, rows)
        top = _table(powers[row, 0], np.zeros(1, int))[:, 0]
        out += np.einsum("b,bcd->cd", pi, np.concatenate((cells, (top - cells.sum(1))[:, None]), 1))
        radius += float(pi[rare] @ tail[rare, k[rare]])
    return out, radius


def _window_laws(ids: np.ndarray, seq_len: int):
    """Per pass over a range of input ids x: (their c_x laws over the window starts as start counts, x x 0..seq_len;
    each bigram's x row, pi; the touching windows' (bigram, c_x, c_xy, start count) entries, sorted by bigram). c_x is
    constant between the events s = o - seq_len + 1 (+1) and o + 1 (-1) of x's occurrences o, and an occurrence of
    (x, y) counts toward c_xy on exactly the segments between its own two events."""
    n, width, vocab = len(ids), seq_len + 1, int(ids.max()) + 1
    count = np.bincount(ids)
    xs = np.flatnonzero(count)
    count = count[xs]
    order = np.argsort(ids, kind="stable")
    start = np.bincount(ids[(n - 1 + np.arange(seq_len)) % n], minlength=vocab)[xs]     # c_x at the start n - 1
    bounds = np.concatenate(([0], np.cumsum(count)))
    lo = 0
    while lo < len(xs):
        hi = min(lo + IDS, max(lo + 1, int(np.searchsorted(bounds, bounds[lo] + CHUNK, side="right")) - 1))
        occ = order[bounds[lo]:bounds[hi]]
        x = np.repeat(np.arange(hi - lo), count[lo:hi])
        pairs, bigram, m = np.unique(x * vocab + ids[(occ + 1) % n], return_inverse=True, return_counts=True)
        events = np.concatenate(((occ - seq_len + 1) % n, (occ + 1) % n))
        sort = np.argsort((np.concatenate((x, x)) * n + events) * 2 + (np.arange(2 * len(occ)) < len(occ)))
        at, step = events[sort], np.where(sort < len(occ), 1, -1)      # ties: leaving before entering
        owner, group, size = np.repeat(x, 2), 2 * (bounds[lo:hi] - bounds[lo]), 2 * count[lo:hi]
        after = np.arange(1, len(at) + 1)
        after[group + size - 1] = group
        length = ((at[after] - at) % n).astype(float)
        cumulative = np.cumsum(step)
        value = start[lo:hi][owner] + cumulative - np.concatenate(([0], cumulative))[group][owner]
        laws = np.bincount(owner * width + value, weights=length, minlength=(hi - lo) * width).reshape(-1, width)
        rank = np.empty_like(sort)
        rank[sort] = np.arange(len(sort))
        span = (rank[len(occ):] - rank[:len(occ)]) % size[x]
        who = np.repeat(np.arange(len(occ)), span)
        offset = np.arange(len(who)) - np.repeat(np.cumsum(span) - span, span)
        segment = group[x[who]] + (rank[who] - group[x[who]] + offset) % size[x[who]]
        key, c_xy = np.unique(segment * len(m) + bigram[who], return_counts=True)
        segment = key // len(m)
        keep = length[segment] > 0
        entry, inverse = np.unique(((key[keep] % len(m)) * width + value[segment[keep]]) * width + c_xy[keep],
                                   return_inverse=True)
        yield (laws, pairs // vocab, m / n, entry // width ** 2, entry // width % width, entry % width,
               np.bincount(inverse, weights=length[segment[keep]]))
        lo = hi


def _tails(rows: int, q: np.ndarray, order: int) -> np.ndarray:
    """Per bigram and order k0 = 0..order, a bound on sum_(k > k0) C(R, k) (2q)^k >= ||the expansion's tail||_1
    (||Delta||_1 = 2q): its first term over 1 - its first ratio (the ratios fall with k), inf where that is not < 1."""
    k = np.arange(1, order + 2)
    first = np.array([float(math.comb(rows, int(v))) for v in k]) * (2 * q[:, None]) ** k
    ratio = 2 * q[:, None] * (rows - k) / (k + 1)
    return np.where(ratio < 1, first / np.where(ratio < 1, 1 - ratio, 1), np.inf)


def _groups(bigram: np.ndarray, i: np.ndarray, j: np.ndarray, rare: np.ndarray, k: np.ndarray):
    """(bigrams, their entries, c_x bound, c_xy bound below 16) per shape (path, order and rounded bounds), at most
    `BATCH` bigrams at a time."""
    starts = np.flatnonzero(np.r_[True, bigram[1:] != bigram[:-1]])
    bounds = [np.maximum.reduceat(i, starts), np.maximum.reduceat(np.where(j < BIGRAMS[-1], j, 0), starts)]
    tall, wide = (np.minimum(np.where(b < 4, b, 2 ** np.ceil(np.log2(b + 1)).astype(int) - 1), cap)   # 1, 2, 3, 7..
                  for b, cap in zip(bounds, (i.max(), BIGRAMS[-1] - 1)))
    shapes, which = np.unique(np.stack((rare, k, tall, wide), 1), axis=0, return_inverse=True)
    members = np.split(np.argsort(which, kind="stable"), np.cumsum(np.bincount(which))[:-1])
    entries = np.split(np.argsort(which[bigram], kind="stable"), np.cumsum(np.bincount(which[bigram]))[:-1])
    for shape, chosen, rows in zip(shapes, members, entries):
        cut = np.searchsorted(bigram[rows], chosen[BATCH::BATCH])
        for part, held in zip(np.split(chosen, np.arange(BATCH, len(chosen), BATCH)), np.split(rows, cut)):
            yield part, held, int(shape[2]), int(shape[3])


def _times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product of batched (c_x, c_xy) laws: c_x saturating at INPUTS[-1], c_xy truncated below BIGRAMS[-1]."""
    if b.shape[1] * b.shape[2] > a.shape[1] * a.shape[2]:
        a, b = b, a
    rows, cols = min(a.shape[1] + b.shape[1] - 1, INPUTS[-1] + 1), min(a.shape[2] + b.shape[2] - 1, BIGRAMS[-1])
    tail = np.cumsum(a[:, ::-1], 1)[:, ::-1]
    out = np.zeros((len(a), rows, cols))
    for i, j in zip(*np.nonzero(np.any(b, 0))):
        if j < cols:
            w, kept, span = b[:, i, j, None, None], max(min(a.shape[1], rows - 1 - i), 0), min(a.shape[2], cols - j)
            out[:, i:i + kept, j:j + span] += w * a[:, :kept, :span]
            if kept < a.shape[1]:
                out[:, rows - 1, j:j + span] += w[:, 0] * tail[:, kept, :span]
    return out


def _power(a: np.ndarray, exponent: int) -> np.ndarray:
    out = np.ones((len(a), 1, 1))
    while exponent:
        if exponent & 1:
            out = _times(out, a)
        exponent >>= 1
        if exponent:
            a = _times(a, a)
    return out


def _powers(base: np.ndarray, rows: int, order: int) -> np.ndarray:
    """Survival functions P(N >= t), t = 0..130, of N ~ base^(rows - k) (c_x saturated), k = 0..order."""
    law = _power(base[:, :, None], rows - order)
    padded = np.zeros((len(base), order + 1, INPUTS[-1] + 2))
    for k in range(order, -1, -1):
        padded[:, k, :law.shape[1]] = law[:, :, 0]
        if k:
            law = _times(law, base[:, :, None])
    return np.cumsum(padded[..., ::-1], -1)[..., ::-1]


def _table(survival: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """P(min(a + N, 129) in each n_in bin) per law and shift a."""
    top = survival.shape[-1] - 1
    return (survival[:, np.clip(_LO - shift[:, None], 0, top)] - survival[:, np.clip(_HI - shift[:, None], 0, top)])


def _expansion(pert: np.ndarray, survival: np.ndarray, rows: int) -> np.ndarray:
    """sum_k C(R, k) base^(R - k) pert^k on the cells below the last n_bg bin, base^(R - k)'s ``survival`` k = 0.."""
    term, total = np.ones((len(pert), 1, 1)), 0.0
    for k in range(survival.shape[1]):
        if k:
            term = _times(term, pert)
        total = total + math.comb(rows, k) * np.einsum("nab,nac->nbc", term @ _LOW[:term.shape[2]],
                                                         _table(survival[:, k], np.arange(term.shape[1])))
    return total


def cells(step_tokens: torch.Tensor, step_targets: torch.Tensor, held_tokens: torch.Tensor,
          held_targets: torch.Tensor, vocab: int) -> torch.Tensor:
    """Each held position's stratum (flat n_bg bin x n_in bin index)."""
    pairs, counts = torch.unique(step_tokens * vocab + step_targets, return_counts=True)
    held = (held_tokens * vocab + held_targets).reshape(-1)
    at = torch.searchsorted(pairs, held).clamp(max=len(pairs) - 1)
    n_bg = torch.where(pairs[at] == held, counts[at], 0)
    n_in = torch.bincount(step_tokens.reshape(-1), minlength=vocab)[held_tokens.reshape(-1)]
    return torch.as_tensor(_bin(BIGRAMS, n_bg.numpy()) * len(INPUTS) + _bin(INPUTS, n_in.numpy()))


def pseudo(rows: list[torch.Tensor], strata: list[torch.Tensor], weight: np.ndarray, failure: float,
           rounding: list[torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
    """(per replica r its jackknife pseudo-value N theta - (N - 1) theta_(-r), theta = sum_s w_s T_s / n_s the
    post-stratified mean of the N replicas' held positions ``rows`` (positions x columns) labelled ``strata`` (T_s, n_s
    stratum s's pooled row sum and count), theta_(-r) the same without replica r; per stratum its weight w_s and its
    part of the pseudo-values' mean, strata x (1 + columns); per replica the bound on its pseudo-value's shift under
    per-position shifts bounded by ``rounding`` (same shapes as ``rows``; None without it); the largest bias
    correction, mean less theta, in standard errors of the mean). Refused (`uncovered`, at coverage ``failure``) where
    a stratum of weight has fewer than `CONTRIBUTORS` effective replicas."""
    w = torch.as_tensor(weight.reshape(-1))
    replicas = len(rows)
    def summed(values):     # replicas x strata x columns: each replica's sums per stratum
        return torch.stack([torch.zeros(len(w), v.shape[1], dtype=v.dtype).index_add_(0, s, v)
                            for v, s in zip(values, strata)])
    n_r = torch.stack([torch.bincount(s, minlength=len(w)) for s in strata]).to(torch.float64)
    n = n_r.sum(0)
    thin = (w > 0) & ~(n.square() >= CONTRIBUTORS * n_r.square().sum(0).clamp(min=1))     # none held: thin
    if thin.any():
        raise LimitRefusal(uncovered(w[thin].sum().item(), failure))
    t_r = summed(rows)
    t = t_r.sum(0)
    scale = w / n.clamp(min=1)                                      # theta's coefficient on a position of s
    rest = w / (n - n_r).clamp(min=1)                               # theta_(-r)'s, on another replica's
    held = replicas * scale[:, None] * t                            # strata x columns: N w_s m_s
    left = rest[:, :, None] * (t - t_r)                             # replicas x strata x columns: theta_(-r)'s parts
    found = held.sum(0) - (replicas - 1) * left.sum(1)
    parts = held - (replicas - 1) * left.mean(0)
    bias = found.mean(0) - held.sum(0) / replicas
    se = found.std(0) / math.sqrt(replicas)
    correction = (bias.abs() / se).nan_to_num(0.0, posinf=math.inf).max().item()
    bound = None
    if rounding is not None:    # row r reads its own positions at N scale_s, another's at |N scale_s - (N - 1) rest_rs|
        d_r = summed(rounding)
        bound = ((replicas * scale)[:, None] * d_r
                 + (replicas * scale - (replicas - 1) * rest).abs()[:, :, None] * (d_r.sum(0) - d_r)).sum(1)
    return found, torch.cat([w[:, None], parts], 1), bound, correction
