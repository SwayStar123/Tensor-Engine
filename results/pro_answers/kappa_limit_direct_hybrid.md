# κ limit-direct recursion for the hybrid proxies (GDN, KDA)

Scripts and logs: `results/pro_answers/kappa_limit_direct_hybrid.d/` (`hybrid_ld.py` the recursion, `finite.py` the
real modules, `check_mixer.py`, `check_proxy.py`, `check_limit_model.py`, `bench.py`, `dump_law.py` → `law.json`,
`pickle_model.py`, `guard.sh`, `queue.sh` (the run queue under the shared lock); logs in `logs/`). Checkout 3f12b2d. Labels: **P** proved (here or a
named classical fact), **N** numerical (Monte Carlo / quadrature, with its se), **H** heuristic or stated.

## 1. The recursion (deliverables 1 and 3)

State: K, the stream Gram over the T = B·P token columns. K_0 = s_tok² [id_s = id_t] (coincident ids included).
Per block l = 0..3 (GDN / KDA: delta, delta, delta, attention):

    C = N(K) := K_st / sqrt(K_ss K_tt);   K += M_l(C);   C = N(K);   K += c_2 c_3 C ∘ κ_silu(C);   readout input: N(K_8)

| step | map | status |
|---|---|---|
| fresh matrices | every matrix is used once per forward, so given its input z the rows of W z are i.i.d. N(0, c_W z^T z / n) (c_W = std² × base fan-in) and the added rows of W_o Φ are i.i.d. N(0, c_o (1/n) Σ Φ Φ^T); the limit is the NNGP recursion on K (forward_hybrid Thm 1, §6) | P |
| stream RMSNorm | N(K) entrywise; eps = dtype eps dropped (relative effect ≤ 1.2e-7 / K_tt in float32, K_tt ≥ 1) | P (eps: bounded, dropped) |
| SwiGLU | c_2 c_3 C ∘ κ_silu(C), κ_silu(ρ) = Σ_k a_k² ρ^k, a_k Hermite coefficients of silu(√c_1 x) (60 terms, Gauss–Hermite 200 nodes; dropped tail 8e-17) | P, evaluated by quadrature |
| delta mixer | M(C) = c_o κ_gate(C) ∘ Ω(C) | factorisation P |
|  — gate | κ_gate(ρ) = E[σ(Z_s)σ(Z_t)], var c_g, corr ρ: Mehler series, b_0² = 1/4 exactly and b_k = 0 for even k ≥ 2 (σ − 1/2 odd); E gate = 1/2 exactly | P, quadrature |
|  — read | Ω_st = E[ô_s·ô_t]/64 over one head: q~,k~,v~ (64 rows each), b~, a~ i.i.d. N(0, c C) per matrix, taps N(0, s²) per conv (s per layer from the trace), causal per-sequence short conv, silu, L2-norm of q, k (clamp 1e-12), β = σ(b~), α = min(exp(−5σ(a~ − 4)), 1 − 2^−24) (GDN), the erasing delta-rule scan exactly, RMSNorm over 64 with eps 1e-6 kept | exact law (P); the expectation by Monte Carlo over i.i.d. heads (N, se reported) |
|  — KDA decay | f_down's init exponent is n^-1 (rules), so f_up(f_down z) has variance O(1/r): in the limit the logit is the constant −4, α_0 = exp(−5σ(−4)) = 0.913994 per channel | P (rule exponent read from the derivation, law.json) |
|  — common mode | m_t = E[gate_t[c] ô_t[c]] = ½ E[ô_t[c]] (exact ½); recorded per t | P (factor), N (E ô) |
| attention | c_o c_v E[(1/4) Σ_h A_h C A_h^T]: v integrated exactly (independent of A), A_h the causal softmax of a 4-query-head GQA group with QK RMS norm (c_q, c_k drop out; its eps dropped) and RoPE, sampled from the exact law | P (reduction), N (MC over kv groups) |
| B sequences | pair closure: each map's (a, b) block reads only the sub-Gram on sequences a ∪ b (attention, conv and scan act per sequence; N, SwiGLU entrywise), so each block of the B × 32 Gram has the law of a 1-sequence recursion per distinct sequence id-pattern or a 2-sequence recursion per distinct pair id-pattern (`proxy_gram_pairs`). The blocks are independent draws: the assembly is entrywise estimates, not a Gram (rows of positions with equal prefixes, e.g. two sequences sharing their first token, differ by MC noise; it can be indefinite) | P per block; the assembled matrix is not PSD-constrained |

Nothing is fitted. The Monte Carlo error of a recursion is measured by independent replicates (its spread carries the
propagation through later layers). Not done here (open): an a-priori radius in the style of limit_direct's Theorem 1
for the delta mixer, i.e. a first-order constant of Ω through the output RMSNorm (forward_hybrid's open item).

**Init law (H, flagged).** `law.json` is `graph_model(proxy_config(v, seq=8)).base_init` (the base values are the
trace's draws, equal at 8 and 32 positions on the entries compared; 32 positions need 7 GB). These are the realised
stds of one trace draw: c = std² × fan-in lies in 0.327–0.348 (b_proj with 1024 entries deviates most), taps
0.476–0.522; the recursion uses them as given, as the limit does. If the intended law is exactly 1/(3 fan_in) and 1/2,
replace them (one line in `law()`).

## 2. Validation

Error metrics (all scripts): per entry e = finite Gram − limit Gram over the upper triangle; "fluct." the rms of e
around its seed mean, × √n; "bias" the seed mean of e, its se from the seed spread and the limit's own MC se;
z = bias / se. Under a correct limit: fluct. × √n constant in n, bias at the se, mean z² ≈ 1 (t-tails: 1.1–1.2 at
12–24 seeds).

### 2b. One delta mixer, real llama.py module (N)

`check_mixer.py`: block 1's DeltaMixer at widths 1024 / 2048 / 4096 (16 / 32 / 64 heads), fed z with z z^T / n = C
exactly (Haar), C = block 1's input of the recursion on 2 × 32 ids with a cross coincidence at equal positions, one at
different positions and a within-sequence repeat; limit at 40000 heads (entry se ≤ 2.4e-4); 48 seeds per width;
2080 entries.

| variant | n | rms error | fluct. × √n | bias rms (se rms) | mean z² | max \|z\| |
|---|---|---|---|---|---|---|
| GDN | 1024 | 5.65e-3 | 0.179 | 8.2e-4 (8.2e-4) | 1.03 | 3.46 |
| GDN | 2048 | 3.97e-3 | 0.178 | 5.5e-4 (5.8e-4) | 0.95 | 3.49 |
| GDN | 4096 | 2.80e-3 | 0.177 | 4.1e-4 (4.1e-4) | 1.02 | 4.09 |
| KDA | 1024 | 5.58e-3 | 0.177 | 8.3e-4 (8.1e-4) | 1.11 | 3.56 |
| KDA | 2048 | 3.94e-3 | 0.176 | 5.5e-4 (5.8e-4) | 0.99 | 3.68 |
| KDA | 4096 | 2.80e-3 | 0.177 | 4.3e-4 (4.1e-4) | 1.12 | 3.67 |

Error ∝ n^-1/2 to 1% (0.177–0.179); no bias detected at 4e-4 rms per entry against entries of size 0.005 (cross
block) to 0.09 (diagonal), i.e. the mixer kernel, its cross-sequence common mode and the coincidence entries are
right to ~0.5% of the diagonal. KDA at finite width carries the O(1/r) decay noise of f_down (Prop. 1.4 of
forward_hybrid); not resolved at this se (expected, a second-order effect). Head statistics of the limit (the common
mode): ½ E ô_t[c] at t = 0, 8, 31: GDN 0.0031, 0.096, 0.131; KDA 0.0033, 0.092, 0.128 (se 6e-4).

### 2c. Whole proxy, readout input N(K_8), real modules (N)

`check_proxy.py`: limit = mean of 4 independent recursions (B = 1: 10000 heads / kv groups per layer, 56 s GDN /
51 s KDA each, entry se 1.4e-4; B = 4: 4000, 73 s each, se 1.8e-4). Ids: 1 × 32 with one within-sequence repeat;
4 × 32 adding two cross-sequence coincidences. "exact": the embedding rows conditioned on their Gram being its limit
(removes the dominant O(n^-1/2) embedding fluctuation; the law of everything after is unchanged).

| variant | B | n | embedding | seeds | rms error | fluct. × √n | bias rms (se rms) | mean z² | max \|z\| |
|---|---|---|---|---|---|---|---|---|---|
| GDN | 1 | 1024 | drawn | 24 | 3.26e-2 | 1.020 | 6.8e-3 (6.7e-3) | 1.19 | 4.92 |
| GDN | 1 | 2048 | drawn | 24 | 2.32e-2 | 1.026 | 5.0e-3 (4.7e-3) | 1.18 | 3.78 |
| GDN | 1 | 4096 | drawn | 24 | 1.65e-2 | 1.035 | 3.5e-3 (3.4e-3) | 1.15 | 3.49 |
| GDN | 1 | 1024 | exact | 16 | 2.21e-2 | 0.683 | 5.8e-3 (5.5e-3) | 1.24 | 3.80 |
| GDN | 1 | 4096 | exact | 16 | 1.13e-2 | 0.701 | 2.8e-3 (2.8e-3) | 1.10 | 3.11 |
| KDA | 1 | 1024 | drawn | 24 | 3.26e-2 | 1.019 | 6.8e-3 (6.6e-3) | 1.11 | 3.80 |
| KDA | 1 | 2048 | drawn | 24 | 2.32e-2 | 1.026 | 4.8e-3 (4.7e-3) | 1.12 | 3.71 |
| KDA | 1 | 1024 | exact | 16 | 2.23e-2 | 0.690 | 5.6e-3 (5.6e-3) | 1.22 | 4.90 |
| KDA | 1 | 4096 | exact | 16 | 1.11e-2 | 0.684 | 2.9e-3 (2.8e-3) | 1.22 | 4.52 |
| GDN | 4 | 1024 | exact | 12 | 2.17e-2 | 0.665 | 6.2e-3 (6.3e-3) | 1.21 | 5.91 (8128 entries) |
| GDN | 4 | 2048 | exact | 12 | 1.52e-2 | 0.659 | 4.4e-3 (4.4e-3) | 1.23 | 5.49 (8128 entries) |

Error ∝ n^-1/2 (constant 1.02–1.04 drawn, 0.68–0.70 exact); no bias at the se. Off-diagonal mean of N(K_8): GDN
0.0264, KDA 0.0267 (B = 1); B = 4 GDN 0.0149 overall, cross-sequence 0.0117: the hybrids' cross-sequence common mode
(zero for dense at distinct ids) is reproduced by the real modules within the se. The per-entry resolution is modest
(bias se 2.8e-3 at 4096 against off-diagonal entries ~0.01–0.03); a systematic per-entry error above ~1.3e-3 rms
would have raised mean z² visibly.

### 2a. The engine's LimitModel (N, reduced)

**Not obtained.** `check_limit_model.py` builds the `LimitModel` from `graph_model`'s pickled objects (8 s, 2.4 GB at
V = 1) and runs its init forward, then compares the readout input's particle Gram with the recursion. The forward did
not finish within the 30-min cap at V = 1 on 1 × 8 positions (`logs/limit_model_gdn_V1_P8.log`), nor earlier at V = 2
on 1 × 32 (> 25 min, stopped by a container restart, `logs/limit_model_probe.log`); V = 16–64 also needs the explicit
50304 × 256V embedding and readout arrays (1.6 GB each at V = 16, float64), over the 5 GB budget. The script is ready
for a larger box (`python check_limit_model.py <pkl> gdn V B P seeds`). What stands in for it: (b) checks the
recursion against the real modules, which the LimitModel claims to represent; whether the LimitModel's order-0
coefficients agree with this recursion at finite V is untested here.

### 2d. Pair closure (P per block; check N)

`bench.py` at B = 4 (2 + 2 replicates, 4000 heads): direct T = 128 recursion against the pair closure: difference rms
3.5e-4 at the MC level, median |z| 0.84 (null for 2-replicate se ≈ 0.82; mean z² is meaningless with 2 replicates).
This checks entrywise means only. The assembled matrix keeps no Gram constraint across blocks (equal-prefix rows,
positive semidefiniteness), so a consumer that needs a Gram (a Cholesky, a quadratic form) must run the joint recursion.

## 3. Run time per forward Gram (2 threads, shared VM; N)

| batch | method | heads / groups per layer | time | entry MC se of one Gram |
|---|---|---|---|---|
| 1 × 32 | direct | 4000 | 17 s | ~4.5e-4 |
| 1 × 32 | direct | 10000 | 51–56 s | ~2.8e-4 |
| 4 × 32 | direct | 4000 | 74 s (73 s in the check) | ~3.5e-4 |
| 4 × 32 | pair closure | 4000 | 104 s (1 + 3 classes) | same |
| 256 × 32 | pair closure | 4000 | ~1 sequence class + ~515 pair classes (3 draws of uniform ids over 50304: 508, 523, 515; one or more cross coincidences make a class) → ≈ 515 × ~35 s ≈ 5 h; all-distinct ids: 2 recursions, ~50 s | — |

The direct T = 8192 recursion is not feasible (a T × T root and 258 T-dimensional rows per head). The cost of the
256 × 32 Gram is the coincident-pair classes; cheaper treatments (a first-order perturbation of the clean pair
recursion in the coincidence, or sharing heads across classes as common random numbers) are open.

## 4. Open

- No a-priori error radius for the delta mixer (the analogue of limit_direct's Lemma A3 through the output RMSNorm);
  the se here is the replicate spread, not a certificate. Same for the attention layer (limit_direct's A3 applies).
- The init law is the trace's realised draw stds (§1, H); the recursion takes any law.
- LimitModel comparison only at reduced size (§2a); V = 16–64 not run (memory / time budget).
- 256 × 32 not run end to end (§3).
- Not run in the budget: KDA at 4 × 32 against the real modules (the recursion runs; the GDN 4 × 32 check and the
  KDA 1 × 32 checks cover the same code paths), KDA 1 × 32 drawn-embedding at n = 4096.
