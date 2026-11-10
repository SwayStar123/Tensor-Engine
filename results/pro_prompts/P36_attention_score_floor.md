# The init read of softmax attention whose scores and values are maps of one input

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Keep each statement finite-dimensional and
explicit (sums over finite index sets, integrals against a stated law) so that it can be formalised in Lean 4 / Mathlib.

## Why it is needed

A scaling engine derives per-tensor exponents in (width n, sequence length T). Its rule for attention's output
o = Σ_s p_s v_s at init reads the values as averaging down, E[o²] ≈ (1/T) E[v²] (positions independent). When q, k and
v are independent random linear maps of ONE input stream of fixed rank r, measurement contradicts this: at μP init
(scores q·k/d, so sd(z) ~ n^-½) and n = 64, r = 4, the ratio E[o²]/E[v²] is flat in T from T ≈ n·r on, at
≈ var(z)/r. A rule must read o ~ max(T^-½, sd(z)·ρ) v, which needs the scores' scale; declaring the read fully coherent
(o ~ v) is wrong on rays where T and n grow together. We need the exact leading terms, with remainder bounds.
The engine now reads the shared-input read as coherent (o ~ v) and reports, as an issue, the rays where measurement
disagrees. Your answer decides the proper fix: carrying the score scale ζ and the input rank ρ into attention's rule so
it reads part E's exponent max(−t/2, ζ − ρ/2) directly.

## Setting

Fix T ≥ 2 positions, a feature dimension n, and inputs h_1, …, h_T ∈ ℝ^n (fixed, conditioned on) with |h_s|² = n
(a normed stream). Gram C_sr = h_s·h_r / n, so C_ss = 1. Let W_q, W_k, W_v ∈ ℝ^{n×n} be independent with i.i.d.
N(0, σ²/n) entries (σ_q, σ_k, σ_v). One query u ∈ ℝ^n (fixed, |u|² = n).
Scores z_s = (W_q u)·(W_k h_s)·c (c > 0 a scale, μP: c = 1/n), weights p = softmax(z),
values v_s = W_v h_s, output o = Σ_s p_s v_s ∈ ℝ^n. Uniform weights w_s = 1/T.

## Given (you may use)

- p26 Theorem 9 (proved in Lean on the executed delta-rule scan): for keys and values whose fourth moments factor,
  E[k_s k_r v_s v_r] = Ck_sr Cv_sr, the state S_ij = Σ_s w_s k_s[i] v_s[j] has E[S_ij²] = Σ_{s,r} w_s w_r Ck_sr Cv_sr;
  for a Gram C of unit vectors in ℝ^r and w ≥ 0: Σ w_s² ≤ wᵀ(C∘C)w ≤ (Σ w)² ≤ r · wᵀ(C∘C)w.
- The delta-rule consequence: a sum Σ_s (q·k_s) v_s whose keys and values map one fixed-rank input is coherent
  (≍ T, not √T).
- Measured (this repo, 3 seeds, float64): E[o²]/E[v²] against the prediction wᵀCw + var(z)·wᵀ(C∘C)w: n = 64,
  T = 64 / 256 / 1024 / 4096: 0.0175 / 0.0091 / 0.0053 / 0.0041 against 0.0191 / 0.0085 / 0.0053 / 0.0043; n = 256:
  0.0161 / 0.0054 / 0.0020 / 0.0012 against 0.0158 / 0.0056 / 0.0021 / 0.0012; values of an independent input: the
  bilinear part vanishes. With c = 1/√n (sd(z) ≈ 1) the ratio is ≈ 0.15–0.2, flat in n and T, below the linear
  prediction (≈ 0.25–0.29).

## Claims to prove or refute

A. (Expansion, exact second moment at linear order.) Write o = v̄ + Σ_s w_s (z_s − z̄) v_s + R with v̄ = Σ w_s v_s,
   z̄ = Σ w_s z_s. Then, per coordinate, E[(v̄ + Σ_s w_s (z_s − z̄) v_s)_j²] = σ_v² wᵀCw + σ_v² σ_z² Σ_{s,r} w_s w_r
   C̃_sr C_sr, where σ_z² = E[z_s²] (one value for all s as C_ss = 1; give it in c, σ_q, σ_k, n) and C̃ is C
   centred by w (C̃ = (I − 1wᵀ) C (I − w1ᵀ)); the cross term vanishes (odd in W_k).
B. (Remainder.) Under max_s |z_s| ≤ M on the draw (or in L⁴), |R_j| ≤ K M² Σ_s w_s |v_s[j]| for an explicit K, so
   E[R_j²] = O(σ_z⁴) uniformly in T. Is the O(σ_z³) term zero by symmetry (z ↦ −z with W_k ↦ −W_k)?
C. (Floor.) Over inputs of rank r (h_s in an r-dimensional subspace, |h_s|² = n), the bilinear term is at least
   σ_v² σ_z² ((Σ w)² − E_c)/r for every T, E_c ≥ 0 the centring correction (give it explicitly; O(1/T)
   for w = 1/T?), so E[o²]/E[v²] ≥ σ_z²/r − O(1/T) − O(σ_z⁴): flat in T. Over inputs i.i.d. on the sphere of ℝ^n it is σ_z² (1/T + 1/n) up to constants.
D. (Any score scale, Gaussian inputs.) If the h_s are i.i.d. N(0, Σ) and T → ∞, then o → E[e^{z} v]/E[e^{z}] =
   Cov(z, v) a.s. (Stein), for every c, so E_W[|o|²]/n → σ_v² σ_z² tr(Σ²)/tr(Σ)² (state the normalisation) without a linear-order
   restriction. Give the finite-T correction.
E. (Exponents.) Conclude: with T = N^t, n = N, rank r = N^ρ (0 ≤ ρ ≤ 1), sd(z) = N^ζ (ζ ≤ 0), the read's exponent
   relative to the values is max(−t/2, ζ − ρ/2) (and the mean part's −β t/2, β ∈ [0, 1] the stated decay of the values'
   mean Gram, wᵀCw ≍ T^-β).
   Does the same hold with a causal mask (row t averages t keys) and for per-channel softmax pooling, where the logits
   are an input of scale N^ζ?
