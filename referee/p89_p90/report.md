# P89 / P90 referee report

Inputs: `pro_prompts/P89_sign_atoms_limit_only_ties.md` + `pro_answers/p89.txt`, and
`pro_prompts/P90_sign_readout_atom_rates.md` + `pro_answers/p90.txt`, all on origin/pro-answers. Prior report:
`pro_answers/verify/p80.md`.

Scripts (this branch):
- `referee/p89/attention_mc.py`
- `referee/p89/example14_mc.py`
- `referee/p90/rates_mc.py`

Raw summary lines of the full runs:
- `attention_mc.py`: `ALL PASS`;
- `example14_mc.py`: `ALL PASS`;
- `rates_mc.py --only=known|k4|partial|sec7|sbfail`: `ALL PASS` for each.

The first unsplit `rates_mc.py` run was killed by the out-of-memory killer (the quadrature grid was trials × 6001). I
capped the chunk size in commit 82fc484 and reran every case.

## Summary

Neither answer has a wrong proof step. I re-derived each one, and every numerical claim reproduces at widths up to
m = 16384 (m = 65536 for P90 §6).

- **P89.** The answer corrects the prompt: on a limit-only tie, the hidden-fluctuation term of the gradient is
  readout-**odd** and the readout-fluctuation term is **even**.
  - The worked example is exact for the model it specifies: orthogonal block embeddings.
  - Its curvature formula, η²λ²/π²·arctan(v/q), does **not** carry over to Gaussian embeddings, the engine's default.
    There the referee-derived and simulated limit is η²λ²/π²·v/(v+q) (GAP W-2).
  - "E a unchanged" is proved only under an extra symmetry. The answer's own counterexample uses a non-μP construction
    (GAP W-1).
- **P90.** The answer proves explicit m^{-1/2} bounds and an O(1/m) population-integral approximation.
  - It shows by counterexample that the prompt's a₁ = E[−(H₀F_held)ᵀW] misses a boundary term.
  - Simulation confirms everything. The decisive check is K = 4: the measured √m-coefficient is 0.6577 ± 0.0022 against
    57/40·q* = 0.6564, and the prompt's α = 0.1727 is excluded.
  - **Engine bug (W-3).** The same boundary term appears in an engine-shaped case: identical rows with a partial tie. So
    the P80 engine rule "optionally report a₁ = E[−(H₀F_held)ᵀW]" is wrong except on fully tied events.
  - The small-ball condition (SB) is necessary for the m^{-1/2} rate. When it fails (P(0 < S ≤ s) ∝ √s), the measured
    rate is m^{-0.28}, against a predicted m^{-1/4}.

---

## P89: limit-only ties

### Method

The model is the answer's §7:
- two tokens; one causal attention layer at the second position, scores (W_Qu)ᵀ(W_Kv)/m;
- no residual; values W_V; readout R = (λ/m)Z; K = 2;
- training batch {(AB, 1), (BA, 2)};
- sign step −(η/m)·sign(g) on W_V;
- held row uniform on the same two examples.

The checks:
1. **Exact reduction.** Brute-force torch autograd on the full m×m matrices matches the answer's exact finite-width
   reduction ((7.3)–(7.6), (8.16), (8.20)) pathwise. The maximum difference is 1.7e-16 over 100 initialisations at
   m = 64 and 20 at m = 256, for both block and Gaussian embeddings. The gradient sign field equals (7.5) exactly.
2. **Width sweep.** An exact low-dimensional sampler of the same law (the conditional Gaussian representations of
   (7.9)), 200k trials, m = 64, 256, 1024, 4096, 16384. Parameters (v, q) = (1, 1) and (1, ½), with η = λ = 1.

### Verdict table

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| L1 (1.1)–(1.4) softmax bounds | proved | **CORRECT** | Re-derived: row sums 2p_k(1−p_k) ≤ ½; ‖q″‖₁ ≤ 2V ≤ ‖z‖². |
| T2 (2.3)–(2.8): normalised gradient = O + E + ρ, limit sign sgn(O + E) | proved | **CORRECT** | Algebra re-derived. Example: P(sgn X± ≠ sgn(F±Y)) = 0.0223 / 0.0114 / 0.0056 / 0.0028 / 0.0014 for m = 64…16384 (v = q = 1), with √m·mismatch ≈ 0.18 constant. |
| L3 (2.12)–(2.14) sign-stability bound | proved | **CORRECT** | Union bound plus Markov; the choice of t was re-derived. |
| §3 (3.1) parity: O odd, E even | proved | **CORRECT** (corrects the prompt) | O = Σr₀ᵀB carries R, so it is odd. E = Σ(H₀F)ᵀA is odd × odd, so even. Example: D_jY is odd and D_jF is even. |
| C4 non-Gaussianity (moments 9, 36) | proved | **CORRECT** | E U⁴·E(F+Y)⁴ = 3·12 = 36. The global factor F ± Y is still Gaussian once the local sgn D_j is factored out, so the prompt's "Gaussian" holds at the global level. |
| P5 linear-plus-quadratic form; zero-atom criterion | proved | **CORRECT** | Standard. |
| T6 (4.1)–(4.2) parity split of the sign | proved | **CORRECT** | Case analysis; the boundary {\|E\| = \|O\|} is null. |
| T7 (4.3)–(4.7): ΔEa = −E[r₀ᵀW_even]; ΔEb with cross and acceleration terms | proved | **CORRECT** | Parities re-checked. V and Q are odd in R for a fixed direction. Q(U,U) and Q(V,V) are odd; Q(U,V) is even. |
| P8 (4.8)–(4.9): an extra involution Y ↦ −Y gives ΔEa = 0 | proved | **CORRECT**; **GAP** in scope (W-1) | Example, held first-position A (γ = 1, so W has an even part): √m·E a = 0.12, 0.11, 0.16, 0.04, 0.15 (± 0.11 at m = 16384), hence E a = O(m^{-1/2}) → 0. The answer does not show the symmetry holds in μP graphs. |
| L9 (4.10)–(4.11) passage to expected loss derivatives | proved | **CORRECT** | Re-derived (‖H₀‖ = 1/K, (1.2), (1.3)). |
| T10 (5.1)–(5.4) joint hidden/readout law; C11 (5.5)–(5.6) dimension | proved | **CORRECT** | Conditional Gaussianity plus characteristic functions; rank(P⊗Q) = (K−1)·rank Q. |
| P12 (5.7)–(5.8) and the ξ̄ counterexample | proved | **CORRECT** | √m·(1/m)Σ(ξ_j + ξ̄) = 2√m·ξ̄ ~ N(0, 4). |
| P13 (5.9)–(5.11) iid-mean CLT with rates | proved | **CORRECT** | Taylor of e^{ix}; \|aᵐ − bᵐ\| ≤ m\|a − b\|; delta method. |
| Ex14 (6.1)–(6.5): mean gain moves | proved | **CORRECT**; non-μP construction | Direct simulation at m = 256, 1024, 4096, 16384, 100k trials. E a_H = −0.3640, −0.3657, −0.3675, −0.3652 (± 0.0014) vs −0.36755. E b_H = 0.3189, 0.3189, 0.3196, 0.3166 (± 0.0014) vs 0.31831. The zero-residual gradient is nonzero at every width. It relies on an O(1) random held-feature scale Y_m = m^{-1/2}Σξ_j, which μP never builds (W-1). |
| §7.2 exact equations (7.3)–(7.7) | proved | **CORRECT** | Pathwise against autograd, 1e-16. |
| §7.3 environment (F, Y), (7.9)–(7.11), dimension 2 | proved | **CORRECT** | Pathwise E\|ṫ_AB − W(F,Y)\| = 0.096, 0.049, 0.025, 0.0125, 0.0061 for m = 64…16384. It halves with each ×4 in m, so (F, Y) suffices. |
| (7.12)–(7.19) limit sign, corrected W, parities | proved | **CORRECT** | Same evidence. Sign mismatch where A ≠ 0: 0.017 → 0.0011. |
| (7.20)–(7.23): E a → 0; E b → η²λ²/π²·arctan(λσ_v/(σ_qσ_k)) | proved | **CORRECT for orthogonal block embeddings**; **GAP** for the engine (W-2) | v = q = 1, m = 64…16384: E b = 0.08156, 0.08028, 0.07979, 0.07966, 0.07988 (± 0.00018) vs 0.07958. v = 1, q = ½: 0.11343, 0.11235, 0.11235, 0.11209, 0.11242 (± 0.00017) vs 0.11218. |
| (7.24): limit tie vs exact tie, ratio P_F | proved | **CORRECT** | At m = 16384: exact-tie E b 0.15916 vs 0.15915; ratio 0.502 (pred 0.500) and 0.703 (pred 0.705). |
| (8.3) E\|X± − (F±Y)\| ≤ C₀/√m | proved | **CORRECT**, loose | m = 16384: 0.0069 ≤ 0.051 (v = q = 1). |
| (8.4) sign mismatch ≤ D₀m^{-1/4} | proved | **CORRECT**, loose | The true rate is m^{-1/2}: 0.0014 ≤ 0.34 at m = 16384. |
| (8.13)–(8.14): E a_m = ηλs₀/(2π√m) + O(1/m) | proved | **CORRECT** | \|E a − lead\| ≤ 5.2e-5 at every width, against bounds of 3e-2 down to 1.2e-4. m = 16384: 0.001758 vs 0.001758. |
| (8.15): 0 ≤ E a_m ≤ ηλ(v+2q)/(2√(2m)) | proved | **CORRECT** | min a > 0 in all trials. |
| (8.19) curvature bound | proved | **CORRECT**, loose | \|E b − b∞\| ≤ 0.002, against bounds ≥ 0.10. |
| §9 five-certificate engine rule | proved | **CORRECT** as sufficient conditions | Certificate 2 (the fluctuation law Γ) is the open engine work. |

### Failing steps and corrected statements

**W-1 (GAP): Prop 8 scope, and the reach of Ex14.**
- *Failing step.* The answer proves ΔEa = 0 only under an extra involution j, and shows by Ex14 that ΔEa can be
  nonzero. But Ex14 needs a held feature with an O(1) random scale Y_m = m^{-1/2}Σξ_j, i.e. a √m-normalised
  contraction. In μP every non-readout scalar contraction is (1/m)Σ, which is deterministic in the limit, so Ex14 says
  nothing about μP graphs.
- *Corrected statement (conjecture, Q1).* Take a μP graph, let Y be the √m-scaled first correction of the tie
  combination, and condition on all law-of-large-numbers limits. Then:
  - Y is a centred Gaussian, independent of the readout Gaussians (T10);
  - the held tangent map V and the acceleration map Q depend on Y only at o(1);
  - hence j: Y ↦ −Y applies, giving ΔEa = 0 and ΔEb = E[W_evenᵀH₀W_even] + E[W_oddᵀH₀W_odd] +
    2E[r₀ᵀQ(S₀ + S_odd, S_even)].
- *Evidence.* The worked example agrees: the γ = 1 held row has W_even ≠ 0 and E a → 0.

**W-2 (GAP): the worked example's closed form depends on the embedding law.**
- *Failing step.* (7.17) and (7.23) use orthogonal deterministic block embeddings. Then the sign field has only two
  column types, sgn(F ± Y), which is where P_F = (2/π)·arctan(v/q) comes from. The prompt and the engine's μP setting
  use i.i.d. Gaussian embeddings. There each column b carries its own (s_b, d_b), i.i.d. N(0, ½), and the LLN averages
  over them.
- *Corrected statement (referee-derived; numerical).* For Gaussian embeddings and held rows AB/BA (γ = 0), with
  v = λσ_v and q = σ_qσ_k:
  - per coordinate, ḣ_j = −(η/√π)·sgn(D_j)·(F + γY)/√(F² + Y²);
  - the contrast velocity is ṫ → −(2ηλ/π)·F/√(F² + Y²);
  - E b → η²λ²/π² · E[F²/(F² + Y²)] = η²λ²/π² · v/(v + q);
  - √m·E a → ηλ·E√(F² + Y²)/(2π);
  - E a → 0, and the environment dimension stays 2.
- *Evidence* (m = 4096, 50k trials):
  - v = q = 1: E b = 0.05067 ± 0.00016 vs 0.05066, with the block formula's 0.07958 excluded. √m·E a = 0.1991 vs
    0.1995. Pathwise E\|ṫ − W(F_m, Y_m)\| = 0.0106.
  - v = 1, q = ½: E b = 0.06752 vs 0.06755, with the block formula's 0.11218 excluded. √m·E a = 0.1537 vs 0.1538.
- *Consequence.* An engine rule must evaluate W = E_col[held value input_b · sgn(F·s_b + Y·d_b)] over the actual column
  law, not quote arctan.

### Engine consequences: derive or refuse limit-only ties

- **Refuse by default; the refusal is about the O(1) constant, not the exponents.**
  - The width exponents are unchanged: E b = Θ(1) and E a = Θ(m^{-1/2}), as for exact ties.
  - The constant of b drops by a factor in [0, 1] relative to the exact-tie treatment: P_F for block embeddings, and
    v/(v + q) for Gaussian ones.
  - That factor depends on base constants of other groups (σ_qσ_k against λ_Rσ_v) and on the embedding law.
- **The leading model is wrong here.** With tied signs set to 0 it predicts b = 0 for the whole group on this event,
  while the true value is Θ(1).
- **Derive only with these certificates (answer §9):**
  1. the fluctuation covariance Γ of the tie combination. It needs O(1/m) cross-coordinate covariances (5.7), a
     second-order Tensor Programs computation that the master theorem does not give;
  2. the column law of the sign-field arguments;
  3. a zero-set certificate;
  4. the Q1 symmetry, so that E a is unchanged.
- **Derivable now: uniform-attention ties at initialisation.** Y = √m(ℓ_A − ℓ_B)/2 is a product-of-Gaussians
  contraction with variance σ_q²σ_k²·‖e_A − e_B‖²/(2m). It is exact via T10 and P13. Generalising it is Q2.
- **Detection.** This makes P80's GAP-2 concrete: exact-identity ties (value numbering) keep the P80 readout rule.
  r⁰ relations that hold only in the limit, such as uniform attention or x_AB = (x_A + x_B)/2, need the certificates
  above.

### Lean candidates (tied to the engine)

1. `sign_parity_split` (T6): for reals E, O with \|E\| ≠ \|O\|,
   ½(sgn(E+O) + sgn(E−O)) = sgn E·1{\|E\| > \|O\|} and ½(sgn(E+O) − sgn(E−O)) = sgn O·1{\|O\| > \|E\|}.
   This is the decomposition a limit-tie rule applies.
2. `two_parity_increment` (T7, (4.4)–(4.6)): under a law-preserving involution with v₀ even, W_even even and W_odd odd,
   E[r₀ᵀ(v₀+W)] = E[r₀ᵀv₀] + E[r₀ᵀW_even], and the quadratic form expands as displayed. This extends P80 candidate 3,
   `odd_atom_increment`.
3. `gauss_angle_prob` / `gauss_ratio_mean`: P(v\|U\| > q\|V\|) = (2/π)·arctan(v/q), and
   E[v²U²/(v²U² + q²V²)] = v/(v + q), for independent standard normals. These are the evaluators for the block and
   Gaussian-embedding rules.
4. `softmax_second_order` (L1 (1.4)): ‖p(z) − p(0) − H₀z‖₂ ≤ ‖z‖²/2. Shared by P89 T2 and P90 §3.
5. `sign_stability` (L3): P(sgn g ≠ sgn T) ≤ P(\|T\| ≤ t) + δ/t, and the optimised form (2.13).

---

## P90: finite-width rates of the readout correction

### Evidence

**Known example** (one token, K = 2, B = 2, q = 0.7, λ = λ_R = 1). This is the prompt's table, extended.

| m | 64 | 256 | 1024 | 4096 | 16384 |
|---|---|---|---|---|---|
| E[a_G − a_lead], exact sampler + Z-quadrature, 200k trials | 0.0236091 | 0.0118119 | 0.0059070 | 0.0029542 | 0.0014771 |
| ± | 9.4e-6 | 2.4e-6 | 5.9e-7 | 1.5e-7 | 3.7e-8 |
| full readout-matrix simulation, 40k antithetic trials | 0.02368 ± 0.00020 | 0.01165 ± 0.00010 | 0.00584 ± 0.00005 | 0.00295 ± 0.00002 | — |
| a₁/√m, a₁ = 0.189066 | 0.0236333 | 0.0118167 | 0.0059083 | 0.0029542 | 0.0014771 |
| difference (exact sampler − a₁/√m) | −2.4e-5 | −4.7e-6 | −1.4e-6 | +1.4e-9 | +1.2e-8 |
| bound (8.2) | 1.2e-3 | 1.5e-4 | 1.9e-5 | 2.4e-6 | 3.0e-7 |
| m·(E b − 2/π − (1−s²)/m), pred. −s²/2 = −0.31831 | −0.32602 | −0.32020 | −0.31870 | −0.31845 | −0.31835 |

- The full simulation equals the exact reduction (8.5) pathwise.
- E a_lead = A₀ at every width: 0.1267–0.1290 ± 0.0010 vs 0.12766.
- So b₁ = 0, and the 1/m coefficient of (8.3) is confirmed.

**§6 counterexample** (K = N = 4, V = (1,3,0,0), H = 1). The features are deterministic, so the finite-width law equals
the population law. 2e7 antithetic draws (z ↦ −z).

| m | 64 | 256 | 1024 | 4096 | 16384 | 65536 | pred. |
|---|---|---|---|---|---|---|---|
| √m(E a − ¼) | 0.6404 | 0.6522 | 0.6548 | 0.6563 | 0.6571 | 0.6577 ± 0.0022 | 57/40·q* = 0.6564 (α = 0.1727 excluded) |
| √m(E b − 7/8) | −0.0061 | 0.0089 | 0.0160 | 0.0196 | 0.0214 | 0.0224 ± 0.0004 | q*/20 = 0.0230 (β = −0.0576) |
| E s₁/t | −0.625 | −0.640 | −0.643 | −0.645 | −0.646 | −0.647 | −7/5·q* = −0.645 |

**§7 law with ε = 0 (no oscillation).** V = (1, 1+S), H = 1, S = 0 with probability ¼, else Uniform(0,1]. Finite
width uses 40k antithetic trials; the population uses 2e7.

| m | 64 | 256 | 1024 | 4096 | pred. |
|---|---|---|---|---|---|
| population (𝒜(t) − A₀)/t | 1.4727 | 1.3013 | 1.2250 | 1.1887 | a₁ = α + 2c₀E X = 1.1544 (α = 0.1397) |
| finite √m(E a_m − A₀) | 1.4755 ± 0.0071 | 1.3015 ± 0.0058 | 1.2188 ± 0.0053 | 1.1846 ± 0.0051 | — |
| m(E a_m − 𝒜(m^{-1/2})) | +0.02 ± 0.06 | +0.00 ± 0.09 | −0.20 ± 0.17 | −0.26 ± 0.33 | \|·\| ≤ 2M*𝒟₁ ≤ 6868 |
| finite √m(E b_m − 5/8) | −0.557 | −0.844 | −0.936 | −0.977 | b₁ = −2c₀E X = −1.015 |

- Oscillating law (ε = ¼, ω = 1/10), population level: (𝒜 − A₀)/t = 1.4099 ± 0.0002 at t = 3.4e-21
  (ω·log t ≡ π/2) and 0.9030 ± 0.0002 at t = 1.5e-7 (≡ 3π/2). The difference, 0.507, exceeds 3/16.
- The curvature part at t = 1e-21 is below double precision and was not tested.

**(SB) violated.** P(0 < S ≤ s) = ¾·√s, otherwise as §7.

| m | 64 | 256 | 1024 | 4096 | 16384 |
|---|---|---|---|---|---|
| E a_m − A₀ | 0.33795 | 0.21817 | 0.14748 | 0.10192 | 0.07079 ± 0.00022 |
| m^{1/4}(E a_m − A₀) | 0.956 | 0.873 | 0.834 | 0.815 | 0.801 |

- Fitted exponent −0.280. The referee prediction is 2c₀·E√X·m^{-1/4} = 0.781·m^{-1/4}; m^{-1/2} is excluded.

**Partial tie, engine-shaped** (one token, H ~ N(0,1), K = 4, training labels (1,1,2,3), held label law
q = (0.1, 0.4, 0.4, 0.1)). This is W-3.
- Population (𝒜 − A₀)/t = 0.3306 ± 0.0001 at t = 0.02 and 0.3309 ± 0.0003 at t = 0.005.
- Finite-width (full readout matrix) √m·E[a_G − a_lead] = 0.3319 ± 0.0018, 0.3279 ± 0.0023 and 0.3285 ± 0.0033 at
  m = 256, 1024, 4096.
- Referee formula: 0.3308. The prompt / P80 value α = 0.2757 is excluded.

### Verdict table

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| (SB) must exclude the exact atom | proved | **CORRECT** (corrects the prompt) | With an atom, P(\|G\|/‖V‖ ≤ z) ≥ π_k > 0, so the prompt's condition could never hold. |
| §3.1 softmax estimates (3.1)–(3.2) | proved | **CORRECT** | Var_p(x) ≤ (b−μ)(μ−a) ≤ ‖x‖²/2. |
| §3.2 (3.3) spherical small ball P(\|S₁\| ≤ x) ≤ 2√D·x | proved | **CORRECT** | Re-derived. |
| §3.3 (3.4) sign-error lemma, J_k | proved | **CORRECT** | Re-derived, including the R·S₁ representation and the rank-r variance floor λ_R²ρ_K²c‖V‖². |
| §2 (2.3)–(2.6) explicit O(m^{-1/2}) bounds | proved | **CORRECT**, loose | K = 4: C_A = 101.5 against a measured coefficient of 0.66. The sbfail run shows the rate fails without (SB). |
| §3.5 (3.9) Gaussian covariance replacement, constant (4K + 8 + √(2K))v | proved | **CORRECT** | Density score/Hessian identities and the Chebyshev split were re-derived. |
| (2.7)–(2.8): \|E a_m − 𝒜(m^{-1/2})\| = O(1/m) | proved | **CORRECT** | §7 law: m·\|diff\| ≤ 0.3 ± 0.3, against the claimed 6868. |
| §4 unbounded-H extension; Gaussian constants | proved | **CORRECT** | The u₂ polynomial d⁴ + 10d³ + 25d² + 24d was checked symbolically (sympy). The constant σ_H√(r + 2/π) is valid; σ_H√r already suffices. |
| §5 decomposition a₁ = α + α_bd, remainders (5.5)–(5.10) | proved | **CORRECT** | Confirmed by the K = 4, §7 and partial-tie runs. |
| (5.11) closed form for α | proved | **CORRECT** | Reproduces √2/π per balanced event in the known example. |
| §5.3: fully tied events give α_bd = 0 | proved | **CORRECT** | Known example. K = 2 is always fully tied, since G₂ = −G₁. |
| §6 (6.1)–(6.2) counterexample | proved | **CORRECT** | Table above. |
| §7 small ball does not imply a first-order coefficient (7.1)–(7.8) | proved | **CORRECT** | (7.1), u₀, A₀ = −3/4 and B = 5/8 re-derived; the ε = 0 boundary term and the oscillation confirmed. (7.7) itself is untestable at reachable m: one period is about 126 in log m. |
| §8 (8.1)–(8.4) known example | proved | **CORRECT** | Table above. |
| §9 engine rule | proved | **CORRECT**; **GAP** for partial ties | Gives no boundary term the engine can evaluate (W-3). |

### Failing steps and corrected statements

**W-3 (GAP; it also corrects P80's engine rule): the boundary term on engine-shaped partial ties.**
- *Failing step.* The answer shows α_bd ≠ 0 only in contrived laws (§6 deterministic features; §7). P80's rule
  ("optionally report a₁ = E[−(H₀F_held)ᵀW]") assumes α_bd = 0 for every exact-tie readout atom.
- *What goes wrong.* With identical rows, the tied class k has gradient N·(p_k(f) − 1/K)·x_j. Its sign boundary
  p_k = 1/K is shifted at O(t) relative to (H₀F)_k = 0 by the second-order softmax term.
- *Corrected statement (referee-derived; numerical).* Setup: one token, features H ~ N(0,1), training counts n_k, held
  label law q, s = √(2/π). Then

  a₁ = λλ_R·s · Σ_{k tied} [ (1/K)·√((K−1)/K)·√(2/π) − (1/K − q_k)·(K−2)/√(2πK(K−1)) ],

  where the second term is α_bd.
- *Origin of the second term.* For w = F_k − F̄ and V_emp = (1/K)Σ(F_l − F̄)²:
  - P(p_k(tF) > 1/K) = ½ − (t/2)·f_w(0)·E[V_emp \| w = 0] + O(t²);
  - f_w(0) = 1/√(2π(K−1)/K) and E[V_emp \| w = 0] = (K−2)/K.
- *Special cases.*
  - α_bd vanishes for K = 2, and on fully tied events (Σ_k (1/K − q_k) = 0 over all classes).
  - It also vanishes for partial ties whose held label law is uniform on the tied classes.
- *Evidence.* The formula gives 0.3308; measured 0.3306 / 0.3309 (population) and 0.3319 / 0.3279 / 0.3285 (finite
  width).
- *Disclosure.* My first version of this constant used E[V_emp \| w = 0] = (K−1)²/K² and gave 0.3377. The population
  run excluded it.

**W-4 (scope note, not an error): the bounds are loose and need (SB).** The certified rate C_A/√m overshoots by about
150× (K = 4). The rate genuinely needs (SB): under P(0 < S ≤ s) ∝ √s, the measured rate is m^{-0.28} and the predicted
rate m^{-1/4}.

### Engine consequences: can the readout correction carry a finite-width error term?

Yes, in two forms.

1. **Certified rate:** \|E a_m − A₀\| ≤ C_A/√m + 2M*𝒟₁/m, and the same for b ((2.3)–(2.6), or §4 for Gaussian H).
   - The constants (π_k, c, T, D, v, ℓ_k) come from the column law the engine already samples.
   - ℓ_k needs a checked (SB). Kinked or atom-dense laws can break it, and then the engine must not quote m^{-1/2}.
2. **Population integrals:** 𝒜(m^{-1/2}) and 𝓑(m^{-1/2}), certified to O(1/m) by (2.7)–(2.8).
   - These are m-dependent values, not coefficient × power.
   - They fit the engine only as a reported finite-width correction at a stated m.

**A fixed a₁/√m term:**
- Report it only on fully tied events: all of K = 2, and P80's `known`, `k3b3` and `rank2` cases.
- On partial ties, add α_bd (closed form above for identical rows; the general formula is Q3) or refuse the
  first-order term.
- Amend P80's derive-or-refuse rule accordingly.
- b₁ = 0 holds for the known example only. It is 0.023 for K = 4 and −1.015 for §7.

### Lean candidates (tied to the engine)

1. `sphere_small_ball` (3.3): for S uniform on S^{D−1}, D ≥ 2: P(\|S₁\| ≤ x) ≤ 2√D·x. This is the core of the
   certified rate.
2. `full_tie_boundary_cancels` (§5.3): with exchangeable class columns, E d_t ∝ 1 and r₀ᵀ1 = 0, so r₀ᵀE Δ_t = 0. This
   is the condition under which the engine may report a₁ = α.
3. `known_example_a1` (8.1)–(8.2): a₁ = τλλ_R√2/π, with the explicit m^{-3/2} remainder. Its inputs are elementary
   moment bounds: E Q_m² = 1 + 2/m, Var S_m = (1−s²)/m, and 0 ≤ x − tanh x ≤ x³/3.
4. `partial_tie_boundary` (after Q3): lim_{t→0} t⁻¹·E sgn(p_k(tF) − 1/K) = −(K−2)λ_R/√(2πK(K−1)) for F ~ N(0, λ_R²I_K).
   It supports the W-3 rule.
5. `softmax_second_order`: shared with P89 candidate 4.

---

## Follow-up prompts for gpt-6-pro

Each prompt is for a NEW chat. Order: Q1 → Q2 (Q2 assumes Q1's conclusion); Q3 is independent. Paste the preamble at the
top of each.

**Preamble.** Give complete results with full proofs. Label every claim **proved**, **heuristic** or **numerical**,
with explicit hypotheses and constants. If a target is false, give the counterexample and the strongest true
replacement. Write everything in the reply; no attached files.

**Common setting (Q1, Q2).**
- Width m → ∞, K classes, N training rows, depth and sequence length fixed.
- μP initialisation: hidden weights i.i.d. N(0, σ²/fan_in); token embeddings i.i.d. N(0, 1).
- Readout R = (λ_R/m)Z, with Z i.i.d. N(0,1); it is untied and used only at the output: f_i = R x_i.
- One first step on a hidden group h (coordinates indexed by width), by sign descent: θ ← θ − c·η_h·sign(g).
- On an independent held-out batch, at c = 0:
  - a = −dL_held/dc = −E[rᵀḟ] and b = d²L_held/dc² = E[ḟᵀHḟ] + E[rᵀf̈];
  - r = p − e_y and H = diag p − ppᵀ;
  - in the limit, r₀ = 1/K − e_y and H₀ = (I − 11ᵀ/K)/K.
- A *limit-only tie* is a positive-probability data event on which the leading gradient Σᵢ r₀ᵢᵀRJᵢ vanishes in the
  normalised m → ∞ limit but not at finite width.
- Known result. On tied coordinates the normalised gradient converges to O + E. O = Σᵢ r₀ᵢᵀBᵢ is odd under R ↦ −R,
  where B is the readout contraction of the first hidden fluctuation. E = Σᵢ(H₀Fᵢ)ᵀAᵢ is even, where F = lim √m·f_train
  and A is the leading readout contraction. The limiting sign is sgn(O + E). With S_even = sgn E·1{\|E\| > \|O\|} and
  S_odd = sgn O·1{\|O\| > \|E\|}:
  - the change in mean gain is ΔEa = −E[r₀ᵀV(S_odd)], with V the limiting tangent map;
  - it vanishes under an extra involution Y ↦ −Y that fixes E, r₀, V and the leading signs;
  - a counterexample to ΔEa = 0 is known when the held feature itself has an O(1) random scale Y_m = m^{-1/2}Σξ_j.

**Q1. Symmetry certificate for μP graphs.**
- Setting: as above, restricted to μP graphs in which every non-readout scalar contraction is (1/m)Σ (deterministic
  limit) and the output passes only through R.
- Prove or refute, for every limit-only tie: Y (√m times the first correction of the tie combination), conditioned on
  all law-of-large-numbers limits,
  - is a centred Gaussian;
  - is independent of the readout Gaussians;
  - enters the held tangent map V and the acceleration map Q only at o(1).
- Conclude ΔE a = 0 and ΔE b = E[WᵀH₀W] + 2E[r₀ᵀQ(S_odd, S_even)], where W = V(S_even + S_odd) is the tied
  coordinates' extra logit velocity.
- Determine which primitives preserve this property: softmax attention, RMSNorm/LayerNorm, residual sums, GELU/ReLU,
  masks.
- Give Γ = lim m·Cov(Y) through the identity m·Cov(M_a, M_b) = Cov(A_{1,a}, A_{1,b}) + (m−1)·Cov(A_{1,a}, A_{2,b})
  for exchangeable width arrays. State what beyond the Tensor Programs master theorem is needed to compute it.
- If some μP primitive breaks the property, give the counterexample.

**Q2. Closed form for uniform-attention limit ties.**
- Setting: as above. One causal softmax attention layer, scores (W_Qu)ᵀ(W_Kv)/m, no positional encoding, then a linear
  readout. Sign step −(η/m)·sign(g) on W_V. Arbitrary finite token sequences and labels. The training batch contains
  rows that tie only in the limit, e.g. AB and BA at the second position (uniform attention gives both the value input
  (e_A + e_B)/2).
- Give:
  1. the joint law of the score fluctuations L = lim √m·(scores) and the readout fluctuations F, for a general batch,
     in terms of σ_q, σ_k, σ_v, λ_R and the embedding Gram matrix;
  2. the per-column sign field sgn(Σ_r c_r(F, L)·u_{r,b}) and the held tangent W = E_col[(held value input)_b ·
     sgn(…)];
  3. E a (limit, and the m^{-1/2} term) and E b in closed form.
- Check case: two rows, K = 2, labels (1, 2), v = λ_Rσ_v, q = σ_qσ_k, η_h = η/m.
  - Gaussian embeddings: E b → η²λ²/π² · v/(v+q) and √m·E a → ηλ·E√(F² + Y²)/(2π), with F ~ N(0, v²) and
    Y ~ N(0, q²) independent.
  - Orthogonal block embeddings (‖e‖² = m): E b → η²λ²/π² · arctan(v/q) and √m·E a → ηλ√(v² + q²)/(2π).
- Extend to a residual stream (value plus skip) and to a sign step on W_Q or W_K. State when the limit-only-tie curvature
  constant differs from the exact-tie one.

**Q3. First-order boundary term for readout sign atoms.**
- Setting:
  - readout-only first sign step, step factor λ/m;
  - R = (λ_R/m)Z, Z i.i.d. N(0,1), K classes, N training rows;
  - feature columns (V_j, H_j) i.i.d. ~ ν, with V ∈ ℝᴺ the training features and H the held feature;
  - leading gradients G_k(V) = a_kᵀV, a_{ik} = 1/K − 1{y_i = k};
  - limit tangent d = T₀ + W, with T₀ = −λE_ν[H·sgn G_k] and W_k(F) = −λE_ν[H·1{G_k = 0}·sgn(VᵀFH₀e_k)];
  - F has independent class columns with covariance λ_R²E[UUᵀ], where U = (V, H), and is correlated with F_held;
  - t = m^{-1/2}.
- Known:
  - E a_m = A₀ + t(α + α_bd(t)) + O(t²);
  - α = −E[(H₀F_held)ᵀW];
  - α_bd(t) = −t⁻¹·r₀ᵀE[d_t − d], where d_t uses the exact sign sgn(G_k(V) + Σᵢ Vᵢ(p_k(tFᵢ) − 1/K)).
- Target 1. Assume a C³ softmax expansion and that the law of \|G_k\|/‖V‖ off the atom has a density f_k(0⁺) at 0⁺.
  Prove α_bd → α_atom + α_cont, with explicit remainders:
  - α_atom comes from the atom stratum: it involves f_{L\|V}(0)·E[Q₂ \| L = 0, V], where L = VᵀFH₀e_k and
    Q₂ = Σᵢ Vᵢ·½·D²p_k[Fᵢ, Fᵢ];
  - α_cont comes from the near-zero continuous part of G_k.
- Target 2. Verify on four examples:
  - (a) one token, K = 2, B = 2, H ~ N(0,1): α_bd = 0;
  - (b) K = N = 4, V = (1,3,0,0), H = 1, held label 1: α_bd = (21/20)·√(2/(3π))·λλ_R;
  - (c) K = N = 2, V = (1, 1+S), H = 1, S = 0 with probability ¼ and Uniform(0,1] with probability ¾, held label 1:
    α_bd = 2c₀E[(−Q/2)₊], with c₀ = ¾ and Q ~ N(0, 2E(2+S)²) (numerically 1.0147);
  - (d) one token, H ~ N(0,1), K = 4, training labels (1,1,2,3), held label law q:
    α_bd = −λλ_R√(2/π) · Σ_{k tied} (1/K − q_k)·(K−2)/√(2πK(K−1)), equal to 0.0551 for q = (0.1, 0.4, 0.4, 0.1).
- Target 3. Give:
  - the analogous b₁ (numerical targets: (b) q*/20 with q* = √(2/(3π)); (c) −1.015; (a) 0);
  - a decidable condition on ν under which the (atom-excluded) small-ball condition holds with an explicit constant;
  - the true rate when it fails. Example: P(0 < S ≤ s) = ¾·√s in (c) gives E a_m − A₀ ≈ 2c₀E√X·m^{-1/4}, with
    X = (−Q/2)₊; the measured exponent is −0.28.
