# Referee report: P450 round 2, C (`round2/C_jet2.md`)

Scripts: `scripts/round2/ref_c/`. I wrote all of them independently of the author's code, except where a line says
"author's script". Every number below was computed by them.
- `mm_ref.py`: exact MM limit with V integrated in closed form for χ₁, plus (L, M).
- `cplus_check.py`: C₊.
- `m3_exact.py`: exact lattice integration for Prop M3.
- `sim4_ref.py`: T1c sim4 in closed form, and T1c's own sim4 rerun with 24 seeds.
- `lion_ref.py`: full n × n Lion network for Prop M4.
- `kink_ref.py`: Example K at α = 0, β < 0.
- `thmA_check.py`: Thm A(b) on an asymmetric example.
- `lion_product_log.py`: a log in Lion's kernel.

## Summary of findings

The mathematics of Thm A / Lemma C / Thm J2, Prop L, Lemma L2, Thms M1 and M2, Prop M3, Prop M4, the Euler identity and
Example K at α > 0 is correct. I checked it by independent derivation and numerics. I found:
- 4 MUST-FIX items: the T1c C7 attribution, the α = 0 formula for β < 0, the Prop M4 symmetry claim, and a hidden
  hypothesis in Thm C2 (Adam);
- several SHOULD-FIX items: an overclaimed "never" for sign / Lion logs, J2's scope at k ≥ 3, the NA₀(ii) framing, and
  script/doc mismatches.

## Items

### 1. Thm A, Lemma C, Thm J2, Cor A2 — OK (PROVED), with SHOULD-FIX scope notes

- **OK.** I rederived Thm A(a)/(b) line by line.
  - Root expansion: x_t = −tH + t²(H∂ₓH − ∂_tH) + O(t³).
  - −side integral: −x_t g(0,t) − ½x_t²∂ₓg.
  - +side: the same expression with the sign flipped, giving the same Λ₂.
  - Λ₁'s signs (H⁺ on 0−, −H⁻ on 0+) are right. Lemma C's rectangle weights and the J2 two-flip decomposition are also
    correct.
- **Numerical check** (`thmA_check.py`). Setup: p(x|y) = N(0.3y, 1); H_− = 0.5 + y + 0.7x + ty;
  H_+ = −0.3 + 0.4y + 0.5x − 0.8t; J_− = cos(x+y) + 2tx; J_+ = sin x + 1 + t. Results:
  - Λ₁ = −0.0069199, Λ₂ = −0.248773.
  - (Λ − tΛ₁)/t² = −0.27293, −0.26089, −0.25484, −0.25181, −0.25029 at t = 0.04 … 0.0025.
  - The remainder over t³ is stable at −0.607.

  Thm A(b) is confirmed to O(t³).
- **SHOULD-FIX (non-transversal correction, §1.2 "Hypotheses").** "Add t²E[g(∂_tH)⁺; H(0) = 0] on each side" is right on
  the − side only. On the + side the term is t²E[g·min(∂_tH, 0); H(0) = 0]: the flip set (0, x_t) needs H(0, t) < 0.
- **SHOULD-FIX (scope of J2 at k ≥ 3).** Lemma C needs a joint density of every pair of kink arguments. Step-l
  indicators of the same unit (1[h_l > 0], l = 1, 2, …) all share one init argument X = h₀ with different H_l. They have
  no joint density, and their "corner" term is first order, not t².
  - J2 also assumes each H_j is C² in t for fixed y, which fails when H_j depends on another moving indicator (h₂'s
    perturbation depends on sign v₁(t)).
  - So J2 does not cover multi-step cells. The §1.6 claim "Sign, Lion (any k) … C² jets (Thm J2)" is supported only by
    Prop M3, which is direct and MM-only.
  - Fix: state J2 for one indicator per init argument, or generalise Thm A to one X with several thresholds −tH_l.
    Restrict the "(any k)" claim accordingly.
- **SHOULD-FIX ("integer orders only for sign / Lion", verdict 1′ "Sign / Lion never produce logs").** "Never" is
  stronger than what is proved.
  - Proved: no logs through order t² under J2's hypotheses (bounded densities at the surfaces).
  - (a) The author's own §1.6 example (X = Z₁Z₂, P(0 < X < t) ~ (t/π)log(1/t)) is a sign-type log whenever a kink
    argument has a log-singular density.
  - (b) **New counterexample at B = 1.** Lion on a product kink argument (e.g. a trained gain, g_l = dz_l·ŷ_l). The
    step-2 argument is a = (1+κ′)Z₁′Z₂′ + t²δε κ′/(1+κ′), with Z_j′ = Z_j + O(t)/(1+κ′), κ′ = β₁(1−β₂)/(1−β₁).
    - First order factorises, so there is no t log t.
    - But sign a ≠ sign(Z₁′Z₂′) on a hyperbola layer of mass ~ t² log(1/t).
    - Computed (`lion_product_log.py`, 4·10⁷ samples): P(mismatch)/t² = 0.125, 0.164, 0.201 at t = 0.1, 0.03, 0.01. That
      grows like log(1/t), with slope ≈ 0.031 per unit of log(1/t). The predicted slope is (2/π)²·κ′/(1+κ′)², ≈ 0.031.
    - Sign descent (κ′ = 0) factorises exactly and has no such term.
  - So Lion's sign kernel carries t² log(1/t) one order beyond the jet: t³ log t in level-2 numerators.
  - Corrected wording: "no logs through order t² under J2's hypotheses (B = 1 rank-one kernels factorise at first
    order); Lion produces t² log(1/t) in its step-2 kernel on product kink arguments, and singular surface densities
    produce logs for every optimizer".

### 2. Prop L, q′(1), Lemma L2 — OK (PROVED)

- **Rederived.** The bias-corrected step-2 kernel is Q = sign(A)q(B/A) with a₁ = β₁/(1+β₁), a₂ = 1/(1+β₁),
  b₁ = β₂/(1+β₂), b₂ = 1/(1+β₂). Then q′(1) = a₂ − (a₁+a₂)b₂/(b₁+b₂) = a₂ − b₂ = (β₂ − β₁)/((1+β₁)(1+β₂)).
- **The log mechanism is right.** For |x| ≫ t: sign(x)(q(1 + tH/x) − 1) ≈ dtH/|x|, which is even in x, and
  ∫_{t≲|x|<ε} gives 2dHp(0)t log(1/t).
- **Lemma L2 is right.** λ_σ − 1 ≈ tτs″/|X| has the same sign on both sides of g*, while sign ψ′ = s″ sign X is odd. So
  the singular part is odd and integrates to a principal value. The integration by parts to E[G log|ψ′(G)|]/s² is
  correct (the boundary log terms cancel).
- **Finite part.** FP for N(0, 1) is 0.04624998322 numerically, and φ(0)(log 2 − γ) = 0.04624998323.
- **C₊.**
  - Two direct mpmath evaluations reproduce the author's values: 1.0727696 (0.9, 0.999), 2.3672770 (0, 0.9), 1.3333333
    (0.5, 0.5).
  - My first symmetrised infinite-interval quadrature was off by 7·10⁻⁴ (an mpmath tail error). I fixed it, and the
    author's numbers stand.
  - Side observation: for β₁ = β₂ = β, C₊ = 2/(1+β) numerically (β = 0.1, 0.5, 0.9, 0.99, 0.999). That makes M > 0 in
    the table's "β₁ = β₂: t², M" entries, which the answer does not prove.
- **Minor.** The Prop L domination bound "K|log h|" should read h|log h| ≤ C(1 + K log K). As written it needs
  E[K|log|H||] < ∞, which is not assumed.

### 3. T1c's measured exponents 1.77 / 1.54 — OK (confirmed)

- **Mapping to MM is correct.** T1c `sim4.py` gives s² = ½, c = E relu(Z) = 0.39894, c₀ = 1.3/(2√(2π)) = 0.25934, b = 1.
  Its statistic at k = 3 is m₂ with outer c₀.
- **Closed form** (`sim4_ref.py`): m₂/t² = 0.11999 / 0.10604 / 0.07839, χ₁ = −0.8905 / −0.7810 / −0.5543. The local
  exponents are 1.8218 / 1.5642, and M = 0.13263.
- **Series.** c₀[t²(b + c/(2s))φ(0) − 2t³(bc/s)φ(0)²] is confirmed: (m₂ − series)/t⁴ = −0.0187.
  - The t³ term alone gives only 0.121 / 0.109 / 0.086.
  - At t = 1 the higher terms matter, so "negative t³ term" describes the shape only. The local exponents come from the
    exact closed form.
- **Independent rerun of T1c's own sim4** (n = 3000, 24 seeds shared across t):
  - sign: m₂/t² = 0.1224 ± 0.0052, 0.1073 ± 0.0025, 0.0792 ± 0.0013. Exponents of the mean are 1.811 / 1.561 (per seed
    1.833 ± 0.032 / 1.566 ± 0.014).
  - Adam (0.9, 0.999): 0.0655 ± 0.0057, 0.0531 ± 0.0027, 0.0339 ± 0.0013. The limits are 0.06289 / 0.05179 / 0.03333.
- T1c's 1.77 was 3-seed noise. The explanation stands.

### 4. Thms M1, M2, Prop M3, k_S = 3 table — OK (PROVED), minor SHOULD-FIX

- **Thm M1 rederived.**
  - relu: E = ¼ + Φ̄(tc/s)(2Φ(tb) − 3/2), with positivity for b + c > 0.
  - 𝒮: E[sign G·σ_G] = 2Φ(g*/s). The crossing term is the second difference of Φ, and Δ₁Δ₂ = 0 for tc ≤ |g*|.
  - Small-t forms: M_sign,relu = c(bφ(0) + cp(0)/2), and c³p′(g*) t³ for 𝒮 with b = 0.
- **Thm M2: exact limit by my own code** (`mm_ref.py`: χ₁ with V integrated in closed form; E[Q | G] split by sign V
  with exact λ = rρ±(1 + tb sign G/V)).
  - It agrees with the author's §2.7 table to every printed digit. For example, relu Adam(0, 0.9), b = 1: 0.626377 /
    0.677403 / 0.681112; SiLU Adam(0.9, 0.999), b = 0: 0.043219 / 0.027961 / 0.026660.
  - I extended to t = 0.001. Values of m₂/t² − L log(1/t):

    | case | t = 0.001 | predicted M |
    |---|---|---|
    | relu sign | 0.598095 | 0.598413 |
    | relu Adam(0, 0.9) | 0.682137 | 0.682629 |
    | relu Adam(0.9, 0.999) | 0.280670 | 0.280403 |
    | SiLU Adam(0.9, 0.999), b = 0 | 0.026285 | 0.026097 |
    | GELU Adam(0, 0.9), b = 1 | 0.919034 | 0.919303 |
    | relu Lion b = 1 | 0.365686 | 0.366002 |

  - Raw m₂/t² for relu Adam(0, 0.9) is 1.0615, 1.5477, 1.7789, 1.9875 at t = 0.1, 0.01, 0.003, 0.001. That is the
    t² log(1/t) term, as claimed.
  - The R-term bounds (r_χ via log-Lipschitz q; the cross term via V ⊥ G) are adequate.
- **Prop M3: exact check.** Sign descent reads only sign χ, so for relu the row trajectory is constant on lattice
  rectangles (G-breaks at jtc, V-breaks at jtb). `m3_exact.py` integrates them exactly.
  - m_k/t² for k = 2, 3, 4:

    | t | k = 2 | k = 3 | k = 4 |
    |---|---|---|---|
    | 0.05 | 0.43501 | 1.28891 | 2.54481 |
    | 0.02 | 0.44122 | 1.31742 | 2.62223 |
    | 0.005 | 0.44428 | 1.33132 | 2.65957 |
    | 0.001 | 0.44509 | 1.33498 | 2.66935 |
    | C(k,2)M | 0.44530 | 1.33589 | 2.67178 |

  - b = 0: 0.12699 / 0.38095 / 0.76188, against C(k,2)c²p(0)/2 = 0.12699 / 0.38096 / 0.76192.
  - This confirms M3 with an O(t) relative error. The author's n = 4·10⁶ simulations (0.4347 / 1.2882 / 2.5438 at
    t = 0.05) match the exact limit within their se.
- **SHOULD-FIX (table §2.6).**
  - "Adam, relu, b > 0, β₁ = β₂: t², M" and "Adam 𝒮 b = 0: t², dc²E[…]" give no nonvanishing argument at β₁ = β₂. In
    the second entry the coefficient is 0 when d = 0, so the order there is unresolved. Say so.
  - For the first entry, C₊ = 2/(1+β) > 0 (computed, not proved) and 1 − q(0) = 1 − √a₁ > 0, so M > 0. Either add the
    proof or mark it "computed".
- **Minor (§2.7 finite-n table).** All 7 matrix-network means are below the limit (shared seeds, so correlated). The row
  form convergence check, not this table, carries the evidence. Say so.

### 5. Prop M4 — PROVED, but the "not a T2 symmetry" judgement is wrong: MUST-FIX

- **The proof is right.** With b = 0, every gradient of an alive row is a nonnegative multiple of −sign(V)x. The
  momentum never vanishes (β₂ > 0) and never flips, so h_j = G + jtc sign V·1[G > 0].
- **Finite-n check** (`lion_ref.py`: full n × n network, torch-style Lion, n = 2000, 6 seeds, t = 0.1 and 0.5, j ≤ 4):
  - mean(h_j − h₀) equals jt·mean|x|·mean(sign v·1[h₀ > 0]) to 1.8·10⁻¹⁶, at both t = 0.1 and t = 0.5. The χ_l
    range is [−1.015, −0.594].
  - Sign descent violates the identity (difference up to 0.18).
- **MUST-FIX (§2.5 / §2.6 / verdict row 2).** The zero is structural and symmetry-explained, and holds on all of
  (0, t_χ), not just at small t.
  - (i) At every finite n, on {sign χ_l = −1, l < j}, the cell is exactly an init-only sum:
    m_j(n) = jtc_n·(1/n)Σ_i sign(v_i)1[h₀ᵢ > 0]. It is a centred CLT-scale variable, and ρ → 0 in probability.
  - (ii) The global readout flip τ: v ↦ −v is a law-preserving init map in T2's structured class 𝒯 (sign flips of init
    tensors). It negates the cell exactly (m_j∘τ = −m_j) on an event of probability → 1, because only sign χ_l enters.
    That is T2's F-exact oddness, which forces the zero (T2 Q4).
  - Replace "never aligned … not a T2 law symmetry of the init" with "k_S = ∞ for this cell on (0, t_χ): exact finite-n
    identity, odd under the readout reflection v ↦ −v (𝒯)". Engine consequence: a sound structural-zero rule, valid
    only for Lion with every gradient of each unit a nonnegative multiple of one fixed vector. It is not a counterexample
    to T2.
- The Lion + 𝒮, b = 0 t³ coefficient (≈ 0.17) is correctly labelled "computed, not proved".

### 6. Euler identity, Thm K1, Example K, "T1c C7 wrong by 1.9×"

- **OK: Euler identity** (§3.1). If f_u is positively p-homogeneous in y_u, then ⟨y, dy⟩ = χ⟨y, ∇_y f⟩ = pχf.
  - The p = 0 structural zero and the pre-norm identity ⟨y, dy⟩ = ⟨g(y), dx_{l+1}⟩ are correct.
  - The p = 1 conclusion (k_S = 2) is a statement about ρ̄_k(t) and needs NA_t.
- **SHOULD-FIX (p = 1).** The argument passes from the sequential descent identity to lim_n through T1c's "level-1 proof
  via the quotient scalar", which P450.md §8 lists as *not re-refereed*. The two-line argument should be given
  explicitly: ⟨y, dy⟩/n = χf exactly at finite n, then Lemma 1.5(ii) applied to (f − f₀)/t with f̄₀ = 0. Otherwise cite
  it as unrefereed.
- **OK: Thm K1** (first order of J2). SHOULD-FIX: "FGR₁" is used but never defined (Def 4.1 defines only FGR₂). Define
  it as Def 4.1 with Thm A(a)'s hypotheses.
- **OK: Example K, α > 0.** I rederived the slope independently. Rows give h₁ = h₀ + tc sign R and
  R₁ = R + tb sign(Y + β), and rms₁ = s(1 + O(t²)). The terms are:
  - regular: (c/s)√(2/π)(Φ(β) + αΦ(−β)) + b(1+α)φ(β);
  - flip: −(c/s)√(2/π)(1−α)βφ(β), with J = (1−α)·(−β)R at Y = −β and H = (c/s)sign R.

  The formula and the table values are correct.
- **MUST-FIX (the claim "the kink-free formula of T1c C7 is wrong in general", verdict 3(ii), §3.3, §5).** T1c C7 states
  the formula only "if the backward path from the loss to dy is kink-free". For kinks it says "c₁ acquires flip-surface
  terms …: OPEN" (T1c C7 last bullet; §6 table "kink-free path graph").
  - Example K's leaky relu is a kink in the backward path. So Example K applies the formula outside its hypothesis and
    shows no error in T1c.
  - Correct statement: "Thm K1 closes T1c C7's OPEN kinked case (for FGR₁ cells). Example K shows that the kink-free
    formula does not extend to kinks, as T1c anticipated."
  - "Off by up to a factor 1.9" is also not a bound. The ratio (Φ + αΦ(−β) − (1−α)βφ)/(Φ + αΦ(−β)) is:
    - α = 0.1: 1.897, 2.092, 1.807 at β = −1, −1.5, −2;
    - α = 0.01: 2.434, 3.526, 4.287 at the same β.

    It is unbounded as α → 0, β → −∞. Say "by a factor 1.9 in this example".
- **MUST-FIX (α = 0 two-point formula, §3.3: wrong for β < 0).** The dead-row update is dh_i = −y_iS/rms (S the CLT
  scalar), so the shift is tc·sign(y_i)·σ with one global σ. "All dead rows shift by tc·sd" holds only when every dead
  row has y < 0, that is β ≥ 0.
  - The correct slope, for |βe(β)| < 1, is
    −[bφ(β) + (c/s)(√(2/π)Φ(β) − βφ(β)(1 − σβe(β))/√(2π))]/√Φ(β),
    with e(β) = E[|Y|; Y < −β] (= φ(β) for β ≥ 0, = √(2/π) − φ(β) for β < 0) and σ the sign of sign(y)·Δh on dead
    rows. For β ≥ 0 this is the author's formula with sd = −σ.
  - Checked at β = −1, α = 0 (`kink_ref.py`). Exact limit from my own quadrature with the true σ·sign(Y) shift; row form
    at n = 10⁶, 24 seeds, init term subtracted:

    | b | σ | exact ρ₂/t at t = 0.002 | referee formula | author formula | n = 10⁶ at t = 0.2 | exact at t = 0.2 |
    |---|---|---|---|---|---|---|
    | 0 | + | −0.55380 | −0.55444 | −0.40015 | −0.48813 ± 0.00072 | −0.48703 |
    | 0 | − | −0.33981 | −0.33945 | −0.49373 | −0.37612 ± 0.00038 | −0.37604 |
    | 1 | + | −1.16023 | −1.16193 | −1.00764 | | |
    | 1 | − | −0.94778 | −0.94693 | −1.10122 | | |

  - At β = 0.5 my exact code reproduces the author's branches: −0.89693 / −0.87400 against −0.89724 / −0.87352.
  - The qualitative verdict survives: both branches are nonzero for every β (for |βe| ≥ 1 the alive-side term becomes
    −2φ(0) and stays positive). So "(LA) at k = 2 in law, no atom" holds; only the formula's domain must be fixed.
- **SHOULD-FIX (script/doc mismatch).** `kink.py`'s `level1()` drops sd: its comment says "the level-1 slope does not
  depend on it", and it prints the branch average −0.59457 for (2, 0, 0). The table's per-branch Thm K1 values
  (−0.59081 / −0.59832, −0.87352 / −0.89724) are not produced by any listed script, against §0's "every number below was
  computed by those scripts".
  - They do follow from the §3.3 formula; I recomputed −0.59081 / −0.59832.
  - The finite-n branch means carry a σ-correlated O(n^{−½}/t) bias from ⟨y₀, dy₀⟩/n, which accounts for the
    3σ-looking gaps, e.g. (0.5, 0, 1) branch +1: −0.90097 vs −0.89291. Subtracting the init term removes it.

### 7. NA₀(ii) and relu after RMSNorm — OK in substance; SHOULD-FIX framing (more consequential than stated)

- **The mechanism is right**, checked by the β-sign analysis above. Dead coordinates have dy_i = 0, but
  dh_i = −y_i⟨y, dy⟩/(n·rms) is not an exact zero, so sign descent moves them by ±tc with one global random sign.
- **Read literally, NA₀(ii) is not violated.** In the limit decomposition G₀ = χ̊R·1[Y+β > 0]·x/s, those rows have A = ∅,
  for which NA₀(ii) imposes nothing. What fails is T1c Lemma 1.3 case (β), "at finite n these entries are exact zeros".
  So the T1c statements that are actually false are:
  - C1 "NA₀(ii): for B = 1 it is automatic once χ̊ ≠ 0";
  - the §6 table's B = 1 "automatic";
  - Lemma 1.3(β)'s exactness claim.
- Consequence for T1c Thm 1: its level-0 formulas fail for any W that feeds a norm followed by a kink (LayerNorm → relu,
  common in MLP heads). For example, rms(ΔW) gains the dead rows.
- Fix: state the counterexample against these T1c lines, and amend NA₀(ii) to "A = ∅ ⇒ exact finite-n zero (a
  structural zero read identically), else the row counts as a violation".

### 8. Thm C2 and Def 4.1 (FGR₂)

- **OK (sign / Lion).** Soundness is immediate from J2. (iii) one-way: c₂ = 0 with m₂ ~ c³p′(g*)t³ for 𝒮, b = 0 is
  verified (m₂/t³ = 0.2250 / 0.2253 from my code, against 0.225257).
- **MUST-FIX (Adam clause: hidden hypotheses).** C2(i)'s proof for Adam uses two facts Def 4.1 does not require:
  - (a) "independence of the readout-driven and self-driven crossing variables" (V ⊥ G);
  - (b) E[sign A] = 0 exactly at every t, which gives E[Q] = E[sign A(q(λ) − 1)]. This MM parity fact is part of neither
    "c₁ = 0" nor Def 4.1.

  In addition, the certificate's "M as in Thm M2" is MM-specific (Π, φ(0), the relu D-term).
  - Fix: add (a) and (b) to Def 4.1's Adam clause and give M as the general sum: Prop L constant terms (FP_Y, C_{sign H},
    −2dHp log|H|), Lemma L2's PV term, Thm A for relu layers, and the r_χ term O(t² log). Otherwise restrict the Adam
    certificate to MM itself.
  - As written, "PROVED sound for FGR₂ cells under Adam" is not proved.
- **OK.** §4.3's OPEN obstruction (singular Σ(0), √S(t) ~ √t) is a fair description, and FGR₂ membership is verified
  only for MM. Verdict row 4 says this.

## Corrected verdicts

| # | Author | Corrected |
|---|---|---|
| 1 | PROVED (Thm A, Lemma C, J2): integer orders | **PROVED** for one indicator per init kink argument with joint pair densities. The + side's non-transversal term has the opposite sign. J2 does not cover several step indicators of the same unit (k ≥ 3); Prop M3 does that for MM only. |
| 1′ | PROVED: Adam t log(1/t); sign / Lion never logs | Prop L, q′(1) = (β₂−β₁)/((1+β₁)(1+β₂)) and Lemma L2: **PROVED**. "Sign / Lion never produce logs": **REFUTED as stated**. True through order t² under J2 hypotheses. Lion has t² log(1/t) flip mass at step 2 on product kink arguments (B = 1), and singular densities give logs for all optimizers. |
| 1″ | Explained | **Confirmed**: closed form 1.822 / 1.564; T1c sim4 rerun with 24 seeds gives 1.811 / 1.561. |
| 2 | PROVED (M1, M2, M3; k_S = 3) | **PROVED** (confirmed by independent exact limits to t = 10⁻³ and exact lattice integration for M3). β₁ = β₂ table entries: nonvanishing computed, not proved. |
| 2 (M4) | PROVED; zero "not a T2 law symmetry" | Prop M4 **PROVED**, and stronger: exact finite-n identity on all of (0, t_χ). The zero **is** symmetry-explained (readout flip v ↦ −v ∈ 𝒯, F-exact). Cell: k_S = ∞ on (0, t_χ), not a T2 counterexample. |
| 3 | PROVED; "T1c C7 wrong (1.9×)" | Euler identity, Thm K1 and Example K (α > 0): **PROVED** (define FGR₁). "T1c C7 wrong": **withdrawn**; C7 excluded kinks, and K1 closes C7's OPEN case. α = 0 formula: **PROVED for β ≥ 0 only**; for β < 0 replace βφ(β) by βe(β) (verified). NA₀ finding: valid, but it refutes T1c C1's "B = 1 automatic" and Lemma 1.3(β); NA₀(ii) as literally written holds. |
| 4 | PROVED sound (FGR₂, all three optimizers) | Sign / Lion: **PROVED** (conditional on FGR₂ membership). Adam: **gap**: soundness uses V ⊥ G and E[sign A] ≡ 0, which are not in Def 4.1, and M is MM-specific. PROVED for MM itself; general Adam FGR₂ needs the amended definition. |
