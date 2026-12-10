# P452 T5: independent referee (ε against the init or the trained gradient)

Read: `P452_p450_gaps.md` §2.2, §3.5, T5; `P452.md`; `P452/T5.md`, `T5_v1.md`, `referee/T5_referee.md` (origin/pro-answers);
`tensor_engine/onset.py`, `solve.py`, `assumptions.py` on origin/master and the #670 diff (`cl-p448-interval-upper`).
Nothing was executed. Algebra was re-derived by hand. Numbers are the author's and the referee's, not mine.

## 1. Verdicts on the mathematics

**Thm 1 (exact-scale rule): CONFIRMED.** Q_ε(Mx) = Q_{ε/M}(x); (x, e) ↦ Q_e(x) is continuous where √(Σbx²) + e > 0; in (iii), (1/δ)Q_{1/δ}(x) =
Σax/(δ√(Σbx²) + 1) is continuous at δ = 0. (NZ) is right for (ii). The atom criterion holds.

**Cor 1.1 (step-1 split at lim √n ε_n/s_n, v > 0): CONFIRMED.** a₁ = b₁ = 1 for every β, so the step is g/(|g| + ε). The
density of X follows from z = ε̃x/(1−x). The order is λ + min(0, o_σ − o_ε).

**Ex Z (v = 0 refutation): CONFIRMED.** χ₀ = n^{−½}ξ_x, so g_α = n^{−1}ξ_xξ_u; the orthant law ½ + arcsin ρ/π is
correct; the split moves to lim nε_n/s_n. The example needs a loss factor whose init limit is 0 (target = lim f₀). This matters for the engine (§2, B2).

**Cor 1.2 (window rule): CONFIRMED.** Σ_{l≥2}a_l = (1−β₁^{m−1})/(1−β₁^m), Σ_{l≥2}b_l = (1−β₂^{m−1})/(1−β₂^m), so κ_m is as
stated; κ₂ = 0.7441, κ₃ = 0.70111·1.22444 = 0.8585. The β₁ = 0 < β₂ root-damping caveat is right.

**Ex E3 (Adam undamped while the current gradient is CLT): CONFIRMED.** Re-derived at t = 0.7:
- R₁ = R₀ + t, and R₂ = R₀ exactly, because y₁ > 0 on every row when |α₁| < 1 − t.
- c₂ = −2t·1[−t < R₀ < 0], f̄₂ = 2t(φ(0) − φ(t)) = 0.1214, χ̄₂ = −0.8786.
- The step-3 weight is a₂/√b₂ = (0.09/0.271)/√(0.000999/0.002997) = 0.5752. Sign with ε reads only g₂ and is damped,
  so "compare ε with the current gradient" is false for Adam with β₁ > 0 or β₂ > 0.

**Lemma 3: CONFIRMED.** ρ(A, b) = (δ·rms w·ρ_w + rms B·ρ_B)/rms A. The bound 2r/(1−r) follows from |a − rms A| ≤ rms B and
rms A ≥ a(1−r). Case (i) gives |S| ≍ n·d_n.

**Thm 2 (Model T, k = 2, 3): CONFIRMED.** Re-derived rows:
- (a): α₁ = t·sign ξ. Under sign, α₂ = t(sign ξ + 1), so the atom has mass ½.
- (c): √n e_nρ₂ → ξ√v_u, so S₂ ≍ √n/e_n.
- (d): ᾱ₂ = ta₂|γ₁|/(√b₂|γ₁| + ē) > 0.
- (e): e_nα₂ → ta₂|γ₁|, so 3 ∉ K_S; S₃ ≍ n/e_n is super-CLT iff e_n ≪ √n.

**Thm 2′ (Model F): CONFIRMED.**
- c_k = tk·sign R, χ̄_k = kt√(2/π) − 1 < 0 up to K; Q odd and homogeneous gives the step formula. All N_m share a sign within the horizon, so A_k has no cancellation and (a) has no atom.
- **The counterexample to "damped ⇒ 3, D" stands.** "3, D" needs regimes (c)–(d), type T (a live step-2 gradient), a
  training-scale unaligned competitor and a nonzero step-2 limit. Each is necessary:
  (e): Thm 2 row (e); type F: Thm 2′ (c)–(e), K_S ∩ [2, K] = ∅; (c): super-CLT; no competitor: 2 ∈ K_S.
- §4.1 (Model F under SGD) is correct. The given "SGD ⇒ 3 ∈ K_S" silently needs type T and a competitor.

**Prop 3 (row cells): CONFIRMED** for the row-wise class after the S11 repairs. Matrices remain OPEN. GAP (minor): every
natural R₀ instance in the text needs a loss factor with zero limit (χ̊₁ = 0), the same degeneracy as Ex Z. Say so.

**Thm 4, Prop 4.2: CONFIRMED.** Thm 4 is a correct conditional on F₂ vanishing only at ζ = 0. In Prop 4.2, evaluating at
r = −ε̃/R isolates M_R.

**Prop 4.4: CONFIRMED as a conditional on P450's Program-G constants.** I could not re-derive χ̄₁(t, X̃) = 1.19683t −
0.141047X̃t² − 1 without P450's text. Given it: for sign, |X̃ + s₂| ≥ 1 − |X̃| > 0; for Adam, the zero set {X̃ = ±κ₂} is
null (κ₂ = 0.744 < 1, X̃ has a density). Lion keeps its atoms.

**Cor 4.3: CONFIRMED** as an argument (continuous kernel, no small-ball step; descent sign gives Φ ≠ 0); T1b 3.4 not rechecked.

**Prop 5: CONFIRMED with a notation GAP.** Item 3: given B_n = b > 0, E sign(a + b) = 2(F(0) − F(−b)) ∼ 2C₋b^{1−κ}; for b < 0 it is −2C₊|b|^{1−κ}. So the
constant is C₋ for ζ > 0, C₊ for ζ < 0, not "C_{sign ζ}" read literally (harmless for Z³). The odd-d sign law ½ is right.

**Thm 6 (damped recurrence bound): CONFIRMED, with a GAP in wording.**
- Σa_l = 1 and the denominator is ≥ ε give max|h|/ε. Cauchy–Schwarz over {a_l > 0} gives C_m; Minkowski the rms form.
- The engine's `mu + min(0, M − ord ε)` (degree 0, damped 1) is this bound with M = the history max.
- GAP: "sound **iff** fed O_P upper bounds" is too strong. Only "if" is proved; CE-4a/b show that CLT inputs are not
  enough, not a converse. Say "if; CE-4a/b show CLT inputs are not enough".

**CE-4a: CONFIRMED.** q₀ = q₁ = 0 exactly (α's steps 1–2 unchanged); S₂/n = α₁V_n + tn^{−½}η_n ≈ tξv_u n^{−¼} ≪ ε_q = n^{−⅛};
Δq₂ ≈ −t²χ̄₁v_uξn^{−⅛}, with −t²χ̄₁v_u = 0.09·0.7606 = 0.0685 at t = 0.3. A CLT-fed S₂ gives n^{−⅜}.

**CE-4b: CONFIRMED.** w₁ = t·sign(Z³ + B_n), with B_n independent of Z. Z³ has F(h) − F(0) ≈ φ(0)h^{⅓} (κ = ⅔), so
mean sign(Z³ + B_n) ≍ n^{−1/6} and g_p at step 2 is ≫ n^{−½}. χ̄₁ = tE|Z|³ − 1 ≠ 0 for generic t.

**CE-4c: CONFIRMED.** It is E3, verified above.

## 2. The engine: what the shipped and pending code rely on

**The engine does not size ε at the trained gradient, as §3.5 of the prompt says.**
- `solve.eps_readings` (`solve.py:3778`, origin/master) sets ε at `mono_min` over every reading: both gradient scales
  (INIT included), layers, slices, and every step of both undamped recurrences, aligned and lower.
- `EPS_DAMPED_ONSET` (`assumptions.py:901`) then claims "so it damps no step", unless a sizing is refused.
- For a first-generation H_sym source with v > 0 the INIT reading is σ, so the engine's own ε sits at or below σ:
  regime (a) or (b), never the damped regimes (c)–(e).
- **No code implements the P450 follow-up rule** ("in law iff ε < init CLT size, else 3, D"). K_S is not in the code on
  master or on #670.

**B1. master, `onset.py:892–903` (`_step_order`), `1224–1225, 1244–1245` (`order`): BUG.** These read the current
gradient only, which CE-4c/E3 refutes.
- Where damping is on, master returns λ + min(0, g_k − ε) where Thm 6 needs max_{l≤k} g_l. Damping is on for
  `orders(damping=True)` on `EPS_DAMPED_ONSET` parameters (eps_at = the training gradient) and for falling steps.
- The same current-gradient read affects SGD with momentum (degree 1) in every recurrence.
- Concrete instance: Model T (E3, t = 0.7), α by Adam (0.9, 0.999) with ε at α's training gradient (regime (d), which
  `_eps_at` returns when α's sizing is refused).
  - True step 3: Δα₃/t → −a₂γ₁/(√b₂|γ₁| + ē) ≠ 0, order λ.
  - master reads g₂ at CLT order −½ < ord ε = 0 and returns λ − ½.
  - Effect: transient orders that are not upper bounds, which can hide an `Overstep` (`onset.py:1254`). Fixed-point
    coefficients are unchanged: there g = training ≥ ε, and both forms give mu.
- Not executed. Reaching it in a traced graph needs α's sizing refused; SGD momentum on a falling gradient needs no
  refusal.
- **#670 fixes it.** `onset.py:898–912` (`g = g.max(history)` for degree ≥ 0) and `1321–1326, 1346` are Thm 6's
  history-max form on aligned or interval readings, which are O_P upper bounds except as noted in B3.
- Residual on #670: falling steps (degree < 0) still read the current gradient (`:908`). No T5 result covers them.

**B2. master and #670, `solve.py:3778` plus `assumptions.py:901` ("damps no step"): GAP, a silent premise.**
- Thm 1 says damping is decided by the **exact** scale of the window leader. The engine's readings are O_P upper bounds
  (INIT = CLT). "ε ≤ every reading ⇒ no damping" needs every reading to be attained, i.e. to be a lower bound too.
- Counterexample (Ex Z inside the engine): a scalar output f = (1/n)⟨R, h + αh⟩ (ρ = 1), MSE with target 0, α zero-init
  and trained by Adam.
  - The engine seeds χ₀ at Θ(1) silently: `UNIT_LOSS_GRADIENT` is stated only for loss inputs with a scaled dim
    (`solve.py:4073`).
  - It reads g_α at n^{−½}s and sizes ε ≤ n^{−½}s.
  - The truth is g_α = n^{−1}ξ²: nε/s → ∞, so step 1 is damped to order λ − ½. The engine claims no damping and does not
    state `EPS_DAMPED_ONSET`.
- The same holds for Prop 3's R₀ rows (tensor-level ε against row-cell gradients), for second-generation sources, and for
  isolated t with χ̄_k(t) = 0 under sign with ε.
- The upper-bound orders stay sound; the stated fact "damps no step" is false. Severity low to medium, transient only.
  It is a data-law degeneracy under MSE and impossible under cross-entropy (χ = softmax − e_y ≠ 0).

**B3. #670's interval recurrence, step-1 INIT reads: GAP (exponent level only).**
- Thm 6's induction needs O_P upper bounds at θ₀. CLT is exact for first-generation sources. It is low by a log for a
  log-singular kink (product units: n^{−½}log n), and low by an exponent for a κ > 0 kink shifted by a zero-limit scalar
  (Prop 5.3), if one occurs at θ₀.
- Steps ≥ 2 read training coherence (Cauchy–Schwarz plus `Propagation`'s per-part max, which is Rule R's form), so
  CE-4a/b do not hit them.
- Fix: state "init kinks at bounded density" where a kink reads a zero-limit shift, or derive κ.

**B4. #670 docs rely on refuted claims.** These are not code; fix them before K_S lands.
- `docs/research/p448_trained_alignment/README.md:96–105`: "under SGD … scalar gates … have k_S = 3". Model F refutes
  this; it needs type T and a competitor.
- `README.md` §5, the "Adam ε-damped" column ("as SGD"; attention score "degree 1: inherits the SGD zero"), and §6's H_ε
  row: false in (c) (super-CLT), in (e) (3 ∉ K_S), and for type F.
- `docs/todo.md:620`: "scalar gates … 2 in law only, k = 3 can fail (Program G)". At the engine's own ε ≍ σ (regime (b))
  this is false for sign and Adam (Prop 4.4 removes the atoms). It remains true for Lion and in regime (a).

## 3. The corrected rule the engine should use

1. **ε sizing.** Size ε at or below the **exact** order of each step's window leader, not at a reading.
   - First generation with v > 0: the CLT order. Products: degrees add. Kinks: (1−κ)/2, which only raises the order.
   - A loss factor at a zero of order q: q/2. Otherwise state `UNIT_LOSS_GRADIENT` for every loss input, scalar ones
     included.
   - Where the exact order is not derivable (second generation, non-product zero variance, data-dependent row cells,
     Outer rows), state `EPS_DAMPED_ONSET`.
   - Window: Adam with β₁ > 0 reads every past entry, so the step-1 exact order bounds every later step. Sign with ε, and
     Adam's numerator at β₁ = 0, read only the current entry.
2. **Damped recurrence (#670).** U_k = λ + min(0, max_{l≤k} G_l − ord ε) (Thm 6), fed only O_P upper bounds: aligned or
   interval readings, never CLT reads of trained sums without T4 tightness. Falling steps need their own bound.
3. **Regime label.** Record from ord ε − ord σ whether the engine's ε is in (a) ε ≪ σ or (b) ε ≍ σ.
   - (b) is the default for zero-limit sources whose smallest reading is σ. Step 1 is in law with continuous law
     ζ/(|ζ| + ε̃); for sign and Adam there is no atom at k = 2, 3 (Thm 4, Prop 4.4), and no NA is needed at that read.
   - (a) needs NA and keeps Program-G atoms. Lion is always (a).
4. **K_S (future).** Read sums per contribution (Rule R, an upper bound under T4 tightness). "3, D" holds only in (c)–(d),
   for type T, with a competitor and a nonzero step-2 limit. Type F gives K_S ∩ [2, K] = ∅; with no competitor,
   2 ∈ K_S. The same corrections apply to the SGD row.
