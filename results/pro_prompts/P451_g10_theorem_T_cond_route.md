# P451 — A short, formalisable proof of Theorem T_cond (the last open step of G10)

You are a research mathematician (probability, random matrices, optimal transport, Tensor Programs) helping to finish
a Lean 4 + Mathlib formalisation. One theorem, `theorem_T_cond` (§1.5), is the only `sorry` between the repository and
its headline: the W_q vector rate n^(-1/2+δ) for every Tensor Program under non-Gaussian (Setup 2.6.4) matrices. A
refereed paper proof exists, but formalising it is estimated at 20–40k Lean lines (§4). **Your task: find a proof whose
formalisation is MUCH shorter, and write it out in full.** A correctly weakened statement is acceptable if it still
gives the headline (§2). Everything you need is below; you see nothing else.

Label every claim **PROVED** (proof complete enough for a referee), **OPEN**, or **REFUTED** (with a counterexample or
an impossibility proof). Cite every outside result with its exact statement and hypotheses. "By standard arguments" is
not acceptable for a central step.

## 1. The statement

Width n. Constants M (matrices), V (initial vectors), d (scalars), K (lines) are fixed; all constants below must be
uniform in n.

### 1.1 Draws

A draw is x = (x⁰, W): x⁰ ∈ ℝ^{n×V} with iid N(0,1) entries, W = (W_w)_{w<M} n×n matrices independent of x⁰.
- **Gaussian (Setup 2.6.3):** all entries iid N(0,1).
- **Non-Gaussian (Setup 2.6.4):** entries independent, entry (w,i,j) at width n has law E.law n (w,i,j) with mean 0,
  variance 1 and E|·|^k ≤ m_k for all k (one sequence m for all n, entries). Laws may differ across entries and widths;
  lattice laws (±1) are allowed.

```lean
abbrev Idx (M n : ℕ) : Type := Fin M × Fin n × Fin n
def stdPi (k : ℕ) : Measure (Fin k → ℝ) := Measure.pi fun _ => gaussianReal 0 1
def matsLaw (M n : ℕ) : Measure (Idx M n → ℝ) := Measure.pi fun _ => gaussianReal 0 1
def blk {M n : ℕ} (Ws : Idx M n → ℝ) (w : Fin M) : Fin n → Fin n → ℝ := fun i j => Ws (w, i, j)
def Univ.prodLaw {n : ℕ} (ν : Idx M n → Measure ℝ) : Measure (Idx M n → ℝ) := Measure.pi ν
structure Univ.Std (μ : Measure ℝ) : Prop where
  prob : IsProbabilityMeasure μ
  int : Integrable (fun x => x ^ 2) μ
  mean : ∫ x, x ∂μ = 0
  var : ∫ x, x ^ 2 ∂μ = 1
structure Univ.InClass (m : ℕ → ℝ) (ν : Measure ℝ) : Prop where
  prob : IsProbabilityMeasure ν
  mean : ∫ x, x ∂ν = 0
  var_le : ∫ x, x ^ 2 ∂ν ≤ 1
  mom : ∀ k : ℕ, Integrable (fun x => |x| ^ k) ν ∧ ∫ x, |x| ^ k ∂ν ≤ m k
structure EntryLaws (M : ℕ) where
  law : (n : ℕ) → Idx M n → Measure ℝ
  std : ∀ n e, Univ.Std (law n e)
  moments : ∃ m : ℕ → ℝ, ∀ n e, Univ.InClass m (law n e)
abbrev PrimitiveDraw (M V n : ℕ) := (Fin n → Fin V → ℝ) × (Idx M n → ℝ)
abbrev primitiveLaw (M V n : ℕ) : Measure (PrimitiveDraw M V n) :=
  (Measure.pi fun _ : Fin n => stdPi V).prod (matsLaw M n)
def drawLaw {M : ℕ} (E : EntryLaws M) (V n : ℕ) : Measure (PrimitiveDraw M V n) :=
  (Measure.pi fun _ : Fin n => stdPi V).prod (Univ.prodLaw (E.law n))
```

### 1.2 Programs (frozen: scalars c are fixed, no Avg feedback)

Line k < K produces a register h^k ∈ ℝⁿ and a G-var g^k ∈ ℝⁿ. Row α of the first k lines is
R^{<k}_α = (g^0_α..g^{k−1}_α, h^0_α..h^{k−1}_α) ∈ ℝ^{2k}.
- **Register (OuterNonlin of order r_k):** h^k_α = n^{−r_k} Σ_{β∈[n]^{r_k}} κ_k(c; R^{<k}_α; R^{<k}_{β_1}, …, R^{<k}_{β_{r_k}}).
  On an input line the kernel is replaced by 1.
- **G-var:** register line → 0; input line v → x⁰_{·,v}; MatMul line (w, t, s) → n^{−1/2} W_w (s h^k) if t = false,
  n^{−1/2} W_wᵀ (s h^k) if t = true.

So a matrix may be reused any number of times, in both orientations, on vectors depending on it (WᵀWx, Wφ(Wx),
backprop through the same W, OuterNonlins coupling all rows). Each kernel κ_k is pseudo-Lipschitz, and under
`SmoothPrefix` it is C^∞ in (c, all slots) with every derivative polynomially bounded.

```lean
inductive PrimitiveStep (M V : ℕ) where
  | register
  | matMul (label : Fin M) (transpose : Bool) (scale : ℝ)
  | input (label : Fin V)
abbrev Slots (k r : ℕ) := (Fin (k + k) → ℝ) × (Fin r → Fin (k + k) → ℝ)
abbrev Outer.Kern (r : ℕ → ℕ) : Type := (b : ℕ) → (Fin (b + b) → ℝ) → (Fin (r b) → Fin (b + b) → ℝ) → ℝ
def PLn (f : E → ℝ) (L : ℝ) (p : ℕ) : Prop := ∀ x y, |f x - f y| ≤ L * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖
structure ScalarKernels (d : ℕ) where
  order : ℕ → ℕ
  kernel : (Fin d → ℝ) → Outer.Kern order
  regular : ∀ k, ∃ (L : ℝ) (p : ℕ),
    PLn (fun x : (Fin d → ℝ) × Slots k (order k) => kernel x.1 k x.2.1 x.2.2) L p
structure PrimitiveProgram (M V d : ℕ) extends ScalarKernels d where
  step : ℕ → PrimitiveStep M V
-- input lines use the constant kernel 1
def stepKernel (s : PrimitiveStep M V) (κ : X → Y → ℝ) : X → Y → ℝ :=
  match s with | .register => κ | .matMul _ _ _ => κ | .input _ => fun _ _ => 1
def PrimitiveProgram.lineKernel (c : Fin d → ℝ) : Outer.Kern P.order := fun k => stepKernel (P.step k) (P.kernel c k)
-- registers of a stage-a G-var array (Outer.reg) and the row (g^{<b}, h^{<b}) (Outer.row)
def Outer.reg {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) : Fin n → ℝ :=
  if h : b ≤ a then
    let R : Fin n → Fin (b + b) → ℝ := fun γ =>
      Fin.append (fun c : Fin b => G γ (Fin.castLE h c)) (fun c : Fin b => reg G c γ)
    fun α => (∑ β : Fin (r b) → Fin n, ψ b (R α) (fun l => R (β l))) / (n : ℝ) ^ r b
  else 0
def Outer.row {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) (h : b ≤ a) (γ : Fin n) : Fin (b + b) → ℝ :=
  Fin.append (fun c : Fin b => G γ (Fin.castLE h c)) (fun c : Fin b => reg r ψ G c γ)
def Ops.linear (factor : α) (w : Fin m → Fin n → α) (x : Fin n → α) : Fin m → α := fun i => dot n (w i) x * factor
def Ops.linearT (factor : α) (w : Fin m → Fin n → α) (x : Fin m → α) : Fin n → α :=
  fun j => dot m x (fun i => w i j) * factor
def stepValue (s : PrimitiveStep M V) {n : ℕ} (x : PrimitiveDraw M V n) (h : Fin n → ℝ) : Fin n → ℝ :=
  match s with
  | .register => 0
  | .input v => fun i => x.1 i v
  | .matMul w t s =>
    if t then Ops.linearT (1 / Real.sqrt n) (blk x.2 w) (fun i => s * h i)
    else Ops.linear (1 / Real.sqrt n) (blk x.2 w) (fun i => s * h i)
def PrimitiveProgram.gvars (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :
    (k : ℕ) → Fin n → Fin k → ℝ
  | 0 => fun _ => Fin.elim0
  | k + 1 =>
    let G := PrimitiveProgram.gvars P c x k
    fun i => Fin.snoc (G i) (stepValue (P.step k) x (Outer.reg P.order (P.lineKernel c) G k) i)
abbrev PrimitiveProgram.rows (K : ℕ) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :=
  Outer.row P.order (P.lineKernel c) (P.gvars c x K) K le_rfl
-- SmoothPrefix P.encoded K: for every k < K, (c, slots) ↦ κ_k is Univ.PolySmooth (the encoding only relabels lines)
def Univ.PolySmooth {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop :=
  ContDiff ℝ ∞ f ∧ ∀ r : ℕ, ∃ (C : ℝ) (p : ℕ), ∀ u, ‖iteratedFDeriv ℝ r f u‖ ≤ C * (1 + ‖u‖) ^ p
```

### 1.3 MatMul outputs and the metric

S(x) ∈ ℝ^{n×K}: column k is g^k if line k is a MatMul, else 0. The metric is TP4b's tensor distance
d(A, B) = (n^{-1} Σ_{α,k} (A_{αk} − B_{αk})²)^{1/2}, and W_q is Kantorovich's primal inf over couplings.

```lean
def matMulOutputs (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) {n : ℕ}
    (x : PrimitiveDraw M V n) : Rows n K :=            -- Rows n k := Fin n → Fin k → ℝ
  fun α k => match P.step k with
    | .matMul _ _ _ => P.rows K c x α (Fin.castAdd K k)
    | _ => 0
def Stab.ms {n : ℕ} (v : Fin n → ℝ) : ℝ := (∑ i, v i ^ 2) / n
def traceDistance {n k : ℕ} (A B : Fin n → Fin k → ℝ) : ℝ := Real.sqrt (∑ c, Stab.ms fun i => A i c - B i c)
def scaledFlat {n k : ℕ} (A : Rows n k) : Fin (n * k) → ℝ := fun j =>
  A (finProdFinEquiv.symm j).1 (finProdFinEquiv.symm j).2 / Real.sqrt n
def rowDistance {j : ℕ} (x y : Fin j → ℝ) : ℝ≥0∞ :=
  edist (WithLp.toLp 2 x : EuclideanSpace ℝ (Fin j)) (WithLp.toLp 2 y)
def wasserstein {j : ℕ} (q : ℝ) (μ ν : Measure (Fin j → ℝ)) : ℝ≥0∞ :=
  ⨅ (π : Measure ((Fin j → ℝ) × (Fin j → ℝ))) (_ : π.fst = μ) (_ : π.snd = ν),
    (∫⁻ z, rowDistance z.1 z.2 ^ q ∂π) ^ (1 / q)
def tensorWasserstein {n k : ℕ} (q : ℝ) (μ ν : Measure (Rows n k)) : ℝ≥0∞ :=
  wasserstein q (μ.map scaledFlat) (ν.map scaledFlat)
```

### 1.4 Non-degeneracy

`P.encoded.ketRow c K K ξ ∈ ℝ^{2K}` is the Tensor Programs ket row (Z^{g^0..g^{K−1}}, Z^{h^0..h^{K−1}}) of the program at
scalars c, realised as a measurable function of ξ ~ N(0, I_K): MatMul kets are Ẑ (jointly Gaussian) plus Ż (the
correction from earlier transposed uses of the same matrix), input kets are N(0,1), and OuterNonlin registers integrate
κ_k over independent ket copies. Empirical Grams converge to ket Grams: n^{-1}⟨h^a, h^b⟩ → E[Z^{h^a}Z^{h^b}].
`ketIn c ξ k = s_k · Z^{h^k}(ξ)` is the ket of line k's MatMul input (s_k its scale, 0 on non-MatMul lines).

```lean
def NonDegenerateKets {V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) : Prop :=
  ∀ (w : Fin M) (t : Bool) (u : Fin K → ℝ),
    (∀ k : Fin K, u k ≠ 0 → ∃ s, P.step k = .matMul w t s) →
    (∫ ξ, (∑ k : Fin K, u k * P.encoded.ketIn c ξ k) ^ 2 ∂stdPi K) = 0 → u = 0
```

In words: for each matrix w and orientation t, the ket Gram of the inputs of the (w,t)-MatMuls is nonsingular (a
scale-0 MatMul counts as degenerate). Let λ̊ > 0 be the smallest eigenvalue over these Grams.

### 1.5 The target

```lean
theorem theorem_T_cond {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (hnd : NonDegenerateKets P K c)
    {q : ℝ} (hq : 1 ≤ q) {δ : ℝ} (hδ : 0 < δ) (M_pow : ℕ) :
    ∃ (B : ∀ n, Set (Fin n → Fin V → ℝ)) (C_B C : ℝ),
      (∀ n, MeasurableSet (B n)) ∧
      (∀ᶠ n in atTop, (Measure.pi fun _ : Fin n => stdPi V) (B n) ≤
        ENNReal.ofReal (C_B * (n : ℝ) ^ (-(M_pow : ℝ)))) ∧
      (∀ᶠ n in atTop, ∀ x₀ ∉ B n, tensorWasserstein q
        ((Univ.prodLaw (E.law n)).map fun W => matMulOutputs P K c (x₀, W))
        ((matsLaw M n).map fun G => matMulOutputs P K c (x₀, G)) ≤
          ENNReal.ofReal (C * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ))) := by
  sorry
```

**In words.** For a smooth, frozen, non-degenerate program, every q ≥ 1, δ > 0 and M_pow: off a measurable x⁰-event
B_n of probability ≤ C_B n^{−M_pow}, for each fixed x⁰ the laws of S(x⁰, W) and S(x⁰, G) are within C n^{−1/2+δ} in
tensor W_q. Equivalently, the Euclidean W_q on ℝ^{n×K} is ≤ C n^δ. The dimension nK grows, so any route must be
dimension-free at this scale.

## 2. How it is used, and what would suffice

Everything below is proved in Lean on the branch (no `sorry` other than `theorem_T_cond`):

1. **`theorem_T`** (from `theorem_T_cond` via countable x⁰-cells, `lemma_trunc_x0` and Hölder on B): for every p ≥ 1,
   δ > 0 there are probability measures π_n on (x⁰, S, S′) with (x⁰, S) ~ Law(x⁰, S(x⁰, W)) and
   (x⁰, S′) ~ Law(x⁰, S(x⁰, G)), and eventually ‖d(S, S′)‖_{L^p(π_n)} ≤ C n^{−1/2+δ}. It uses `theorem_T_cond` only at
   q = p and M_pow = ⌈p(1 + 2δ)⌉.
2. **`nondegenerate_rows_nongaussian`** (from `theorem_T` at p = 2q via the W-free replay rows = Φ(x⁰, S) and its
   Π-Lipschitz bound): for non-degenerate smooth P, every column selection σ, q ≥ 1, ε > 0,
   n^{1/2−ε} · tensorW_q(Law rows_σ under drawLaw E, Law rows_σ under primitiveLaw) → 0.
3. **`frozen_g10`**: `FrozenG10 E V d K` (statement 2 for every smooth P, no non-degeneracy), by strong induction on K:
   no MatMul ⇒ the laws coincide; otherwise `lemma_red` (which assumes FrozenG10 for all K′ < K) yields a
   non-degenerate P_red (length K_red, not claimed ≤ K; each reduction step removes one MatMul line) whose rows are
   pathwise Õ(n^{−1/2}) from P's under both draws, then statement 2 for P_red and the W_q triangle inequality.
4. The headline (`nexort_vector_wasserstein_nongaussian`) follows from `frozen_g10`, scalar freezing and the Gaussian
   rate G1.

So any one of these replaces `theorem_T_cond`: **(A)** `theorem_T_cond` as stated; **(B)** `theorem_T`; **(C)**
statement 2 (unconditional, x⁰ not shared); **(D)** `FrozenG10` for every K by any induction you like (e.g. on the
number of MatMul lines, using `lemma_red` with its stated hypothesis). Pick whichever minimises total formalisation.

## 3. Givens: proved in Lean (free to use)

Here Λ(x) := 1 + Σ_w ‖W_w/√n‖_op + max_{α,j} |rows_{αj}(x)|; ‖·‖ on arrays is the sup norm. Õ(n^a) means: for every
p ≥ 1, ε > 0, ‖Y_n‖_{L^p} ≤ C n^{a+ε} eventually.

- **G1 `rows_wasserstein`.** Gaussian draw, any PL program, scalars at L^p rate around c₀: rows (any columns) are
  within Õ(n^{−1/2}) of n iid ket rows in tensor W_q, every q ≥ 1.
- **G2 (scalar rates, Setup 2.6.4).** Every Avg n^{-1}Σ_α f(R_α) (f polynomially smooth) of a smooth program, with Avg
  feedback, is within Õ(n^{−1/2}) of its ket limit in every L^p. `mean_gaussian_comparison`: |E_W avg − E_G avg| ≤ C/√n.
- **TP4b Lemmas 4.9.2–4.9.3 (`regular_prefix`, `readout_partials`).**
  - Every moment of every row coordinate, and of each of its entry derivatives ∂_{e_1}⋯∂_{e_R} (any R), is bounded
    uniformly in n, in the row, in the entries, and over **all** product entry laws in `InClass m`. The constant depends
    on m, R, the program and a bound on ‖c‖. (Entries are unit-scale; the 1/√n sits in the MatMul.)
  - Pull-back without width factor: for any family A_α with the same uniform bounds, Σ_α A_α ∂_e R_{α j} also has
    them, for every entry e.
  - For an Avg readout, n·∂_e(avg) has bounded moments.
  - Hence `smooth_maxRow`: max_α ‖R_α‖ = Õ(1).
- **`opNorm_moments`.** ∀ m, q ≥ 1, ε > 0 ∃ C ∀ n ≥ 1, every product law with entries in `InClass m`, every w:
  ‖ ‖W_w/√n‖_op ‖_{L^q} ≤ C n^ε (trace method; uniform over the class, so over interpolations √s W + √(1−s) G and
  truncations).
- **Uniformity device.** `EntryLaws.law` may depend on n arbitrarily, so a bound for every `EntryLaws` gives a bound
  uniform over any family of laws (diagonal argument), e.g. over s ∈ [0,1] for Y_s.
- **`lemma_trunc_a`** (TRUNC(a)): same x⁰ ⇒ d(rows(x), rows(x′)) ≤ A (1 + ‖c‖ + Λ(x) + Λ(x′))^D max_w ‖(W_w − W′_w)/√n‖_op.
- **`lemma_trunc_x0`:** same W, ‖x⁰ − x⁰′‖_∞ ≤ 1 ⇒ ‖rows(x) − rows(x′)‖_∞ ≤ A (n+1)^D (1 + ‖c‖ + Λ(x))^D ‖x⁰ − x⁰′‖_∞.
- **`wFreeRows_matMulOutputs`, `wFreeRows_lipschitz`:** rows(x) = Φ(x⁰, S(x)) with Φ W-free, and
  d(Φ(x⁰,S), Φ(x⁰,S′)) ≤ A (1 + ‖c‖ + ‖Φ(x⁰,S)‖ + ‖Φ(x⁰,S′)‖)^D d(S, S′).
- **Lemma AB `swapCouple_lp`** (quantile swap chain + Gaussian completion). For k, m, p ≥ 1, δ > 0 there is C such that
  for all n, all laws ν_β (β < n) with `Std ν_β ∧ InClass m ν_β`, every A ∈ ℝ^{n×k} with rows ‖A_β‖ ≤ M′: an explicit
  measurable map ξ = swapCouple(w, z, g) of w ~ ⊗ν_β and Gaussian auxiliaries satisfies ξ ~ N(0, I_n) exactly and
  ‖Aᵀw − Aᵀξ‖_{L^p} ≤ C M′ n^δ. (1-D: `swap_displacement`.)
- **Theorem S `staged_coupling` / `nongaussian_rows_wasserstein`.** If P is *staged* (each matrix used by one run of
  consecutive MatMul lines, one orientation, whose registers read only lines before the run), there is a measurable map
  from (Setup 2.6.4 draw, Gaussian auxiliaries) onto an exact Setup 2.6.3 draw, keeping x⁰, with d(rows, rows′) = Õ(n^{−1/2});
  hence statement 2 for staged programs. It applies Lemma AB row by row of each matrix with inputs fixed.
- **`lemma_red`** as in §2.3; **`frozen_g10_no_matMul`**.
- **Coupling and gluing:** `tensorWasserstein_triangle` (q ≥ 1); `exists_coupling_lt` (a strict bound on tensorW_p of
  pushforwards gives a coupling of the sources with L^p cost below it; standard Borel target); `exists_lift_coupling`
  (lift a coupling of pushforwards through `condKernel`); `exists_cell_coupling` (glue x⁰-conditional couplings over
  countable cells, no measurable selection).
- **Concentration:** `centered_moment_of_replacements`: for a product law and F with
  E|F(W) − F(W^{(e)})|^{2k} ≤ B for every single-entry resample W^{(e)},
  E|F − EF|^{2k} ≤ ((2k−1)·#entries)^k B. Gaussian Poincaré (`poincare_smooth`), Gaussian Lipschitz moments
  (`gaussian_lipschitz_moment`), Efron–Stein, multivariate Gaussian Stein identity (`stein_multivariateGaussian`).
- **Õ calculus** (`OTilde`: sums, Hölder products, powers, max over n rows, comparison).

Mathlib (as we understand it) has: product and pushforward measures, `gaussianReal`, multivariate Gaussians,
disintegration (`condKernel`) on standard Borel spaces, L^p/Hölder/Minkowski/Markov, `ContDiff`/`iteratedFDeriv`,
one-variable Taylor with remainder, differentiation under the integral, convolution with smooth bumps, Rademacher's
theorem in finite dimension, sub-Gaussian MGFs and Hoeffding, ODE existence (Picard–Lindelöf). It lacks (as far as we
know) Wasserstein spaces, Kantorovich–Rubinstein duality, optimal-plan existence, the continuity equation, Malliavin
calculus, Meyer and hypercontractivity inequalities, Cameron–Martin, Talagrand's convex concentration and Latała's
bound. Treat anything else you need as Mathlib-missing and estimate its size.

## 4. The existing proof and why it is long

The refereed paper proof of Theorem T, for fixed x⁰ off a bad event:
1. **Truncate** entries to W̃ (|W̃_e| ≤ n^{δ₃}, mean 0, variance 1), L^{2q} cost n^{−K} via TRUNC(a) and Hölder.
2. **Interpolate** Y_s = √s W̃ + √(1−s) G on s ∈ [0, 1−τ], τ = n^{−1+δ}; the endpoint cut costs Õ(n^δ) via TRUNC(a).
3. **Smooth outputs:** μ^ε_s = Law(S(Y_s) + εZ), ε = n^{−1/2+δ/2}, Z ~ N(0, I_{nK}).
4. **Continuity equation** (Ambrosio–Gigli–Savaré Thm 8.3.1):
   W_q(μ^ε_0, μ^ε_{1−τ}) ≤ ∫ sup{E⟨Ṡ_s, φ_ε(S_s)⟩ : ‖φ(S_s + εZ)‖_{L^{q′}} ≤ 1} ds, with φ_ε = φ * N(0, ε²I).
5. **Cumulant expansion in entries:** exact Stein on G, Taylor to order P on W̃. Second cumulants cancel. The main terms
   are Σ_e ξ_{e,p} ∂_e^{p−1}F_e, with F_e = χ⟨∂_e S, φ_ε(S)⟩, |ξ_{e,p}| ≤ n^{−p/2+Pδ₃} and p ≥ 3.
6. **Main terms:** move the derivatives off φ_ε by iterated Malliavin integration by parts in G. This needs a
   dimension-free Meyer bound on the divergence, a pull-back through the carré du champ Γ₀ = n^{-1}JJᵀ = 𝓛C𝓛ᵀ, and a
   tangent/normal split of the slots ∂_e^m S against the exact identities ⟨u, Wx⟩ = ⟨Wᵀu, x⟩ (normal frame, frame-family
   calculus, Gaussian-tangent covariance bounds). Each order p contributes n^{(3−p)/2+δ/2}(1−s)^{−k/2}, and the
   s-integral is Õ(1).
7. **Remainders** at displaced points: a Gaussian shift (Cameron–Martin, hypercontractivity) and the cutoff.
8. **Cutoff χ (LOC):** a smooth function of Y equal to 1 off an event of probability ≤ n^{−K}, uniformly in s. It is
   built from three functionals with thresholds:
   - c_op = Σ_w n^{-1}tr(Y_wY_wᵀ)^k, constant threshold θ_op = (2C₁)^{2k}, with C₁ from Latała's E‖W̃‖_op = O(1);
     P(χ < 1) needs Talagrand's concentration of ‖W̃‖_op;
   - c_∞ = Σ n^{-1}Σ_α x_α^{2k};
   - κ = Σ ‖empirical Gram − ket Gram‖_F² (non-degeneracy enters here, via G2 along Y_s).

   On supp χ: Λ ≤ C n^{δ′}, all λ_min ≥ λ̊/2, and every derivative of χ is ≤ n^{cδ′}.
9. **Bad x⁰-event** by Markov on conditional moments.

**Lean cost** (the local lead's estimate): 20–40k lines, dominated by (i) the smooth-case continuity-equation bound of
step 4, (ii) a finite-dimensional Gaussian divergence with a dimension-free Meyer-type moment bound for the iterated IBP
of step 6, (iii) LOC and the main-term bounds of steps 6–8, plus Latała and Talagrand.

**Paper-proved, not in Lean** (refereed; usable, but they cost formalisation):
- **Frame bounds (A Lemma 4):** deterministic, for every configuration and every b ≤ b_max:
  max_e ‖∂_e^b x‖₂ ≤ CΛ^D, max_α Σ_e (∂_e^b x_α)² ≤ nCΛ^D, and ‖Σ_e ξ_e ∂_e^b x‖₂ ≤ √n CΛ^D ‖ξ‖₂.
- **Cumulant expansion (A Lemma 7):** along Y_t, Σ_e E[Ẏ_{t,e}F_e(Y_t)] = Σ_{p=3}^P Σ_e E[ξ_{e,p}∂_e^{p−1}F_e(Y_t)] +
  remainders at displaced points, with ξ_{e,p} W_e-measurable and of size n^{−p/2}.
- **Theorem B:** |E F(V(W)) − E F(V(G))| ≤ C L n^{−1/2+δ} for every F ∈ C⁴ with |∇F[v]| ≤ L n^{−1/2}‖v‖ and
  |∇^kF[v₁..v_k]| ≤ L n^{−1}Π‖v_l‖ (k = 2, 3, 4), V the full row array.

## 5. Dead ends (do not retry without a new idea that addresses the stated reason)

- **Lindeberg with Lipschitz test functions:**
  - W_1 = Õ(n^{−(1/2−1/k*)}) only: n^{−1/6} in general, n^{−1/4} if every μ₃ = 0. Here k* is the first non-Gaussian
    entry moment.
  - It needs Kantorovich–Rubinstein duality.
  - The bound is sharp configuration-wise. Example: y = Wx, x = φ(x⁰) with Eφ³ ≠ 0, μ₃ ≍ n^{−3/2}, and
    F(V) = (σ/n)Σ_i cos(y_i/σ), where the order-3 term is ≍ σ^{−2}n^{−1/2}. It is exponentially small at typical
    configurations, so beating it needs an IBP against Law V(Y_t), which is singular for general programs.
  - W_1 → W_q via moments divides the exponent by q.
- **Stein's method conditioned on W** (exchangeable pairs, Föllmer/FSWW kernels): the Stein kernel carries a Wishart
  fluctuation of Hilbert–Schmidt size √n, even for Gaussian W. Removing it needs a posterior-level universality
  statement.
- **Condition-then-couple and adapted couplings:** for ±1 entries W is determined by Wx, and adapted couplings cost √n.
  Lemma AB / Theorem S need each matrix's inputs independent of it (staged); they break at the first reuse on its own
  output.
- **No martingale structure** for the hybrid (partially swapped) chain.
- **Per-entry change of measure** fails for ±1 entries near s = 1: the density ratios blow up like e^{c/(1−s)}.
- **Heuristic, unproved:** a small Gaussian component √τG′ with IBP in G′ gave O(τ^{−1}) for the order-3 term.
  Otto–Benamou–Brenier with v_t = E[∂_tV | V] reproduces the Lipschitz obstruction.
- **Without RED:** near-singular finite-n Grams (λ_min ≍ n^{−1} while the ket Gram is singular) cost √n per pulled-back
  slot.

## 6. Targets, in priority order

**1. A short route.** Evaluate each candidate below, and any better one you find. For each, say:
- whether it reaches n^{−1/2+δ} in tensor W_q for every q ≥ 1, uniformly enough (dimension nK);
- which Mathlib-missing tools it needs, with a rough Lean size;
- where exactly it breaks, if it does (PROVED/REFUTED for that route-level claim).

Candidates:
- (a) Stein's method or exchangeable pairs in W_p (e.g. Ledoux–Nourdin–Peccati, Fathi, Bonis-type W_p bounds).
- (b) Zolotarev / ideal-metric smoothing with an explicit smoothing-error trade-off (Theorem B already gives n^{−1/2}
  for C⁴ test functions in the d-geometry).
- (c) Talagrand-free transport exploiting the conditional structure (given x⁰, the matrices have independent rows
  and entries).
- (d) Bobkov's or Bonis's W_p CLT rates, or Zhai / Eldan–Mikulincer–Zhai, applied to some exact decomposition of S.
- (e) Lindeberg plus a smoothing step that recovers n^{−1/2+δ} in W_p, now that n^δ losses are allowed.
- (f) Induction on program length or on the number of MatMul lines, using `theorem_T`/`FrozenG10` on shorter prefixes,
  `lemma_red`, G1, Lemma AB / Theorem S and the gluing lemmas. Say exactly what the one-extra-MatMul step needs when
  the matrix has been used before.
- (g) A shortened transport route: keep steps 1–9 but replace each Mathlib-missing piece by a finite-dimensional
  argument at fixed n with constants uniform in n. For example: a W_q bound for smooth positive densities via an
  explicit flow; finite-dimensional Hermite / Gaussian IBP in place of Malliavin calculus; explicit moment bounds in
  place of Meyer. Is the Meyer bound needed dimension-free, or does the frame structure allow a cruder one?

**2. The chosen route, written out in full.** Give a complete proof of the replacement you pick from §2 (A–D). State
every lemma precisely (hypotheses, quantifiers, what each constant depends on) and order them for formalisation. Map
every step to a §3 given, a Mathlib fact, or a new lemma with its proof. End with a table: new lemma → rough Lean lines →
what it needs. The goal is a total far below 20k lines; say honestly if none is.

**3. The n^{δ′} cutoff saving: prove or refute.** The claim: in step 8, replace the constant threshold θ_op by
θ_op := n^{δ′}, so that Latała and Talagrand are not needed anywhere in Theorem T. The proposed reasons:
- P(c_op(Y_s) > n^{δ′}) ≤ n^{−K} by Markov at a high moment, using `opNorm_moments` uniformly in s and over the
  truncation, since c_op ≤ M‖Y‖_op^{2k};
- on supp χ, ‖Y‖_op ≤ (2n^{1+δ′})^{1/(2k)} ≤ C n^{δ′} once k ≥ (1+δ′)/(2δ′);
- the c_op-derivative bounds of LOC pick up θ_op² = n^{2δ′}, an M-power with exponent independent of k, so the
  parameter order P → c_* → (δ₃, δ′) → k stays non-circular.

Check every place Theorem T used Latała, Talagrand, or the constancy of θ_op: C₁, the condition 4^k > L, LOC(iii), and
any remainder bound. Then state the corrected lemma.

**4. The weakest sufficient statement.** If `theorem_T_cond` is stronger than the chain of §2 needs, give the weakest
version that suffices, with the exact reduction to `FrozenG10`. Possible weakenings: a fixed M_pow, q = p, an integrated
rather than pointwise-in-x⁰ bound, or dropping non-degeneracy. Say which existing Lean steps (cells gluing,
`lemma_trunc_x0`, the Π-Lipschitz replay) it lets us delete.

**5. Go further.** Then do the most valuable next thing:
- generalise, e.g. a route that also removes `lemma_red` or the frozen-scalar step, or gives explicit (not Õ)
  constants;
- harden the weakest step of your proof;
- or say what the most valuable next result is and why.

## 7. Format

Lemma-structured. Every probabilistic step names the coupling or probability space it lives on. Every constant names
its dependencies (q, δ, K, m, the smoothness profile up to a stated order, λ̊, the program). Prefer explicit couplings,
moment inequalities and finite-dimensional calculus over soft or infinite-dimensional arguments. Put the PROVED / OPEN /
REFUTED label on every lemma and route-level claim, and list at the end every outside result you used with its exact
statement.
