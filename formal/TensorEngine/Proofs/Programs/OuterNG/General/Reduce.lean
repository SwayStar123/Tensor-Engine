/- Lemma RED (Part I §2): a degenerate MatMul ket is a combination of earlier same-matrix kets; replacing that
   MatMul by the combination (`reduceAt`) moves the rows by `Õ(n^(-1/2))` under both draw laws and removes one
   MatMul line, so iterating reaches a non-degenerate prefix (`lemma_red`). -/
import TensorEngine.Proofs.Blocks.UniversalRegularity
import TensorEngine.Proofs.Programs.OuterNG.Concentration
import TensorEngine.Proofs.Programs.OuterNG.General.Moments
import TensorEngine.Proofs.Programs.OuterNG.General.Perturb
import TensorEngine.Proofs.Programs.OuterNG.PLWasserstein

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Limits

variable {E F : Type*} [SeminormedAddCommGroup E] [SeminormedAddCommGroup F] {f : E → ℝ} {L : ℝ} {p : ℕ}

/-- Composition with an additive map of norm at most `C` keeps pseudo-Lipschitz regularity. -/
lemma PLn.comp_linear (hf : PLn f L p) (A : F →+ E) {C : ℝ} (hC : 0 ≤ C) (hA : ∀ x, ‖A x‖ ≤ C * ‖x‖) :
    PLn (fun x => f (A x)) (|L| * (1 + C) ^ (p + 1)) p := fun x y => by
  have h1 : 1 + ‖A x‖ + ‖A y‖ ≤ (1 + C) * (1 + ‖x‖ + ‖y‖) := by
    nlinarith [hA x, hA y, norm_nonneg x, norm_nonneg y]
  have h2 : ‖A x - A y‖ ≤ (1 + C) * ‖x - y‖ := by
    rw [← map_sub]
    nlinarith [hA (x - y), norm_nonneg (x - y)]
  calc |f (A x) - f (A y)| ≤ |L| * (1 + ‖A x‖ + ‖A y‖) ^ p * ‖A x - A y‖ := hf.abs (A x) (A y)
    _ ≤ |L| * ((1 + C) * (1 + ‖x‖ + ‖y‖)) ^ p * ((1 + C) * ‖x - y‖) := by gcongr
    _ = |L| * (1 + C) ^ (p + 1) * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖ := by ring

end TensorEngine.Limits

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

section FrozenDefs

variable {M : ℕ}

/-- Non-degeneracy (Part I §2 Def 2.2): per `(w, t)`, the `(w, t)`-MatMul input kets `ketIn` are L²-linearly
    independent; `ketIn` carries the MatMul scale, so a scale-0 MatMul counts as degenerate. -/
def NonDegenerateKets {V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) : Prop :=
  ∀ (w : Fin M) (t : Bool) (u : Fin K → ℝ),
    (∀ k : Fin K, u k ≠ 0 → ∃ s, P.step k = .matMul w t s) →
    (∫ ξ, (∑ k : Fin K, u k * P.encoded.ketIn c ξ k) ^ 2 ∂stdPi K) = 0 → u = 0

/-- **Corollary G10** at frozen scalars (Part I §8): for every smooth prefix of length `K` and column selection,
    the Setup 2.6.4 and Setup 2.6.3 laws are `Õ(n^(-1/2))` apart in tensor `W_q`. -/
def FrozenG10 (E : EntryLaws M) (V d K : ℕ) : Prop :=
  ∀ (P : PrimitiveProgram M V d), SmoothPrefix P.encoded K → ∀ (c : Fin d → ℝ) {m : ℕ}
    (σ : Fin m → Fin (K + K)) {q : ℝ}, 1 ≤ q → ∀ {ε : ℝ}, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
      ((primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) atTop (𝓝 0)

end FrozenDefs

section Reduction

variable {M V d : ℕ}

/-- Whether a step is a MatMul. -/
def stepIsMatMul : PrimitiveStep M V → Bool
  | .matMul _ _ _ => true
  | _ => false

/-- The number of MatMul lines below `L`. -/
def matMulCount (Q : PrimitiveProgram M V d) (L : ℕ) : ℕ :=
  ((Finset.range L).filter fun k => stepIsMatMul (Q.step k) = true).card

/-- The combination `Σ_b coef_b G_b` of the G-vars `b < a` of a row at stage `k`. -/
def gvarComb {a k : ℕ} (coef : Fin a → ℝ) : (Fin (k + k) → ℝ) →ₗ[ℝ] ℝ :=
  ∑ b : Fin a, if h : (b : ℕ) < k then coef b • (LinearMap.proj (Fin.castAdd k ⟨b, h⟩) : (Fin (k + k) → ℝ) →ₗ[ℝ] ℝ)
    else 0

/-- A row at stage `k` with G-var `a` read as `gvarComb coef` (the identity when `k ≤ a`). -/
def substRow {k : ℕ} (a : ℕ) (coef : Fin a → ℝ) : (Fin (k + k) → ℝ) →ₗ[ℝ] (Fin (k + k) → ℝ) :=
  LinearMap.pi fun j => if (j : ℕ) = a ∧ a < k then gvarComb coef else (LinearMap.proj j : (Fin (k + k) → ℝ) →ₗ[ℝ] ℝ)

/-- `substRow` on a kernel's anchor and summed rows, scalars kept. -/
def substArgs {k r : ℕ} (a : ℕ) (coef : Fin a → ℝ) :
    ((Fin d → ℝ) × Slots k r) →ₗ[ℝ] ((Fin d → ℝ) × Slots k r) :=
  LinearMap.prodMap LinearMap.id
    (LinearMap.prodMap (substRow a coef) (LinearMap.pi fun l =>
      substRow a coef ∘ₗ (LinearMap.proj l : (Fin r → Fin (k + k) → ℝ) →ₗ[ℝ] (Fin (k + k) → ℝ))))

/-- `gvarComb` is bounded by `Σ_b |coef_b|` in the sup norm. -/
lemma abs_gvarComb_le {a k : ℕ} (coef : Fin a → ℝ) (R : Fin (k + k) → ℝ) :
    |gvarComb coef R| ≤ (∑ b, |coef b|) * ‖R‖ := by
  sorry

/-- `substRow` stretches the sup norm by at most `1 + Σ_b |coef_b|`. -/
lemma norm_substRow_le {k : ℕ} (a : ℕ) (coef : Fin a → ℝ) (R : Fin (k + k) → ℝ) :
    ‖substRow a coef R‖ ≤ (1 + ∑ b, |coef b|) * ‖R‖ := by
  sorry

/-- `substArgs` stretches the product norm by at most `1 + Σ_b |coef_b|`. -/
lemma norm_substArgs_le {k r : ℕ} (a : ℕ) (coef : Fin a → ℝ) (z : (Fin d → ℝ) × Slots k r) :
    ‖substArgs a coef z‖ ≤ (1 + ∑ b, |coef b|) * ‖z‖ := by
  sorry

/-- A kernel reading G-var `a` through `substRow` stays pseudo-Lipschitz. -/
lemma substLine_regular {k : ℕ} (a : ℕ) (coef : Fin a → ℝ) (ℓ : Line M V d k) : ∃ (L : ℝ) (p : ℕ),
    Limits.PLn (fun z : (Fin d → ℝ) × Slots k ℓ.order =>
      ℓ.kernel z.1 (substRow a coef z.2.1) fun l => substRow a coef (z.2.2 l)) L p := by
  obtain ⟨L, p, h⟩ := ℓ.regular
  exact ⟨_, p, h.comp_linear (substArgs a coef).toAddMonoidHom (by positivity) (norm_substArgs_le a coef)⟩

/-- The order-0 kernel `gvarComb coef` is pseudo-Lipschitz. -/
lemma combLine_regular (k : ℕ) {a : ℕ} (coef : Fin a → ℝ) : ∃ (L : ℝ) (p : ℕ),
    Limits.PLn (fun z : (Fin d → ℝ) × Slots k 0 => gvarComb coef z.2.1) L p :=
  ⟨∑ b, |coef b|, 0, fun z z' => by
    beta_reduce
    rw [pow_zero, mul_one, ← map_sub]
    exact (abs_gvarComb_le coef _).trans (mul_le_mul_of_nonneg_left
      ((norm_fst_le (z.2 - z'.2)).trans (norm_snd_le (z - z'))) (by positivity))⟩

/-- Line `ℓ` reading G-var `a` as `gvarComb coef`. -/
def substLine {k : ℕ} (a : ℕ) (coef : Fin a → ℝ) (ℓ : Line M V d k) : Line M V d k :=
  ⟨ℓ.step, ℓ.order, fun c R S => ℓ.kernel c (substRow a coef R) fun l => substRow a coef (S l),
    substLine_regular a coef ℓ⟩

/-- Line `ℓ` with its register kept and no G-var. -/
def registerLine {k : ℕ} (ℓ : Line M V d k) : Line M V d k := { ℓ with step := .register }

/-- An order-0 register line holding `gvarComb coef`. -/
def combLine (k : ℕ) {a : ℕ} (coef : Fin a → ℝ) : Line M V d k :=
  ⟨.register, 0, fun _ R _ => gvarComb coef R, combLine_regular k coef⟩

/-- Line `a` loses its MatMul (its register kept), every other line reads G-var `a` as `gvarComb coef`, and line
    `L` becomes a register holding `gvarComb coef`. -/
def reduceAt (Q : PrimitiveProgram M V d) (L a : ℕ) (coef : Fin a → ℝ) : PrimitiveProgram M V d :=
  ofLines fun k =>
    if k = a then registerLine (Q.line k) else if k = L then combLine k coef else substLine a coef (Q.line k)

/-- Columns of `(Q, L)` inside `(reduceAt Q L a coef, L + 1)`: G-var `a` goes to line `L`'s register. -/
def reduceCol (L a : ℕ) (j : Fin (L + L)) : Fin ((L + 1) + (L + 1)) :=
  if (j : ℕ) = a then Fin.natAdd (L + 1) (Fin.last L) else mapSlot Fin.castSucc j

/-- The register combination `Σ_k u_k σ_k H_k` of each row, `H_k` the register of line `k`, `σ_k` its scale. -/
def ketComb (Q : PrimitiveProgram M V d) {L n : ℕ} (u : Fin L → ℝ) (X : Rows n (L + L)) : Fin n → ℝ :=
  fun α => ∑ k : Fin L, u k * Q.encoded.scale k * X α (Fin.natAdd L k)

/-- `u` witnesses a degenerate `(w, t)`-MatMul at `a`: `u_a = 1`, `u = 0` above `a`, and `Σ_k u_k ketIn_k = 0`. -/
structure DegenerateAt (Q : PrimitiveProgram M V d) (L : ℕ) (c : Fin d → ℝ) (u : Fin L → ℝ) (a : Fin L) :
    Prop where
  norm : u a = 1
  top : ∀ k, a < k → u k = 0
  supp : ∃ (w : Fin M) (t : Bool), ∀ k, u k ≠ 0 → ∃ s, Q.step k = .matMul w t s
  ket : (∫ ξ, (∑ k : Fin L, u k * Q.encoded.ketIn c ξ k) ^ 2 ∂stdPi L) = 0

/-- The coefficients `coef_b = -u_b` (`b < a`) expressing ket `a` through the earlier kets. -/
def reduceCoef {L : ℕ} (u : Fin L → ℝ) (a : Fin L) : Fin a → ℝ :=
  fun b => -u (Fin.castLT b (b.isLt.trans a.isLt))

/-- A failure of non-degeneracy has a witness normalized at its largest index. -/
lemma degenerateAt_of_not {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ}
    (h : ¬ NonDegenerateKets Q L c) : ∃ (u : Fin L → ℝ) (a : Fin L), DegenerateAt Q L c u a := by
  sorry

/-- Reducing a MatMul line keeps the prefix polynomially smooth (`Blocks.polySmooth_comp_linear`). -/
lemma reduceAt_smooth {Q : PrimitiveProgram M V d} {L a : ℕ} {coef : Fin a → ℝ}
    (hs : SmoothPrefix Q.encoded L) (haL : a < L) (hmat : stepIsMatMul (Q.step a) = true) :
    SmoothPrefix (reduceAt Q L a coef).encoded (L + 1) := by
  sorry

/-- The MatMul lines of the reduced prefix are MatMul lines of `(Q, L)`. -/
lemma reduceAt_matMul {Q : PrimitiveProgram M V d} {L a : ℕ} {coef : Fin a → ℝ} {k : ℕ} (hk : k < L + 1)
    (hmat : stepIsMatMul ((reduceAt Q L a coef).step k) = true) : k < L ∧ stepIsMatMul (Q.step k) = true := by
  sorry

/-- Reducing a MatMul line strictly lowers the MatMul count. -/
lemma matMulCount_reduceAt_lt {Q : PrimitiveProgram M V d} {L a : ℕ} {coef : Fin a → ℝ} (haL : a < L)
    (hmat : stepIsMatMul (Q.step a) = true) : matMulCount (reduceAt Q L a coef) (L + 1) < matMulCount Q L := by
  sorry

/-- Gaussian draws: rows are `Õ(n^(-1/2))` from iid ket rows (`rows_wasserstein`), on which the combination
    vanishes a.s. (`DegenerateAt.ket`), so the combination's root mean square is `Õ(n^(-1/2))`. -/
lemma ketComb_gaussian_otilde {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ} {u : Fin L → ℝ} {a : Fin L}
    (hu : DegenerateAt Q L c u a) :
    OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
      fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  sorry

/-- Setup 2.6.4 draws: the combination is a polynomially Lipschitz function of the rows at `a`
    (`abs_reg_sub_le`), so `FrozenG10` at `a`, Hölder and `smooth_maxRow` transfer the Gaussian rate. -/
lemma ketComb_otilde {E : EntryLaws M} {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ} {u : Fin L → ℝ}
    {a : Fin L} (hih : FrozenG10 E V d a) (hs : SmoothPrefix Q.encoded L) (hu : DegenerateAt Q L c u a)
    (hG : OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
      fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x)))) :
    OTilde (fun n => drawLaw E V n) (-(1 / 2)) fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  sorry

/-- Pathwise (as `lemma_trunc_a`): the reduced rows read through `reduceCol` move by at most a polynomial in
    `1 + ‖c‖ + Λ + Λ'` times `√ms` of the combination, the G-var gap at line `a` being `W · ketComb / √n`. -/
lemma traceDistance_reduceAt_le {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ} {u : Fin L → ℝ}
    {a : Fin L} (hu : DegenerateAt Q L c u a) :
    ∃ (A : ℝ) (D : ℕ), 0 ≤ A ∧ ∀ {n : ℕ} (x : PrimitiveDraw M V n),
      traceDistance (Q.rows L c x)
          (fun α j => (reduceAt Q L a (reduceCoef u a)).rows (L + 1) c x α (reduceCol L a j)) ≤
        A * (1 + ‖c‖ + Lambda Q L c x + Lambda (reduceAt Q L a (reduceCoef u a)) (L + 1) c x) ^ D *
          Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  sorry

/-- The size parameter is measurable in the draw. -/
lemma measurable_Lambda (Q : PrimitiveProgram M V d) (L : ℕ) (c : Fin d → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => Lambda Q L c x := by
  sorry

/-- The combination's root mean square is measurable in the draw. -/
lemma measurable_sqrt_ms_ketComb (Q : PrimitiveProgram M V d) (L : ℕ) (c : Fin d → ℝ) (u : Fin L → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  sorry

/-- The distance to selected columns of another prefix is measurable in the draw. -/
lemma measurable_traceDistance_cols (P Q : PrimitiveProgram M V d) (K L : ℕ) (c : Fin d → ℝ)
    (ι : Fin (K + K) → Fin (L + L)) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => traceDistance (P.rows K c x) fun α j => Q.rows L c x α (ι j) :=
  measurable_traceDistance.comp ((measurable_rows P K c n).prodMk
    (measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (ι j)).comp ((measurable_pi_apply α).comp (measurable_rows Q L c n))))

/-- Powers of the size parameters of two smooth prefixes are `Õ(1)` (`smooth_maxRow`, `opNorm_otilde`). -/
lemma lambda_pow_otilde {Q Q' : PrimitiveProgram M V d} {L L' : ℕ} (hs : SmoothPrefix Q.encoded L)
    (hs' : SmoothPrefix Q'.encoded L') (E : EntryLaws M) (c : Fin d → ℝ) (D : ℕ) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => (1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x) ^ D := by
  sorry

/-- The tensor distance vanishes on the diagonal. -/
private lemma traceDistance_self_eq_zero {n k : ℕ} (A : Rows n k) : traceDistance A A = 0 := by
  simp only [traceDistance, sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    Finset.sum_const_zero, zero_div, Real.sqrt_zero]

/-- `(Q, L, ι)` reproduces the columns of `(P, K)` up to `Õ(n^(-1/2))` under both laws, with smooth prefix and
    every MatMul line below `K`. -/
structure Reduces (E : EntryLaws M) (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (Q : PrimitiveProgram M V d) (L : ℕ) (ι : Fin (K + K) → Fin (L + L)) : Prop where
  smooth : SmoothPrefix Q.encoded L
  matMul_lt : ∀ k < L, stepIsMatMul (Q.step k) = true → k < K
  draw : OTilde (fun n => drawLaw E V n) (-(1 / 2))
    fun _ x => traceDistance (P.rows K c x) fun α j => Q.rows L c x α (ι j)
  gauss : OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
    fun _ x => traceDistance (P.rows K c x) fun α j => Q.rows L c x α (ι j)

/-- Every smooth prefix reduces to itself. -/
lemma reduces_self {P : PrimitiveProgram M V d} {K : ℕ} (hs : SmoothPrefix P.encoded K) (E : EntryLaws M)
    (c : Fin d → ℝ) : Reduces E P K c P K id := by
  have h0 : (fun (n : ℕ) (x : PrimitiveDraw M V n) => traceDistance (P.rows K c x) fun α j => P.rows K c x α (id j)) =
      fun _ _ => 0 :=
    funext fun _ => funext fun x => traceDistance_self_eq_zero (P.rows K c x)
  refine ⟨hs, fun k hk _ => hk, ?_, ?_⟩
  · rw [h0]
    exact OTilde.zero
  · rw [h0]
    exact OTilde.zero

/-- One reduction under the law `E'`: the old error plus `Õ(1) · Õ(n^(-1/2))` from `traceDistance_reduceAt_le`. -/
private lemma reduce_otilde {E' : EntryLaws M} {P Q : PrimitiveProgram M V d} {K L : ℕ} {c : Fin d → ℝ}
    {ι : Fin (K + K) → Fin (L + L)} {u : Fin L → ℝ} {a : Fin L} (hs : SmoothPrefix Q.encoded L)
    (hs' : SmoothPrefix (reduceAt Q L a (reduceCoef u a)).encoded (L + 1)) (hu : DegenerateAt Q L c u a)
    (hold : OTilde (fun n => drawLaw E' V n) (-(1 / 2))
      fun _ x => traceDistance (P.rows K c x) fun α j => Q.rows L c x α (ι j))
    (hdef : OTilde (fun n => drawLaw E' V n) (-(1 / 2))
      fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x)))) :
    OTilde (fun n => drawLaw E' V n) (-(1 / 2)) fun _ x => traceDistance (P.rows K c x)
      fun α j => (reduceAt Q L a (reduceCoef u a)).rows (L + 1) c x α (reduceCol L a (ι j)) := by
  set Q' := reduceAt Q L a (reduceCoef u a)
  obtain ⟨A, D, -, hpath⟩ := traceDistance_reduceAt_le hu
  have hY : OTilde (fun n => drawLaw E' V n) 0 fun _ x =>
      Real.sqrt ((K + K : ℕ) : ℝ) * A * (1 + ‖c‖ + Lambda Q L c x + Lambda Q' (L + 1) c x) ^ D :=
    (lambda_pow_otilde hs hs' E' c D).const_mul (Real.sqrt ((K + K : ℕ) : ℝ) * A)
  have hYm (n : ℕ) : AEStronglyMeasurable (fun x : PrimitiveDraw M V n =>
      Real.sqrt ((K + K : ℕ) : ℝ) * A * (1 + ‖c‖ + Lambda Q L c x + Lambda Q' (L + 1) c x) ^ D)
      (drawLaw E' V n) :=
    (((((measurable_Lambda Q L c n).const_add (1 + ‖c‖)).add (measurable_Lambda Q' (L + 1) c n)).pow_const
      D).const_mul _).aestronglyMeasurable
  have hprod := hY.mul hdef hYm fun n => (measurable_sqrt_ms_ketComb Q L c u n).aestronglyMeasurable
  rw [zero_add] at hprod
  refine (hold.add hprod).mono (fun n => (measurable_traceDistance_cols P Q' K (L + 1) c
    (fun j => reduceCol L a (ι j)) n).aestronglyMeasurable) fun n x => ?_
  beta_reduce
  have h0 : 0 ≤ traceDistance (P.rows K c x) fun α j => Q'.rows (L + 1) c x α (reduceCol L a (ι j)) :=
    Real.sqrt_nonneg _
  rw [abs_of_nonneg h0]
  have h1 := traceDistance_triangle (P.rows K c x) (fun α j => Q.rows L c x α (ι j))
    (fun α j => Q'.rows (L + 1) c x α (reduceCol L a (ι j)))
  have h2 := traceDistance_cols_le ι (Q.rows L c x) fun α j => Q'.rows (L + 1) c x α (reduceCol L a j)
  have hm : 0 ≤ Real.sqrt ((K + K : ℕ) : ℝ) := Real.sqrt_nonneg _
  calc _ ≤ _ := h1
    _ ≤ traceDistance (P.rows K c x) (fun α j => Q.rows L c x α (ι j)) +
        Real.sqrt ((K + K : ℕ) : ℝ) * (A * (1 + ‖c‖ + Lambda Q L c x + Lambda Q' (L + 1) c x) ^ D *
          Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x)))) :=
      add_le_add le_rfl (h2.trans (mul_le_mul_of_nonneg_left (hpath x) hm))
    _ = _ := by ring

/-- A degenerate reducing prefix reduces further with strictly fewer MatMul lines; `ih` is used at the degenerate
    line `a < K` (every MatMul line of `Q` is below `K`). -/
lemma reduces_step {E : EntryLaws M} {P : PrimitiveProgram M V d} {K : ℕ} {c : Fin d → ℝ}
    (ih : ∀ K' < K, FrozenG10 E V d K') {Q : PrimitiveProgram M V d} {L : ℕ} {ι : Fin (K + K) → Fin (L + L)}
    (h : Reduces E P K c Q L ι) (hdeg : ¬ NonDegenerateKets Q L c) :
    ∃ (Q' : PrimitiveProgram M V d) (L' : ℕ) (ι' : Fin (K + K) → Fin (L' + L')),
      Reduces E P K c Q' L' ι' ∧ matMulCount Q' L' < matMulCount Q L := by
  obtain ⟨u, a, hu⟩ := degenerateAt_of_not hdeg
  obtain ⟨_, _, hsupp⟩ := hu.supp
  obtain ⟨s, hs⟩ := hsupp a (hu.norm ▸ one_ne_zero)
  have hmat : stepIsMatMul (Q.step a) = true := by
    simp only [hs, stepIsMatMul]
  have haK : (a : ℕ) < K := h.matMul_lt a a.isLt hmat
  have hs' : SmoothPrefix (reduceAt Q L a (reduceCoef u a)).encoded (L + 1) := reduceAt_smooth h.smooth a.isLt hmat
  have hG := ketComb_gaussian_otilde hu
  have hlaw : (fun n => drawLaw (gaussianEntries M) V n) = fun n => primitiveLaw M V n :=
    funext fun n => drawLaw_gaussianEntries M V n
  refine ⟨reduceAt Q L a (reduceCoef u a), L + 1, fun j => reduceCol L a (ι j),
    ⟨hs', fun k hk hk' => h.matMul_lt k (reduceAt_matMul hk hk').1 (reduceAt_matMul hk hk').2, ?_, ?_⟩,
    matMulCount_reduceAt_lt a.isLt hmat⟩
  · exact reduce_otilde h.smooth hs' hu h.draw (ketComb_otilde (ih a haK) h.smooth hu hG)
  · have hold : OTilde (fun n => drawLaw (gaussianEntries M) V n) (-(1 / 2))
        fun _ x => traceDistance (P.rows K c x) fun α j => Q.rows L c x α (ι j) := by
      rw [hlaw]
      exact h.gauss
    have hdef : OTilde (fun n => drawLaw (gaussianEntries M) V n) (-(1 / 2))
        fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
      rw [hlaw]
      exact hG
    have hnew := reduce_otilde h.smooth hs' hu hold hdef
    rw [hlaw] at hnew
    exact hnew

/-- Iterating `reduces_step` on the MatMul count reaches a non-degenerate reducing prefix. -/
lemma reduces_nonDegenerate {E : EntryLaws M} {P : PrimitiveProgram M V d} {K : ℕ} {c : Fin d → ℝ}
    (ih : ∀ K' < K, FrozenG10 E V d K') (N : ℕ) :
    ∀ (Q : PrimitiveProgram M V d) (L : ℕ) (ι : Fin (K + K) → Fin (L + L)), matMulCount Q L = N →
      Reduces E P K c Q L ι → ∃ (L' : ℕ) (Q' : PrimitiveProgram M V d) (ι' : Fin (K + K) → Fin (L' + L')),
        Reduces E P K c Q' L' ι' ∧ NonDegenerateKets Q' L' c := by
  induction N using Nat.strong_induction_on with
  | h N ihN =>
    intro Q L ι hN h
    by_cases hnd : NonDegenerateKets Q L c
    · exact ⟨L, Q, ι, h, hnd⟩
    · obtain ⟨Q', L', ι', h', hlt⟩ := reduces_step ih h hnd
      exact ihN _ (hN ▸ hlt) Q' L' ι' rfl h'

end Reduction

section Red

variable {M : ℕ}

/-- **Lemma RED** (Part I §2): given `FrozenG10` on every prefix `K' < K`, `(P, K)` reduces to a non-degenerate
    smooth prefix `(P_red, K_red)` matching all columns up to `Õ(n^(-1/2))` under both draw laws. -/
theorem lemma_red {V d : ℕ} (P : PrimitiveProgram M V d) {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) (ih : ∀ K' < K, FrozenG10 E V d K') :
    ∃ (K_red : ℕ) (P_red : PrimitiveProgram M V d) (ι : Fin (K + K) → Fin (K_red + K_red)),
      SmoothPrefix P_red.encoded K_red ∧
      NonDegenerateKets P_red K_red c ∧
      OTilde (fun n => drawLaw E V n) (-(1 / 2))
        (fun _ x => traceDistance (P.rows K c x) fun α j => P_red.rows K_red c x α (ι j)) ∧
      OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
        (fun _ x => traceDistance (P.rows K c x) fun α j => P_red.rows K_red c x α (ι j)) := by
  obtain ⟨K_red, P_red, ι, h, hnd⟩ := reduces_nonDegenerate ih _ P K id rfl (reduces_self hs E c)
  exact ⟨K_red, P_red, ι, h.smooth, hnd, h.draw, h.gauss⟩

end Red

end TensorEngine.Programs.OuterNG
