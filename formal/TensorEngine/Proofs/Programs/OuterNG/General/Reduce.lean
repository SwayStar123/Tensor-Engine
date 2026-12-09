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

private lemma gvarComb_apply {a k : ℕ} (coef : Fin a → ℝ) (R : Fin (k + k) → ℝ) :
    gvarComb coef R = ∑ b : Fin a, if h : (b : ℕ) < k then coef b * R (Fin.castAdd k ⟨b, h⟩) else 0 := by
  unfold gvarComb
  change LinearMap.evalAddMonoidHom R
    (∑ b : Fin a, if h : (b : ℕ) < k then
      coef b • (LinearMap.proj (Fin.castAdd k ⟨b, h⟩) : (Fin (k + k) → ℝ) →ₗ[ℝ] ℝ) else 0) = _
  rw [map_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases h : (b : ℕ) < k
  · simp only [dif_pos h, LinearMap.evalAddMonoidHom_apply, LinearMap.smul_apply, LinearMap.proj_apply, smul_eq_mul]
  · simp only [dif_neg h, LinearMap.evalAddMonoidHom_apply, LinearMap.zero_apply]

private lemma substRow_apply {k : ℕ} (a : ℕ) (coef : Fin a → ℝ) (R : Fin (k + k) → ℝ) (j : Fin (k + k)) :
    substRow a coef R j = if (j : ℕ) = a ∧ a < k then gvarComb coef R else R j := by
  unfold substRow
  rw [LinearMap.pi_apply]
  split_ifs
  · rfl
  · rfl

/-- `gvarComb` is bounded by `Σ_b |coef_b|` in the sup norm. -/
lemma abs_gvarComb_le {a k : ℕ} (coef : Fin a → ℝ) (R : Fin (k + k) → ℝ) :
    |gvarComb coef R| ≤ (∑ b, |coef b|) * ‖R‖ := by
  rw [gvarComb_apply, Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun b _ => ?_)
  by_cases h : (b : ℕ) < k
  · rw [dif_pos h, abs_mul]
    have hR : |R (Fin.castAdd k ⟨b, h⟩)| ≤ ‖R‖ := by
      rw [← Real.norm_eq_abs]
      exact norm_le_pi_norm R (Fin.castAdd k ⟨b, h⟩)
    exact mul_le_mul_of_nonneg_left hR (abs_nonneg _)
  · rw [dif_neg h, abs_zero]
    exact mul_nonneg (abs_nonneg _) (norm_nonneg _)

/-- `substRow` stretches the sup norm by at most `1 + Σ_b |coef_b|`. -/
lemma norm_substRow_le {k : ℕ} (a : ℕ) (coef : Fin a → ℝ) (R : Fin (k + k) → ℝ) :
    ‖substRow a coef R‖ ≤ (1 + ∑ b, |coef b|) * ‖R‖ := by
  have hS : 0 ≤ ∑ b : Fin a, |coef b| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (by linarith) (norm_nonneg R))).2 fun j => ?_
  rw [substRow_apply]
  by_cases hj : (j : ℕ) = a ∧ a < k
  · rw [if_pos hj, Real.norm_eq_abs]
    calc |gvarComb coef R| ≤ (∑ b, |coef b|) * ‖R‖ := abs_gvarComb_le coef R
      _ ≤ (1 + ∑ b, |coef b|) * ‖R‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg R)
  · rw [if_neg hj]
    calc ‖R j‖ ≤ ‖R‖ := norm_le_pi_norm R j
      _ = 1 * ‖R‖ := (one_mul _).symm
      _ ≤ (1 + ∑ b, |coef b|) * ‖R‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg R)

/-- `substArgs` stretches the product norm by at most `1 + Σ_b |coef_b|`. -/
lemma norm_substArgs_le {k r : ℕ} (a : ℕ) (coef : Fin a → ℝ) (z : (Fin d → ℝ) × Slots k r) :
    ‖substArgs a coef z‖ ≤ (1 + ∑ b, |coef b|) * ‖z‖ := by
  have hS : 0 ≤ ∑ b : Fin a, |coef b| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hM : 0 ≤ 1 + ∑ b : Fin a, |coef b| := by linarith
  refine norm_prod_le_iff.2 ⟨?_, norm_prod_le_iff.2
    ⟨?_, (pi_norm_le_iff_of_nonneg (mul_nonneg hM (norm_nonneg z))).2 fun l => ?_⟩⟩
  · change ‖z.1‖ ≤ (1 + ∑ b, |coef b|) * ‖z‖
    calc ‖z.1‖ ≤ ‖z‖ := norm_fst_le z
      _ = 1 * ‖z‖ := (one_mul _).symm
      _ ≤ (1 + ∑ b, |coef b|) * ‖z‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg z)
  · change ‖substRow a coef z.2.1‖ ≤ (1 + ∑ b, |coef b|) * ‖z‖
    exact (norm_substRow_le a coef z.2.1).trans
      (mul_le_mul_of_nonneg_left ((norm_fst_le z.2).trans (norm_snd_le z)) hM)
  · change ‖substRow a coef (z.2.2 l)‖ ≤ (1 + ∑ b, |coef b|) * ‖z‖
    exact (norm_substRow_le a coef (z.2.2 l)).trans
      (mul_le_mul_of_nonneg_left (((norm_le_pi_norm z.2.2 l).trans (norm_snd_le z.2)).trans (norm_snd_le z)) hM)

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
  classical
  unfold NonDegenerateKets at h
  push_neg at h
  obtain ⟨w, t, u, hsupp, hket, hu⟩ := h
  have hex : ∃ k : Fin L, u k ≠ 0 := by
    by_contra hall
    push_neg at hall
    exact hu (funext hall)
  let s : Finset (Fin L) := Finset.univ.filter fun k => u k ≠ 0
  have hs : s.Nonempty := by
    obtain ⟨k, hk⟩ := hex
    exact ⟨k, Finset.mem_filter.2 ⟨Finset.mem_univ k, hk⟩⟩
  obtain ⟨a, ha_mem, ha_eq⟩ := Finset.exists_mem_eq_sup' hs id
  have ha : u a ≠ 0 := (Finset.mem_filter.1 ha_mem).2
  refine ⟨fun k => (u a)⁻¹ * u k, a, ⟨?_, ?_, ?_, ?_⟩⟩
  · exact inv_mul_cancel₀ ha
  · intro k hk
    have hnot : k ∉ s := fun hmem => by
      have hle : k ≤ a := by
        have hsup : k ≤ s.sup' ⟨k, hmem⟩ id := Finset.le_sup' id hmem
        exact hsup.trans_eq ha_eq
      exact hk.not_ge hle
    have huk : u k = 0 := by
      by_contra hne
      exact hnot (Finset.mem_filter.2 ⟨Finset.mem_univ k, hne⟩)
    simp only [huk, mul_zero]
  · refine ⟨w, t, fun k hk => hsupp k fun huk => hk ?_⟩
    simp only [huk, mul_zero]
  · have heq (ξ : Fin L → ℝ) :
        (∑ k : Fin L, ((u a)⁻¹ * u k) * Q.encoded.ketIn c ξ k) ^ 2 =
          (u a)⁻¹ ^ 2 * (∑ k : Fin L, u k * Q.encoded.ketIn c ξ k) ^ 2 := by
      have hmul : ∑ k : Fin L, ((u a)⁻¹ * u k) * Q.encoded.ketIn c ξ k =
          (u a)⁻¹ * ∑ k : Fin L, u k * Q.encoded.ketIn c ξ k := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        ring
      rw [hmul, mul_pow]
    dsimp only
    simp_rw [heq]
    rw [integral_const_mul, hket, mul_zero]

/-- Flattened encoded kernel of a single line. -/
private def lineFlatKernel {k : ℕ} (ℓ : Line M V d k)
    (x : Fin (Fintype.card (KernelIndex d k ℓ.order)) → ℝ) : ℝ :=
  stepKernel ℓ.step (ℓ.kernel (unflatten (d := d) (k := k) (r := ℓ.order) x).1)
    (unflatten (d := d) (k := k) (r := ℓ.order) x).2.1 (unflatten (d := d) (k := k) (r := ℓ.order) x).2.2

/-- One coordinate of the flat linear map implementing `substArgs` on `KernelIndex d k r`. -/
private def substFlatCoord (d k r : ℕ) {a : ℕ} (coef : Fin a → ℝ)
    (idx : Fin (Fintype.card (KernelIndex d k r))) :
    (Fin (Fintype.card (KernelIndex d k r)) → ℝ) →L[ℝ] ℝ :=
  Sum.elim (fun _ : Fin d => ContinuousLinearMap.proj idx)
    (fun p : Option (Fin r) × Fin (k + k) =>
      if (p.2 : ℕ) = a ∧ a < k then
        ∑ b : Fin a, if h : (b : ℕ) < k then
          coef b • (ContinuousLinearMap.proj
            (Fintype.equivFin (KernelIndex d k r) (.inr (p.1, Fin.castAdd k ⟨b, h⟩))) :
            (Fin (Fintype.card (KernelIndex d k r)) → ℝ) →L[ℝ] ℝ)
        else 0
      else ContinuousLinearMap.proj idx)
    ((Fintype.equivFin (KernelIndex d k r)).symm idx)

/-- Flat continuous linear map on `Fin (card (KernelIndex d k r)) → ℝ` implementing `substArgs`. -/
private def substFlatLinear (d k r : ℕ) {a : ℕ} (coef : Fin a → ℝ) :
    (Fin (Fintype.card (KernelIndex d k r)) → ℝ) →L[ℝ] (Fin (Fintype.card (KernelIndex d k r)) → ℝ) :=
  ContinuousLinearMap.pi (substFlatCoord d k r coef)

private lemma substFlatLinear_apply_inl (d k r : ℕ) {a : ℕ} (coef : Fin a → ℝ)
    (x : Fin (Fintype.card (KernelIndex d k r)) → ℝ) (i : Fin d) :
    substFlatLinear d k r coef x (Fintype.equivFin (KernelIndex d k r) (.inl i)) =
      x (Fintype.equivFin (KernelIndex d k r) (.inl i)) := by
  simp only [substFlatLinear, ContinuousLinearMap.pi_apply, substFlatCoord, Equiv.symm_apply_apply, Sum.elim_inl]
  rfl

private lemma substFlatLinear_apply_inr (d k r : ℕ) {a : ℕ} (coef : Fin a → ℝ)
    (x : Fin (Fintype.card (KernelIndex d k r)) → ℝ) (slot : Option (Fin r)) (j : Fin (k + k)) :
    substFlatLinear d k r coef x (Fintype.equivFin (KernelIndex d k r) (.inr (slot, j))) =
      substRow a coef (fun j' => x (Fintype.equivFin (KernelIndex d k r) (.inr (slot, j')))) j := by
  simp only [substFlatLinear, ContinuousLinearMap.pi_apply, substFlatCoord, Equiv.symm_apply_apply, Sum.elim_inr,
    substRow_apply]
  by_cases hj : (j : ℕ) = a ∧ a < k
  · simp only [if_pos hj]
    rw [gvarComb_apply, _root_.sum_apply]
    refine Finset.sum_congr rfl fun b _ => ?_
    by_cases h : (b : ℕ) < k
    · simp only [dif_pos h, _root_.smul_apply, smul_eq_mul]
      rfl
    · simp only [dif_neg h, _root_.zero_apply]
  · simp only [if_neg hj]
    rfl

private lemma unflatten_substFlatLinear (d k r : ℕ) {a : ℕ} (coef : Fin a → ℝ)
    (x : Fin (Fintype.card (KernelIndex d k r)) → ℝ) :
    unflatten (d := d) (k := k) (r := r) (substFlatLinear d k r coef x) =
      ((unflatten (d := d) (k := k) (r := r) x).1,
        (substRow a coef (unflatten (d := d) (k := k) (r := r) x).2.1,
          fun t => substRow a coef ((unflatten (d := d) (k := k) (r := r) x).2.2 t))) := by
  refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun j => ?_) (funext fun t => funext fun j => ?_))
  · exact substFlatLinear_apply_inl d k r coef x i
  · exact substFlatLinear_apply_inr d k r coef x none j
  · exact substFlatLinear_apply_inr d k r coef x (some t) j

private lemma polySmooth_combLine {k a : ℕ} (coef : Fin a → ℝ) :
    Univ.PolySmooth (lineFlatKernel (combLine (M := M) (V := V) (d := d) k coef)) := by
  have heq : lineFlatKernel (combLine (M := M) (V := V) (d := d) k coef) =
      fun x : Fin (Fintype.card (KernelIndex d k 0)) → ℝ =>
        ∑ b : Fin a, if h : (b : ℕ) < k then
          coef b * x (Fintype.equivFin (KernelIndex d k 0) (.inr (none, Fin.castAdd k ⟨b, h⟩)))
        else 0 := by
    funext x
    simp only [lineFlatKernel, combLine, stepKernel, gvarComb_apply, unflatten]
  rw [heq]
  refine Univ.PolySmooth.sum Finset.univ fun b _ => ?_
  by_cases h : (b : ℕ) < k
  · simp only [dif_pos h]
    exact (Univ.polySmooth_const (coef b)).mul
      (Univ.polySmooth_coord (Fintype.equivFin (KernelIndex d k 0) (.inr (none, Fin.castAdd k ⟨b, h⟩))))
  · simp only [dif_neg h]
    exact Univ.polySmooth_const 0

private lemma polySmooth_substLine {k a : ℕ} (coef : Fin a → ℝ) (ℓ : Line M V d k)
    (hℓ : Univ.PolySmooth (lineFlatKernel ℓ)) :
    Univ.PolySmooth (lineFlatKernel (substLine a coef ℓ)) := by
  have heq : lineFlatKernel (substLine a coef ℓ) =
      fun x => lineFlatKernel ℓ (substFlatLinear d k ℓ.order coef x) := by
    funext x
    have hu := unflatten_substFlatLinear d k ℓ.order coef x
    dsimp only [lineFlatKernel, substLine]
    rw [hu]
    cases ℓ.step with
    | register => rfl
    | matMul _ _ _ => rfl
    | input _ => rfl
  rw [heq]
  exact Blocks.polySmooth_comp_linear hℓ (substFlatLinear d k ℓ.order coef)

/-- Reducing a MatMul line keeps the prefix polynomially smooth (`Blocks.polySmooth_comp_linear`). -/
lemma reduceAt_smooth {Q : PrimitiveProgram M V d} {L a : ℕ} {coef : Fin a → ℝ}
    (hs : SmoothPrefix Q.encoded L) (haL : a < L) (hmat : stepIsMatMul (Q.step a) = true) :
    SmoothPrefix (reduceAt Q L a coef).encoded (L + 1) := by
  intro k hk
  change Univ.PolySmooth (lineFlatKernel
    (if k = a then registerLine (Q.line k) else if k = L then combLine k coef else substLine a coef (Q.line k)))
  by_cases hka : k = a
  · rw [if_pos hka]
    subst k
    cases hstep : Q.step a with
    | register =>
      rw [hstep] at hmat
      simp [stepIsMatMul] at hmat
    | input _ =>
      rw [hstep] at hmat
      simp [stepIsMatMul] at hmat
    | matMul w t s =>
      have heq : lineFlatKernel (registerLine (Q.line a)) = lineFlatKernel (Q.line a) := by
        funext x
        simp only [lineFlatKernel, registerLine, PrimitiveProgram.line, hstep, stepKernel]
      rw [heq]
      exact hs a haL
  · rw [if_neg hka]
    by_cases hkL : k = L
    · rw [if_pos hkL]
      exact polySmooth_combLine coef
    · rw [if_neg hkL]
      exact polySmooth_substLine coef (Q.line k) (hs k (by omega))

/-- The MatMul lines of the reduced prefix are MatMul lines of `(Q, L)`. -/
lemma reduceAt_matMul {Q : PrimitiveProgram M V d} {L a : ℕ} {coef : Fin a → ℝ} {k : ℕ} (hk : k < L + 1)
    (hmat : stepIsMatMul ((reduceAt Q L a coef).step k) = true) : k < L ∧ stepIsMatMul (Q.step k) = true := by
  change stepIsMatMul
    (if k = a then registerLine (Q.line k) else if k = L then combLine k coef else substLine a coef (Q.line k)).step =
    true at hmat
  by_cases hka : k = a
  · rw [if_pos hka] at hmat
    simp [registerLine, stepIsMatMul] at hmat
  · rw [if_neg hka] at hmat
    by_cases hkL : k = L
    · rw [if_pos hkL] at hmat
      simp [combLine, stepIsMatMul] at hmat
    · rw [if_neg hkL] at hmat
      exact ⟨by omega, hmat⟩

/-- Reducing a MatMul line strictly lowers the MatMul count. -/
lemma matMulCount_reduceAt_lt {Q : PrimitiveProgram M V d} {L a : ℕ} {coef : Fin a → ℝ} (haL : a < L)
    (hmat : stepIsMatMul (Q.step a) = true) : matMulCount (reduceAt Q L a coef) (L + 1) < matMulCount Q L := by
  unfold matMulCount
  refine Finset.card_lt_card (Finset.ssubset_iff_exists_subset_erase.2
    ⟨a, Finset.mem_filter.2 ⟨Finset.mem_range.2 haL, hmat⟩, fun k hk => ?_⟩)
  obtain ⟨hk_range, hk_mat⟩ := Finset.mem_filter.1 hk
  have hkL1 : k < L + 1 := Finset.mem_range.1 hk_range
  obtain ⟨hkL, hQmat⟩ := reduceAt_matMul hkL1 hk_mat
  refine Finset.mem_erase.2 ⟨?_, Finset.mem_filter.2 ⟨Finset.mem_range.2 hkL, hQmat⟩⟩
  intro hka
  subst k
  change stepIsMatMul
    (if a = a then registerLine (Q.line a) else if a = L then combLine a coef else substLine a coef (Q.line a)).step =
    true at hk_mat
  rw [if_pos rfl] at hk_mat
  simp [registerLine, stepIsMatMul] at hk_mat

/-- Splitting a `Fin L` sum vanishing above `a` into its `a` term and the terms strictly below `a`. -/
private lemma sum_fin_eq_add_sum_lt {L : ℕ} {a : Fin L} (f : Fin L → ℝ)
    (htop : ∀ k : Fin L, a < k → f k = 0) :
    ∑ k : Fin L, f k = f a + ∑ b : Fin a, f (Fin.castLT b (b.isLt.trans a.isLt)) := by
  have hL : ((a : ℕ) + 1) + (L - ((a : ℕ) + 1)) = L := Nat.add_sub_of_le a.isLt
  rw [← Fin.sum_congr' f hL, Fin.sum_trunc]
  · rw [Fin.sum_univ_castSucc, add_comm]
    congr 1
    · congr 1
      exact Fin.ext rfl
    · refine Finset.sum_congr rfl fun b _ => ?_
      congr 1
      exact Fin.ext rfl
  · intro j
    refine htop _ ?_
    change (a : ℕ) < ((a : ℕ) + 1) + (j : ℕ)
    omega

/-- A strict upper bound on `tensorWasserstein q` at positive width yields a coupling of the two row laws with
    `L^q` trace-distance cost strictly below the same bound. -/
private lemma exists_rowsCoupling_lt {n k : ℕ} (hn : 0 < n) {q : ℝ} (hq : 0 < q)
    {μ ν : Measure (Rows n k)} {b : ℝ≥0∞} (h : tensorWasserstein q μ ν < b) :
    ∃ Γ : Measure (Rows n k × Rows n k), Γ.map Prod.fst = μ ∧ Γ.map Prod.snd = ν ∧
      eLpNorm (fun v => traceDistance v.1 v.2) (ENNReal.ofReal q) Γ < b := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hsqrt : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 hn').ne'
  have hflat : Measurable (scaledFlat (n := n) (k := k)) :=
    measurable_pi_iff.2 fun j => ((measurable_pi_apply _).comp (measurable_pi_apply _)).div_const _
  let unscale : (Fin (n * k) → ℝ) → Rows n k := fun v α c => Real.sqrt n * v (finProdFinEquiv (α, c))
  have hunscale : Measurable unscale :=
    measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun c =>
      measurable_const.mul (measurable_pi_apply (finProdFinEquiv (α, c)))
  have hleft : unscale ∘ scaledFlat = id := by
    funext A α c
    simp only [Function.comp_apply, id_eq, unscale, scaledFlat, Equiv.symm_apply_apply]
    rw [div_eq_mul_inv, mul_left_comm, mul_inv_cancel₀ hsqrt, mul_one]
  have hright : scaledFlat ∘ unscale = id := by
    funext v j
    simp only [Function.comp_apply, id_eq, scaledFlat, unscale, Prod.mk.eta, Equiv.apply_symm_apply]
    rw [div_eq_mul_inv, mul_comm (Real.sqrt n), mul_assoc, mul_inv_cancel₀ hsqrt, mul_one]
  unfold tensorWasserstein wasserstein at h
  rw [iInf_lt_iff] at h
  obtain ⟨γ, h⟩ := h
  rw [iInf_lt_iff] at h
  obtain ⟨h₁, h⟩ := h
  rw [iInf_lt_iff] at h
  obtain ⟨h₂, hcost⟩ := h
  let Γ : Measure (Rows n k × Rows n k) := γ.map (Prod.map unscale unscale)
  have hU : Measurable (Prod.map unscale unscale) := hunscale.prodMap hunscale
  have hΓ₁ : Γ.map Prod.fst = μ := by
    dsimp only [Γ]
    rw [Measure.map_map measurable_fst hU,
      show Prod.fst ∘ Prod.map unscale unscale = unscale ∘ Prod.fst from rfl,
      ← Measure.map_map hunscale measurable_fst]
    change γ.fst.map unscale = μ
    rw [h₁, Measure.map_map hunscale hflat, hleft, Measure.map_id]
  have hΓ₂ : Γ.map Prod.snd = ν := by
    dsimp only [Γ]
    rw [Measure.map_map measurable_snd hU,
      show Prod.snd ∘ Prod.map unscale unscale = unscale ∘ Prod.snd from rfl,
      ← Measure.map_map hunscale measurable_snd]
    change γ.snd.map unscale = ν
    rw [h₂, Measure.map_map hunscale hflat, hleft, Measure.map_id]
  have hnorm : eLpNorm (fun v : Rows n k × Rows n k => traceDistance v.1 v.2) (ENNReal.ofReal q) Γ =
      (∫⁻ z, rowDistance z.1 z.2 ^ q ∂γ) ^ (1 / q) := by
    rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (ENNReal.ofReal_pos.2 hq).ne' ENNReal.ofReal_ne_top
      measurable_traceDistance.aestronglyMeasurable, ENNReal.toReal_ofReal hq.le]
    dsimp only [Γ]
    rw [lintegral_map (measurable_traceDistance.enorm.pow_const q) hU]
    congr 1
    refine lintegral_congr fun z => ?_
    rw [Prod.map_fst, Prod.map_snd, Real.enorm_eq_ofReal_abs,
      abs_of_nonneg (show 0 ≤ traceDistance (unscale z.1) (unscale z.2) from Real.sqrt_nonneg _),
      ← rowDistance_scaledFlat (unscale z.1) (unscale z.2)]
    have h1 : scaledFlat (unscale z.1) = z.1 := congrFun hright z.1
    have h2 : scaledFlat (unscale z.2) = z.2 := congrFun hright z.2
    rw [h1, h2]
  exact ⟨Γ, hΓ₁, hΓ₂, hnorm.trans_lt hcost⟩

/-- An `Õ(n^(-1/2))` `Tendsto` rate implies the eventual strict power bound `f n < n^(-1/2 + δ)`. -/
private lemma eventually_lt_of_tendsto_rpow {f : ℕ → ℝ≥0∞} {δ : ℝ}
    (h : Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - δ) * f n) atTop (𝓝 0)) :
    ∀ᶠ n in atTop, f n < ENNReal.ofReal ((n : ℝ) ^ (-(1 / 2 : ℝ) + δ)) := by
  filter_upwards [h.eventually (gt_mem_nhds zero_lt_one), eventually_ge_atTop 1] with n hn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  rw [natCast_rpow hn₁] at hn
  have hpos : 0 < (n : ℝ) ^ ((1 / 2 : ℝ) - δ) := Real.rpow_pos_of_pos hn₀ _
  rw [show -(1 / 2 : ℝ) + δ = -((1 / 2 : ℝ) - δ) by ring, Real.rpow_neg hn₀.le,
    ENNReal.ofReal_inv_of_pos hpos]
  refine lt_of_not_ge fun hge => hn.not_ge ?_
  calc (1 : ℝ≥0∞) = ENNReal.ofReal ((n : ℝ) ^ ((1 / 2 : ℝ) - δ)) *
        (ENNReal.ofReal ((n : ℝ) ^ ((1 / 2 : ℝ) - δ)))⁻¹ :=
        (ENNReal.mul_inv_cancel (ENNReal.ofReal_pos.2 hpos).ne' ENNReal.ofReal_ne_top).symm
    _ ≤ ENNReal.ofReal ((n : ℝ) ^ ((1 / 2 : ℝ) - δ)) * f n := mul_le_mul' le_rfl hge

/-- A line's register is a continuous function of the earlier rows. -/
private lemma continuous_line_reg' {k : ℕ} (ℓ : Line M V d k) (c : Fin d → ℝ) (n : ℕ) (α : Fin n) :
    Continuous fun X : Rows n (k + k) => ℓ.reg c X α := by
  obtain ⟨L, p₀, hpl⟩ := ℓ.regular
  refine (continuous_finsetSum _ fun β _ => ?_).div_const _
  cases ℓ.step with
  | input _ => exact continuous_const
  | register =>
    exact hpl.continuous.comp (continuous_const.prodMk ((continuous_apply α).prodMk
      (continuous_pi fun l => continuous_apply (β l))))
  | matMul _ _ _ =>
    exact hpl.continuous.comp (continuous_const.prodMk ((continuous_apply α).prodMk
      (continuous_pi fun l => continuous_apply (β l))))

/-- Gaussian draws: rows are `Õ(n^(-1/2))` from iid ket rows (`rows_wasserstein`), on which the combination
    vanishes a.s. (`DegenerateAt.ket`), so the combination's root mean square is `Õ(n^(-1/2))`. -/
lemma ketComb_gaussian_otilde {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ} {u : Fin L → ℝ} {a : Fin L}
    (hu : DegenerateAt Q L c u a) :
    OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
      fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  -- Linear functional on a single row extracting the degenerate combination.
  let combRow (v : Fin (L + L) → ℝ) : ℝ := ∑ k : Fin L, u k * Q.encoded.scale k * v (Fin.natAdd L k)
  let Cu : ℝ := ∑ k : Fin L, |u k * Q.encoded.scale k|
  have hCu : 0 ≤ Cu := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hcomb_cont : Continuous combRow :=
    continuous_finsetSum _ fun k _ => continuous_const.mul (continuous_apply (Fin.natAdd L k))
  have hcomb_sub (v w : Fin (L + L) → ℝ) : combRow v - combRow w = combRow (v - w) := by
    simp only [combRow, ← Finset.sum_sub_distrib, Pi.sub_apply]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  have hcomb_abs (v : Fin (L + L) → ℝ) : |combRow v| ≤ Cu * ‖v‖ := by
    dsimp only [combRow, Cu]
    rw [Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
    rw [abs_mul]
    have hv : |v (Fin.natAdd L k)| ≤ ‖v‖ := by
      rw [← Real.norm_eq_abs]
      exact norm_le_pi_norm v (Fin.natAdd L k)
    exact mul_le_mul_of_nonneg_left hv (abs_nonneg _)
  -- On `stdPi L`, the squared combination is integrable and integrates to 0, hence vanishes a.e.
  have hΦ : Outer.CoordPL (Q.encoded.ketRow c L L) := (Outer.frRows_good (kernPL_at Q.encoded c) le_rfl).1
  have hket_eq (ξ : Fin L → ℝ) :
      combRow (Q.encoded.ketRow c L L ξ) = ∑ k : Fin L, u k * Q.encoded.ketIn c ξ k := by
    dsimp only [combRow, ScalarProgram.ketIn]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  have hsq_int : Integrable (fun ξ => combRow (Q.encoded.ketRow c L L ξ) ^ 2) (stdPi L) := by
    have hcont : Continuous fun ξ => combRow (Q.encoded.ketRow c L L ξ) ^ 2 :=
      (hcomb_cont.comp hΦ.continuous).pow 2
    refine ((hΦ.integrable_pow 2).const_mul (Cu ^ 2)).mono' hcont.aestronglyMeasurable
      (Eventually.of_forall fun ξ => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), ← sq_abs]
    calc |combRow (Q.encoded.ketRow c L L ξ)| ^ 2
        ≤ (Cu * ‖Q.encoded.ketRow c L L ξ‖) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hcomb_abs _) 2
      _ = Cu ^ 2 * ‖Q.encoded.ketRow c L L ξ‖ ^ 2 := mul_pow _ _ _
      _ ≤ Cu ^ 2 * (1 + ‖Q.encoded.ketRow c L L ξ‖) ^ 2 := by
          refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
          exact pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) 2
  have hsq_zero : ∫ ξ, combRow (Q.encoded.ketRow c L L ξ) ^ 2 ∂stdPi L = 0 := by
    simp_rw [hket_eq]
    exact hu.ket
  have hae_std : ∀ᵐ ξ ∂stdPi L, combRow (Q.encoded.ketRow c L L ξ) = 0 := by
    have hsq_ae : (fun ξ => combRow (Q.encoded.ketRow c L L ξ) ^ 2) =ᵐ[stdPi L] 0 :=
      (integral_eq_zero_iff_of_nonneg (fun ξ => sq_nonneg _) hsq_int).1 hsq_zero
    filter_upwards [hsq_ae] with ξ hξ
    have hmul : combRow (Q.encoded.ketRow c L L ξ) * combRow (Q.encoded.ketRow c L L ξ) = 0 := by
      rw [← pow_two]
      exact hξ
    exact eq_zero_of_mul_self_eq_zero hmul
  have hae_ket : ∀ᵐ v ∂ketLaw Q.encoded c L, combRow v = 0 := by
    rw [ketLaw, ae_map_iff hΦ.continuous.aemeasurable (measurableSet_eq_fun hcomb_cont.measurable measurable_const)]
    exact hae_std
  haveI : IsProbabilityMeasure (ketLaw Q.encoded c L) :=
    (Measure.isProbabilityMeasure_map_iff hΦ.continuous.aemeasurable).2 inferInstance
  have hae_pi (n : ℕ) : ∀ᵐ B ∂(Measure.pi fun _ : Fin n => ketLaw Q.encoded c L), ∀ α : Fin n, combRow (B α) = 0 := by
    rw [ae_all_iff]
    intro α
    have hmp := measurePreserving_eval (fun _ : Fin n => ketLaw Q.encoded c L) α
    have hae_map : ∀ᵐ v ∂((Measure.pi fun _ : Fin n => ketLaw Q.encoded c L).map (Function.eval α)), combRow v = 0 := by
      rw [hmp.map_eq]
      exact hae_ket
    exact ae_of_ae_map hmp.measurable.aemeasurable hae_map
  -- Apply `rows_wasserstein` on `Measure.infinitePi` carrying `primitiveLaw M V n` at every width `n`.
  intro q hq ε hε
  have hG (n : ℕ) := measurePreserving_eval_infinitePi (fun m => primitiveLaw M V m) n
  have hW := rows_wasserstein Q L (id : Fin (L + L) → Fin (L + L))
    (X := fun n (x : ∀ m, PrimitiveDraw M V m) => x n) (θ := fun _ _ => c) (c₀ := c) hG (fun _ => aemeasurable_const)
    (lpRootRate_iff.2 (by simpa only [sub_self, norm_zero] using OTilde.zero)) q hq ε hε
  beta_reduce at hW
  have hmap1 (n : ℕ) : ((Measure.infinitePi fun m => primitiveLaw M V m).map
      fun ω α j => Q.rows L c (ω n) α (id j)) = (primitiveLaw M V n).map (Q.rows L c) := by
    rw [← (hG n).map_eq, Measure.map_map (measurable_rows Q L c n) (hG n).measurable]
    rfl
  have hmap2 (n : ℕ) : (Measure.pi fun _ : Fin n => (ketLaw Q.encoded c L).map fun u j => u (id j)) =
      Measure.pi fun _ : Fin n => ketLaw Q.encoded c L := by
    have hid : (fun (v : Fin (L + L) → ℝ) j => v (id j)) = id := rfl
    simp only [hid, Measure.map_id]
  simp_rw [hmap1, hmap2] at hW
  refine ⟨Cu, ?_⟩
  filter_upwards [eventually_lt_of_tendsto_rpow hW, eventually_ge_atTop 1] with n hWn hn₁
  obtain ⟨Γ, hΓ₁, hΓ₂, hΓcost⟩ := exists_rowsCoupling_lt hn₁ (zero_lt_one.trans_le hq) hWn
  have hcont_g : Continuous fun A : Rows n (L + L) => Real.sqrt (Stab.ms (ketComb Q u A)) :=
    Real.continuous_sqrt.comp ((continuous_finsetSum _ fun α _ =>
      (hcomb_cont.comp (continuous_apply α)).pow 2).div_const _)
  have hae_Γ : ∀ᵐ v ∂Γ, ∀ α : Fin n, combRow (v.2 α) = 0 := by
    refine ae_of_ae_map (p := fun B : Rows n (L + L) => ∀ α : Fin n, combRow (B α) = 0) measurable_snd.aemeasurable ?_
    rw [hΓ₂]
    exact hae_pi n
  have hle_Γ : ∀ᵐ v ∂Γ, ‖Real.sqrt (Stab.ms (ketComb Q u v.1))‖ ≤ Cu * traceDistance v.1 v.2 := by
    filter_upwards [hae_Γ] with v hv
    rw [Real.norm_of_nonneg (Real.sqrt_nonneg _)]
    have hpt (α : Fin n) : |ketComb Q u v.1 α| ≤ 0 + Cu * ‖v.1 α - v.2 α‖ := by
      rw [zero_add]
      have hsub : ketComb Q u v.1 α = combRow (v.1 α - v.2 α) := by
        change combRow (v.1 α) = combRow (v.1 α - v.2 α)
        rw [← hcomb_sub, hv α, sub_zero]
      rw [hsub]
      exact hcomb_abs (v.1 α - v.2 α)
    have hms := sqrt_ms_le (v := ketComb Q u v.1) (u := fun α => ‖v.1 α - v.2 α‖)
      le_rfl hCu (fun _ => norm_nonneg _) hpt
    rw [zero_add] at hms
    exact hms.trans (mul_le_mul_of_nonneg_left (sqrt_ms_norm_le v.1 v.2) hCu)
  have hpush : eLpNorm (fun x : PrimitiveDraw M V n => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))))
      (ENNReal.ofReal q) (primitiveLaw M V n) =
      eLpNorm (fun v : Rows n (L + L) × Rows n (L + L) => Real.sqrt (Stab.ms (ketComb Q u v.1)))
        (ENNReal.ofReal q) Γ := by
    have h1 := eLpNorm_map_measure hcont_g.aestronglyMeasurable (measurable_rows Q L c n).aemeasurable
      (p := ENNReal.ofReal q) (μ := primitiveLaw M V n)
    have h2 := eLpNorm_map_measure hcont_g.aestronglyMeasurable measurable_fst.aemeasurable
      (p := ENNReal.ofReal q) (μ := Γ)
    rw [hΓ₁] at h2
    exact h1.symm.trans h2
  rw [hpush]
  calc eLpNorm (fun v : Rows n (L + L) × Rows n (L + L) => Real.sqrt (Stab.ms (ketComb Q u v.1)))
        (ENNReal.ofReal q) Γ
      ≤ eLpNorm (Cu • fun v : Rows n (L + L) × Rows n (L + L) => traceDistance v.1 v.2)
          (ENNReal.ofReal q) Γ :=
        eLpNorm_mono_ae_real (hcont_g.comp continuous_fst).aestronglyMeasurable
          (hle_Γ.mono fun v hv => by simpa only [Pi.smul_apply, smul_eq_mul] using hv)
    _ = ENNReal.ofReal Cu * eLpNorm (fun v => traceDistance v.1 v.2) (ENNReal.ofReal q) Γ := by
        rw [eLpNorm_const_smul, Real.enorm_of_nonneg hCu]
    _ ≤ ENNReal.ofReal Cu * ENNReal.ofReal ((n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) :=
        mul_le_mul' le_rfl hΓcost.le
    _ = ENNReal.ofReal (Cu * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) :=
        (ENNReal.ofReal_mul hCu).symm

/-- Setup 2.6.4 draws: the combination is a polynomially Lipschitz function of the rows at `a`
    (`abs_reg_sub_le`), so `FrozenG10` at `a`, Hölder and `smooth_maxRow` transfer the Gaussian rate. -/
lemma ketComb_otilde {E : EntryLaws M} {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ} {u : Fin L → ℝ}
    {a : Fin L} (hih : FrozenG10 E V d a) (hs : SmoothPrefix Q.encoded L) (hu : DegenerateAt Q L c u a)
    (hG : OTilde (fun n => primitiveLaw M V n) (-(1 / 2))
      fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x)))) :
    OTilde (fun n => drawLaw E V n) (-(1 / 2)) fun _ x => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  -- Express `ketComb` through the rows at stage `a`: `u` vanishes above `a`.
  let F {n : ℕ} (X : Rows n (a + a)) : Fin n → ℝ := fun α =>
    u a * Q.encoded.scale a * (Q.line a).reg c X α +
      ∑ b : Fin a, u (Fin.castLT b (b.isLt.trans a.isLt)) * Q.encoded.scale b * X α (Fin.natAdd a b)
  let g {n : ℕ} (X : Rows n (a + a)) : ℝ := Real.sqrt (Stab.ms (F X))
  have hF_eq {n : ℕ} (x : PrimitiveDraw M V n) : ketComb Q u (Q.rows L c x) = F (Q.rows a c x) := by
    funext α
    dsimp only [ketComb, F]
    rw [sum_fin_eq_add_sum_lt (a := a)
      (fun k : Fin L => u k * Q.encoded.scale k * Q.rows L c x α (Fin.natAdd L k))
      (fun k hk => by simp only [hu.top k hk, zero_mul])]
    congr 1
    · rw [rows_reg_slot Q c x a α]
    · refine Finset.sum_congr rfl fun b _ => ?_
      have hslot : (Fin.natAdd L (Fin.castLT b (b.isLt.trans a.isLt)) : Fin (L + L)) =
          mapSlot (Fin.castLE a.isLt.le) (Fin.natAdd a b) := by
        simp only [mapSlot, Fin.addCases_right]
        exact Fin.ext rfl
      rw [hslot, rows_mapSlot Q c x a.isLt.le α (Fin.natAdd a b)]
      rfl
  have hg_cont (n : ℕ) : Continuous (g (n := n)) := by
    refine Real.continuous_sqrt.comp ((continuous_finsetSum _ fun α _ => ?_).div_const _)
    refine ((continuous_const.mul (continuous_line_reg' (Q.line a) c n α)).add
      (continuous_finsetSum _ fun b _ => continuous_const.mul
        ((continuous_apply (Fin.natAdd a b)).comp (continuous_apply α)))).pow 2
  -- Polynomial Lipschitz bound for `g` in `traceDistance` via `abs_reg_sub_le`.
  obtain ⟨L_a, hLa, p_a, hreg_a⟩ := abs_reg_sub_le (Q.line a)
  let c_a : ℝ := |u a * Q.encoded.scale a|
  let c_lt : ℝ := ∑ b : Fin a, |u (Fin.castLT b (b.isLt.trans a.isLt)) * Q.encoded.scale b|
  have hca : 0 ≤ c_a := abs_nonneg _
  have hclt : 0 ≤ c_lt := Finset.sum_nonneg fun _ _ => abs_nonneg _
  let D : ℕ := p_a + 1
  let A_lip : ℝ := c_a * L_a * (2 : ℝ) ^ p_a * (1 + (Q.line a).order) + c_lt
  have hAlip : 0 ≤ A_lip := by
    dsimp only [A_lip]
    positivity
  have hg_lip {n : ℕ} (X X' : Rows n (a + a)) :
      g X ≤ g X' + A_lip * (|1 + ‖c‖ + ‖X‖ + ‖X'‖| ^ D * traceDistance X X') := by
    let b : ℝ := 1 + ‖c‖ + ‖X‖ + ‖X'‖
    have hb1 : 1 ≤ b := by
      dsimp only [b]
      linarith [norm_nonneg c, norm_nonneg X, norm_nonneg X']
    have hb0 : 0 ≤ b := zero_le_one.trans hb1
    have hbase : 1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖ ≤ 2 * b := by
      dsimp only [b]
      linarith [norm_nonneg c, norm_nonneg X, norm_nonneg X']
    let w : Fin n → ℝ := fun α => ‖X α - X' α‖
    have hw : Real.sqrt (Stab.ms w) ≤ traceDistance X X' := sqrt_ms_norm_le X X'
    have hmean : (∑ γ, w γ) / n ≤ traceDistance X X' := (mean_le_sqrt_ms w).trans hw
    set E_reg := L_a * (2 * b) ^ p_a
    have hE₀ : 0 ≤ E_reg := by
      dsimp only [E_reg]
      positivity
    have hR : Real.sqrt (Stab.ms fun α => (Q.line a).reg c X α - (Q.line a).reg c X' α) ≤
        E_reg * (1 + (Q.line a).order) * traceDistance X X' := by
      have hpt (α : Fin n) : |(Q.line a).reg c X α - (Q.line a).reg c X' α| ≤
          E_reg * ((Q.line a).order * ((∑ γ, w γ) / n)) + E_reg * w α := by
        refine (hreg_a c c X X' α).trans ?_
        rw [sub_self, norm_zero, zero_add]
        have hLle : L_a * (1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖X'‖) ^ p_a ≤ E_reg :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase p_a) hLa
        have hsum0 : 0 ≤ w α + (Q.line a).order * ((∑ γ, w γ) / n) := by
          have : 0 ≤ w α := norm_nonneg _
          have : 0 ≤ ∑ γ, w γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
          positivity
        calc _ ≤ E_reg * (w α + (Q.line a).order * ((∑ γ, w γ) / n)) := mul_le_mul_of_nonneg_right hLle hsum0
          _ = _ := by ring
      have hms := sqrt_ms_le (A := E_reg * ((Q.line a).order * ((∑ γ, w γ) / n))) (B := E_reg) (u := w)
        (by
          have : 0 ≤ ∑ γ, w γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
          positivity)
        hE₀ (fun _ => norm_nonneg _) hpt
      calc _ ≤ _ := hms
        _ ≤ E_reg * ((Q.line a).order * traceDistance X X') + E_reg * traceDistance X X' :=
          add_le_add (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hmean (Nat.cast_nonneg _)) hE₀)
            (mul_le_mul_of_nonneg_left hw hE₀)
        _ = _ := by ring
    have hS : Real.sqrt (Stab.ms fun α =>
        ∑ k : Fin a, u (Fin.castLT k (k.isLt.trans a.isLt)) * Q.encoded.scale k *
          (X α (Fin.natAdd a k) - X' α (Fin.natAdd a k))) ≤ c_lt * traceDistance X X' := by
      have hpt (α : Fin n) :
          |∑ k : Fin a, u (Fin.castLT k (k.isLt.trans a.isLt)) * Q.encoded.scale k *
            (X α (Fin.natAdd a k) - X' α (Fin.natAdd a k))| ≤ 0 + c_lt * w α := by
        rw [zero_add]
        dsimp only [c_lt, w]
        rw [Finset.sum_mul]
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => ?_)
        rw [abs_mul]
        have hk : |X α (Fin.natAdd a k) - X' α (Fin.natAdd a k)| ≤ ‖X α - X' α‖ := by
          rw [← Real.norm_eq_abs]
          exact norm_le_pi_norm (X α - X' α) (Fin.natAdd a k)
        exact mul_le_mul_of_nonneg_left hk (abs_nonneg _)
      have hms := sqrt_ms_le (A := 0) (B := c_lt) (u := w) le_rfl hclt (fun _ => norm_nonneg _) hpt
      rw [zero_add] at hms
      exact hms.trans (mul_le_mul_of_nonneg_left hw hclt)
    have hdiff : Real.sqrt (Stab.ms fun α => F X' α - F X α) ≤ A_lip * (|b| ^ D * traceDistance X X') := by
      have hneg : (fun α => F X' α - F X α) = fun α => -1 * (F X α - F X' α) := funext fun _ => by ring
      have hsplit : (fun α => F X α - F X' α) = fun α =>
          u a * Q.encoded.scale a * ((Q.line a).reg c X α - (Q.line a).reg c X' α) +
            ∑ k : Fin a, u (Fin.castLT k (k.isLt.trans a.isLt)) * Q.encoded.scale k *
              (X α (Fin.natAdd a k) - X' α (Fin.natAdd a k)) := by
        funext α
        dsimp only [F]
        rw [add_sub_add_comm, ← mul_sub, ← Finset.sum_sub_distrib]
        congr 1
        refine Finset.sum_congr rfl fun k _ => ?_
        ring
      have hbp : b ^ p_a ≤ |b| ^ D := by
        rw [abs_of_nonneg hb0]
        exact pow_le_pow_right₀ hb1 p_a.le_succ
      have h1bD : 1 ≤ |b| ^ D := by
        rw [abs_of_nonneg hb0]
        exact one_le_pow₀ hb1
      have hT0 : 0 ≤ traceDistance X X' := Real.sqrt_nonneg _
      have h1 : Real.sqrt (Stab.ms fun α => F X' α - F X α) = Real.sqrt (Stab.ms fun α => F X α - F X' α) := by
        change ResNet.nrm (fun α => F X' α - F X α) = ResNet.nrm (fun α => F X α - F X' α)
        rw [hneg, ResNet.nrm_smul, abs_neg, abs_one, one_mul]
      rw [h1, hsplit]
      calc Real.sqrt (Stab.ms fun α => u a * Q.encoded.scale a * ((Q.line a).reg c X α - (Q.line a).reg c X' α) +
              ∑ k : Fin a, u (Fin.castLT k (k.isLt.trans a.isLt)) * Q.encoded.scale k *
                (X α (Fin.natAdd a k) - X' α (Fin.natAdd a k)))
          ≤ Real.sqrt (Stab.ms fun α => u a * Q.encoded.scale a * ((Q.line a).reg c X α - (Q.line a).reg c X' α)) +
              Real.sqrt (Stab.ms fun α => ∑ k : Fin a, u (Fin.castLT k (k.isLt.trans a.isLt)) * Q.encoded.scale k *
                (X α (Fin.natAdd a k) - X' α (Fin.natAdd a k))) := ResNet.nrm_add_le _ _
        _ = c_a * Real.sqrt (Stab.ms fun α => (Q.line a).reg c X α - (Q.line a).reg c X' α) +
              Real.sqrt (Stab.ms fun α => ∑ k : Fin a, u (Fin.castLT k (k.isLt.trans a.isLt)) * Q.encoded.scale k *
                (X α (Fin.natAdd a k) - X' α (Fin.natAdd a k))) := by
            congr 1
            exact ResNet.nrm_smul _ _
        _ ≤ c_a * (E_reg * (1 + (Q.line a).order) * traceDistance X X') + c_lt * traceDistance X X' :=
            add_le_add (mul_le_mul_of_nonneg_left hR hca) hS
        _ = c_a * L_a * (2 : ℝ) ^ p_a * (1 + (Q.line a).order) * (b ^ p_a * traceDistance X X') +
              c_lt * (1 * traceDistance X X') := by
            dsimp only [E_reg]
            rw [mul_pow]
            ring
        _ ≤ c_a * L_a * (2 : ℝ) ^ p_a * (1 + (Q.line a).order) * (|b| ^ D * traceDistance X X') +
              c_lt * (|b| ^ D * traceDistance X X') := by
            refine add_le_add (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hbp hT0) (by positivity))
              (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h1bD hT0) hclt)
        _ = A_lip * (|b| ^ D * traceDistance X X') := by
            dsimp only [A_lip]
            ring
    exact (ResNet.nrm_le_add_sub (F X) (F X')).trans (add_le_add le_rfl hdiff)
  -- Transfer the Gaussian rate using `FrozenG10` at stage `a` (exponent `2q`), Hölder, and `smooth_maxRow`.
  have hsa : SmoothPrefix Q.encoded a := fun i hi => hs i (hi.trans a.isLt)
  have hlawG : (fun n => drawLaw (gaussianEntries M) V n) = fun n => primitiveLaw M V n :=
    funext fun n => drawLaw_gaussianEntries M V n
  have hmaxE : OTilde (fun n => drawLaw E V n) 0 fun _ x => ‖Q.rows a c x‖ :=
    smooth_maxRow hs E c a.isLt.le
  have hmaxG : OTilde (fun n => primitiveLaw M V n) 0 fun _ x => ‖Q.rows a c x‖ := by
    rw [← hlawG]
    exact smooth_maxRow hs (gaussianEntries M) c a.isLt.le
  intro q hq ε hε
  have h2q : ENNReal.ofReal (2 * q) = 2 * ENNReal.ofReal q := by
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  haveI : ENNReal.HolderTriple (2 * ENNReal.ofReal q) (2 * ENNReal.ofReal q) (ENNReal.ofReal q) := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  have hDpos : (0 : ℝ) < D := by exact_mod_cast (Nat.succ_pos p_a)
  have hD1 : (1 : ℝ) ≤ D := by exact_mod_cast (Nat.succ_pos p_a)
  let r : ℝ := 2 * q * D
  have hr1 : 1 ≤ r := by
    dsimp only [r]
    nlinarith
  have hW := hih Q hsa c (id : Fin (a + a) → Fin (a + a)) (by linarith : 1 ≤ 2 * q) (half_pos hε)
  obtain ⟨CG, hCG⟩ := hG q hq ε hε
  obtain ⟨CE, hCE⟩ := hmaxE r hr1 (ε / (2 * D)) (by positivity)
  obtain ⟨CMG, hCMG⟩ := hmaxG r hr1 (ε / (2 * D)) (by positivity)
  let CB : ℝ := (1 + ‖c‖ + max CE 0 + max CMG 0) ^ D
  have hCB0 : 0 ≤ CB := by
    dsimp only [CB]
    positivity
  refine ⟨max CG 0 + A_lip * CB, ?_⟩
  filter_upwards [eventually_lt_of_tendsto_rpow hW, hCG, hCE, hCMG, eventually_ge_atTop 1] with
      n hWn hCGn hCEn hCMGn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  have hn1R : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  obtain ⟨Γ, hΓ₁, hΓ₂, hΓcost⟩ := exists_rowsCoupling_lt hn₁ (by linarith : (0 : ℝ) < 2 * q) hWn
  change Γ.map Prod.fst = (drawLaw E V n).map (Q.rows a c) at hΓ₁
  change Γ.map Prod.snd = (primitiveLaw M V n).map (Q.rows a c) at hΓ₂
  haveI : IsProbabilityMeasure Γ :=
    (Measure.isProbabilityMeasure_map_iff measurable_fst.aemeasurable).1 (by
      rw [hΓ₁]
      exact (Measure.isProbabilityMeasure_map_iff (measurable_rows Q a c n).aemeasurable).2 inferInstance)
  rw [h2q] at hΓcost
  have hnorm1 : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => ‖v.1‖) (ENNReal.ofReal r) Γ ≤
      ENNReal.ofReal (max CE 0 * (n : ℝ) ^ (ε / (2 * D))) := by
    have h1 := eLpNorm_map_measure continuous_norm.aestronglyMeasurable measurable_fst.aemeasurable
      (p := ENNReal.ofReal r) (μ := Γ)
    have h2 := eLpNorm_map_measure continuous_norm.aestronglyMeasurable (measurable_rows Q a c n).aemeasurable
      (p := ENNReal.ofReal r) (μ := drawLaw E V n)
    rw [hΓ₁] at h1
    have heq : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => ‖v.1‖) (ENNReal.ofReal r) Γ =
        eLpNorm (fun x => ‖Q.rows a c x‖) (ENNReal.ofReal r) (drawLaw E V n) := h1.symm.trans h2
    rw [heq]
    rw [zero_add] at hCEn
    exact hCEn.trans (ENNReal.ofReal_le_ofReal
      (mul_le_mul_of_nonneg_right (le_max_left CE 0) (Real.rpow_nonneg hn₀.le _)))
  have hnorm2 : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => ‖v.2‖) (ENNReal.ofReal r) Γ ≤
      ENNReal.ofReal (max CMG 0 * (n : ℝ) ^ (ε / (2 * D))) := by
    have h1 := eLpNorm_map_measure continuous_norm.aestronglyMeasurable measurable_snd.aemeasurable
      (p := ENNReal.ofReal r) (μ := Γ)
    have h2 := eLpNorm_map_measure continuous_norm.aestronglyMeasurable (measurable_rows Q a c n).aemeasurable
      (p := ENNReal.ofReal r) (μ := primitiveLaw M V n)
    rw [hΓ₂] at h1
    have heq : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => ‖v.2‖) (ENNReal.ofReal r) Γ =
        eLpNorm (fun x => ‖Q.rows a c x‖) (ENNReal.ofReal r) (primitiveLaw M V n) := h1.symm.trans h2
    rw [heq]
    rw [zero_add] at hCMGn
    exact hCMGn.trans (ENNReal.ofReal_le_ofReal
      (mul_le_mul_of_nonneg_right (le_max_left CMG 0) (Real.rpow_nonneg hn₀.le _)))
  have hbase_m : AEStronglyMeasurable
      (fun v : Rows n (a + a) × Rows n (a + a) => 1 + ‖c‖ + ‖v.1‖ + ‖v.2‖) Γ :=
    (aestronglyMeasurable_const.add continuous_fst.norm.aestronglyMeasurable).add
      continuous_snd.norm.aestronglyMeasurable
  have hbase_r : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => 1 + ‖c‖ + ‖v.1‖ + ‖v.2‖)
      (ENNReal.ofReal r) Γ ≤
      ENNReal.ofReal ((1 + ‖c‖ + max CE 0 + max CMG 0) * (n : ℝ) ^ (ε / (2 * D))) := by
    have hconst : eLpNorm (fun _ : Rows n (a + a) × Rows n (a + a) => 1 + ‖c‖) (ENNReal.ofReal r) Γ ≤
        ENNReal.ofReal ((1 + ‖c‖) * (n : ℝ) ^ (ε / (2 * D))) := by
      rw [eLpNorm_const' _ (ENNReal.ofReal_pos.2 (zero_lt_one.trans_le hr1)).ne' ENNReal.ofReal_ne_top,
        measure_univ, ENNReal.one_rpow, mul_one, Real.enorm_of_nonneg (by positivity)]
      exact ENNReal.ofReal_le_ofReal (le_mul_of_one_le_right (by positivity) (Real.one_le_rpow hn1R (by positivity)))
    have hr_ge : 1 ≤ ENNReal.ofReal r := ENNReal.one_le_ofReal.2 hr1
    calc eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => 1 + ‖c‖ + ‖v.1‖ + ‖v.2‖) (ENNReal.ofReal r) Γ
        ≤ eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => 1 + ‖c‖ + ‖v.1‖) (ENNReal.ofReal r) Γ +
            eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => ‖v.2‖) (ENNReal.ofReal r) Γ :=
          eLpNorm_add_le hr_ge
      _ ≤ eLpNorm (fun _ : Rows n (a + a) × Rows n (a + a) => 1 + ‖c‖) (ENNReal.ofReal r) Γ +
            eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => ‖v.1‖) (ENNReal.ofReal r) Γ +
            eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => ‖v.2‖) (ENNReal.ofReal r) Γ :=
          add_le_add (eLpNorm_add_le hr_ge) le_rfl
      _ ≤ ENNReal.ofReal ((1 + ‖c‖) * (n : ℝ) ^ (ε / (2 * D))) +
            ENNReal.ofReal (max CE 0 * (n : ℝ) ^ (ε / (2 * D))) +
            ENNReal.ofReal (max CMG 0 * (n : ℝ) ^ (ε / (2 * D))) :=
          add_le_add (add_le_add hconst hnorm1) hnorm2
      _ = ENNReal.ofReal ((1 + ‖c‖ + max CE 0 + max CMG 0) * (n : ℝ) ^ (ε / (2 * D))) := by
          rw [← ENNReal.ofReal_add (by positivity) (by positivity),
            ← ENNReal.ofReal_add (by positivity) (by positivity)]
          congr 1
          ring
  have hBpow : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => |1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D)
      (2 * ENNReal.ofReal q) Γ ≤ ENNReal.ofReal (CB * (n : ℝ) ^ (ε / 2)) := by
    have hfun : (fun v : Rows n (a + a) × Rows n (a + a) => |1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D) =
        fun v => ‖1 + ‖c‖ + ‖v.1‖ + ‖v.2‖‖ ^ (D : ℝ) := by
      funext v
      rw [Real.rpow_natCast, Real.norm_eq_abs]
    rw [hfun, ← h2q, eLpNorm_norm_rpow _ hbase_m hDpos, ← ENNReal.ofReal_mul (by linarith), ENNReal.rpow_natCast]
    have hexp : ε / (2 * (D : ℝ)) * (D : ℝ) = ε / 2 := by
      rw [div_eq_mul_inv, mul_inv_rev]
      calc ε * ((D : ℝ)⁻¹ * 2⁻¹) * (D : ℝ) = ε * 2⁻¹ * ((D : ℝ)⁻¹ * (D : ℝ)) := by ring
        _ = ε * 2⁻¹ * 1 := by rw [inv_mul_cancel₀ hDpos.ne']
        _ = ε / 2 := by rw [mul_one, ← div_eq_mul_inv]
    calc eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => 1 + ‖c‖ + ‖v.1‖ + ‖v.2‖)
          (ENNReal.ofReal (2 * q * D)) Γ ^ D
        ≤ ENNReal.ofReal ((1 + ‖c‖ + max CE 0 + max CMG 0) * (n : ℝ) ^ (ε / (2 * D))) ^ D :=
          pow_le_pow_left₀ zero_le hbase_r D
      _ = ENNReal.ofReal (((1 + ‖c‖ + max CE 0 + max CMG 0) * (n : ℝ) ^ (ε / (2 * D))) ^ D) :=
          (ENNReal.ofReal_pow (by positivity)).symm
      _ = ENNReal.ofReal (CB * (n : ℝ) ^ (ε / 2)) := by
          dsimp only [CB]
          rw [mul_pow, ← Real.rpow_natCast ((n : ℝ) ^ (ε / (2 * D))), ← Real.rpow_mul hn₀.le, hexp]
  have hpushE : eLpNorm (fun x : PrimitiveDraw M V n => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))))
      (ENNReal.ofReal q) (drawLaw E V n) =
      eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => g v.1) (ENNReal.ofReal q) Γ := by
    have hfun : (fun x : PrimitiveDraw M V n => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x)))) =
        g ∘ Q.rows a c := funext fun x => by
      dsimp only [Function.comp_apply, g]
      rw [hF_eq x]
    rw [hfun]
    have h1 := eLpNorm_map_measure (hg_cont n).aestronglyMeasurable (measurable_rows Q a c n).aemeasurable
      (p := ENNReal.ofReal q) (μ := drawLaw E V n)
    have h2 := eLpNorm_map_measure (hg_cont n).aestronglyMeasurable measurable_fst.aemeasurable
      (p := ENNReal.ofReal q) (μ := Γ)
    rw [hΓ₁] at h2
    exact h1.symm.trans h2
  have hpushG : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => g v.2) (ENNReal.ofReal q) Γ =
      eLpNorm (fun x : PrimitiveDraw M V n => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))))
        (ENNReal.ofReal q) (primitiveLaw M V n) := by
    have hfun : (fun x : PrimitiveDraw M V n => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x)))) =
        g ∘ Q.rows a c := funext fun x => by
      dsimp only [Function.comp_apply, g]
      rw [hF_eq x]
    rw [hfun]
    have h1 := eLpNorm_map_measure (hg_cont n).aestronglyMeasurable measurable_snd.aemeasurable
      (p := ENNReal.ofReal q) (μ := Γ)
    have h2 := eLpNorm_map_measure (hg_cont n).aestronglyMeasurable (measurable_rows Q a c n).aemeasurable
      (p := ENNReal.ofReal q) (μ := primitiveLaw M V n)
    rw [hΓ₂] at h1
    exact h1.symm.trans h2
  have hBpowm : AEStronglyMeasurable
      (fun v : Rows n (a + a) × Rows n (a + a) => |1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D) Γ :=
    (continuous_abs.comp_aestronglyMeasurable hbase_m).pow D
  have hTm : AEStronglyMeasurable (fun v : Rows n (a + a) × Rows n (a + a) => traceDistance v.1 v.2) Γ :=
    measurable_traceDistance.aestronglyMeasurable
  have hholder : eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) =>
      A_lip * (|1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D * traceDistance v.1 v.2)) (ENNReal.ofReal q) Γ ≤
      ENNReal.ofReal (A_lip * CB * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) := by
    change eLpNorm (A_lip • fun v : Rows n (a + a) × Rows n (a + a) =>
      |1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D * traceDistance v.1 v.2) (ENNReal.ofReal q) Γ ≤ _
    rw [eLpNorm_const_smul, Real.enorm_of_nonneg hAlip]
    calc ENNReal.ofReal A_lip * eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) =>
            |1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D * traceDistance v.1 v.2) (ENNReal.ofReal q) Γ
        ≤ ENNReal.ofReal A_lip *
            (eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => |1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D)
              (2 * ENNReal.ofReal q) Γ *
            eLpNorm (fun v => traceDistance v.1 v.2) (2 * ENNReal.ofReal q) Γ) := by
          refine mul_le_mul' le_rfl ?_
          refine (eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * ENNReal.ofReal q) (q := 2 * ENNReal.ofReal q)
            (fun x y : ℝ => x * y) 1 continuous_mul hBpowm hTm
            (ae_of_all _ fun _ => by simp [norm_mul])).trans_eq ?_
          rw [ENNReal.coe_one, one_mul]
      _ ≤ ENNReal.ofReal A_lip *
            (ENNReal.ofReal (CB * (n : ℝ) ^ (ε / 2)) * ENNReal.ofReal ((n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 2))) :=
          mul_le_mul' le_rfl (mul_le_mul' hBpow hΓcost.le)
      _ = ENNReal.ofReal (A_lip * CB * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) := by
          rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul hAlip]
          congr 1
          have hexp : (n : ℝ) ^ (ε / 2) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 2) = (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
            rw [← Real.rpow_add hn₀]
            congr 1
            ring
          calc A_lip * (CB * (n : ℝ) ^ (ε / 2) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 2))
              = A_lip * CB * ((n : ℝ) ^ (ε / 2) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε / 2)) := by ring
            _ = A_lip * CB * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by rw [hexp]
  rw [hpushE]
  calc eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => g v.1) (ENNReal.ofReal q) Γ
      ≤ eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) =>
          g v.2 + A_lip * (|1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D * traceDistance v.1 v.2)) (ENNReal.ofReal q) Γ :=
        eLpNorm_mono_real ((hg_cont n).comp continuous_fst).aestronglyMeasurable fun v => by
          rw [Real.norm_of_nonneg (Real.sqrt_nonneg _)]
          exact hg_lip v.1 v.2
    _ ≤ eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) => g v.2) (ENNReal.ofReal q) Γ +
          eLpNorm (fun v : Rows n (a + a) × Rows n (a + a) =>
            A_lip * (|1 + ‖c‖ + ‖v.1‖ + ‖v.2‖| ^ D * traceDistance v.1 v.2)) (ENNReal.ofReal q) Γ :=
        eLpNorm_add_le (ENNReal.one_le_ofReal.2 hq)
    _ ≤ ENNReal.ofReal (max CG 0 * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) +
          ENNReal.ofReal (A_lip * CB * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) := by
        rw [hpushG]
        refine add_le_add ?_ hholder
        exact hCGn.trans (ENNReal.ofReal_le_ofReal
          (mul_le_mul_of_nonneg_right (le_max_left CG 0) (Real.rpow_nonneg hn₀.le _)))
    _ = ENNReal.ofReal ((max CG 0 + A_lip * CB) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) := by
        rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_mul]

private lemma line_ext {k : ℕ} {ℓ₁ ℓ₂ : Line M V d k} (hs : ℓ₁.step = ℓ₂.step)
    (ho : ℓ₁.order = ℓ₂.order) (hk : HEq ℓ₁.kernel ℓ₂.kernel) : ℓ₁ = ℓ₂ := by
  cases ℓ₁
  cases ℓ₂
  cases hs
  cases ho
  cases hk
  rfl

private lemma substRow_of_le {k a : ℕ} (hka : k ≤ a) (coef : Fin a → ℝ) (R : Fin (k + k) → ℝ) :
    substRow a coef R = R := by
  funext j
  rw [substRow_apply, if_neg]
  intro h
  omega

private lemma substLine_of_le {k a : ℕ} (hka : k ≤ a) (coef : Fin a → ℝ) (ℓ : Line M V d k) :
    substLine a coef ℓ = ℓ := by
  refine line_ext rfl rfl (heq_of_eq ?_)
  funext c R S
  simp only [substLine, substRow_of_le hka]

/-- Rows written to the slot of a G-var: the step value of that line. -/
private lemma rows_gvar_slot (P : PrimitiveProgram M V d) (c : Fin d → ℝ) {n K : ℕ}
    (x : PrimitiveDraw M V n) (j : Fin K) (α : Fin n) :
    P.rows K c x α (Fin.castAdd K j) = stepValue (P.step j) x ((P.line j).reg c (P.rows j c x)) α := by
  have hj : (j : ℕ) + 1 ≤ K := j.isLt
  have hslot : (Fin.castAdd K j : Fin (K + K)) = mapSlot (Fin.castLE hj) (Fin.castAdd (j + 1) (Fin.last j)) := by
    simp only [mapSlot, Fin.addCases_left]
    exact Fin.ext rfl
  rw [hslot, rows_mapSlot P c x hj, rows_succ, next_last_gvar]
  rfl

private lemma combLine_reg (k : ℕ) {a : ℕ} (coef : Fin a → ℝ) (c : Fin d → ℝ) {n : ℕ}
    (X : Rows n (k + k)) (α : Fin n) :
    (combLine (M := M) (V := V) (d := d) k coef).reg c X α = gvarComb coef (X α) := by
  simp only [Line.reg, combLine, stepKernel, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
    Fintype.card_fin, pow_zero, nsmul_eq_mul, Nat.cast_one, one_mul, div_one]

private lemma substLine_reg {k : ℕ} (a : ℕ) (coef : Fin a → ℝ) (ℓ : Line M V d k) (c : Fin d → ℝ) {n : ℕ}
    (X : Rows n (k + k)) :
    (substLine a coef ℓ).reg c X = ℓ.reg c (fun α => substRow a coef (X α)) := by
  funext α
  cases h : ℓ.step with
  | register => simp only [Line.reg, substLine, h, stepKernel]
  | matMul _ _ _ => simp only [Line.reg, substLine, h, stepKernel]
  | input _ => simp only [Line.reg, substLine, h, stepKernel]

private lemma gvarComb_next {a k : ℕ} (hak : a ≤ k) (coef : Fin a → ℝ) (ℓ : Line M V d k) (c : Fin d → ℝ)
    {n : ℕ} (x : PrimitiveDraw M V n) (X : Rows n (k + k)) (α : Fin n) :
    gvarComb coef (ℓ.next c x X α) = gvarComb coef (X α) := by
  rw [gvarComb_apply, gvarComb_apply]
  refine Finset.sum_congr rfl fun b _ => ?_
  have hbk : (b : ℕ) < k := b.isLt.trans_le hak
  have hbk1 : (b : ℕ) < k + 1 := hbk.trans k.lt_succ_self
  rw [dif_pos hbk1, dif_pos hbk]
  have hslot : (Fin.castAdd (k + 1) (⟨b, hbk1⟩ : Fin (k + 1)) : Fin ((k + 1) + (k + 1))) =
      mapSlot Fin.castSucc (Fin.castAdd k ⟨b, hbk⟩) := by
    simp only [mapSlot, Fin.addCases_left]
    exact Fin.ext rfl
  rw [hslot, next_mapSlot]

private lemma substRow_next_substLine {a k : ℕ} (hak : a < k) (coef : Fin a → ℝ) (ℓ : Line M V d k)
    (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) (X' : Rows n (k + k)) :
    (fun α => substRow a coef ((substLine a coef ℓ).next c x X' α)) =
      ℓ.next c x (fun β => substRow a coef (X' β)) := by
  funext α j
  rw [substRow_apply]
  have hreg : (substLine a coef ℓ).reg c X' = ℓ.reg c (fun β => substRow a coef (X' β)) :=
    substLine_reg a coef ℓ c X'
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · refine Fin.lastCases ?_ (fun j => ?_) j
    · have hne : ¬ ((Fin.castAdd (k + 1) (Fin.last k) : Fin ((k + 1) + (k + 1))) : ℕ) = a := by
        change ¬ (k = a)
        omega
      rw [if_neg fun h => hne h.1, next_last_gvar, next_last_gvar, hreg]
      rfl
    · have hslot : (Fin.castAdd (k + 1) j.castSucc : Fin ((k + 1) + (k + 1))) =
          mapSlot Fin.castSucc (Fin.castAdd k j) := by
        simp only [mapSlot, Fin.addCases_left]
        exact Fin.ext rfl
      rw [hslot, next_mapSlot, next_mapSlot, substRow_apply]
      by_cases hja : (j : ℕ) = a
      · have h1 : ((mapSlot Fin.castSucc (Fin.castAdd k j) : Fin ((k + 1) + (k + 1))) : ℕ) = a ∧ a < k + 1 := by
          simp only [mapSlot, Fin.addCases_left]
          change (j : ℕ) = a ∧ a < k + 1
          omega
        have h2 : ((Fin.castAdd k j : Fin (k + k)) : ℕ) = a ∧ a < k := by
          change (j : ℕ) = a ∧ a < k
          omega
        rw [if_pos h1, if_pos h2]
        exact gvarComb_next hak.le coef (substLine a coef ℓ) c x X' α
      · have h1 : ¬ (((mapSlot Fin.castSucc (Fin.castAdd k j) : Fin ((k + 1) + (k + 1))) : ℕ) = a ∧ a < k + 1) := by
          simp only [mapSlot, Fin.addCases_left]
          change ¬ ((j : ℕ) = a ∧ a < k + 1)
          omega
        have h2 : ¬ (((Fin.castAdd k j : Fin (k + k)) : ℕ) = a ∧ a < k) := by
          change ¬ ((j : ℕ) = a ∧ a < k)
          omega
        rw [if_neg h1, if_neg h2]
  · refine Fin.lastCases ?_ (fun j => ?_) j
    · have hne : ¬ ((Fin.natAdd (k + 1) (Fin.last k) : Fin ((k + 1) + (k + 1))) : ℕ) = a := by
        change ¬ ((k + 1) + k = a)
        omega
      rw [if_neg fun h => hne h.1, next_last_reg, next_last_reg, hreg]
    · have hslot : (Fin.natAdd (k + 1) j.castSucc : Fin ((k + 1) + (k + 1))) =
          mapSlot Fin.castSucc (Fin.natAdd k j) := by
        simp only [mapSlot, Fin.addCases_right]
        exact Fin.ext rfl
      have h1 : ¬ (((Fin.natAdd (k + 1) j.castSucc : Fin ((k + 1) + (k + 1))) : ℕ) = a ∧ a < k + 1) := by
        change ¬ ((k + 1) + (j : ℕ) = a ∧ a < k + 1)
        omega
      have h2 : ¬ (((Fin.natAdd k j : Fin (k + k)) : ℕ) = a ∧ a < k) := by
        change ¬ (k + (j : ℕ) = a ∧ a < k)
        omega
      rw [if_neg h1, hslot, next_mapSlot, next_mapSlot, substRow_apply, if_neg h2]

private lemma reduceAt_rows_of_le (Q : PrimitiveProgram M V d) {L a k : ℕ} (haL : a < L) (hka : k ≤ a)
    (coef : Fin a → ℝ) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :
    (reduceAt Q L a coef).rows k c x = Q.rows k c x := by
  refine rows_congr (fun i hi => ?_) c x
  have hia : i < a := hi.trans_le hka
  have hiL : i ≠ L := (hia.trans haL).ne
  change (if i = a then registerLine (Q.line i) else if i = L then combLine i coef else substLine a coef (Q.line i)) =
    Q.line i
  rw [if_neg hia.ne, if_neg hiL]
  exact substLine_of_le hia.le coef (Q.line i)

private lemma rows_reduceCol_eq_substRow (Q : PrimitiveProgram M V d) {L a : ℕ} (haL : a < L)
    (coef : Fin a → ℝ) (c : Fin d → ℝ) {n : ℕ} (x : PrimitiveDraw M V n) :
    (fun α j => (reduceAt Q L a coef).rows (L + 1) c x α (reduceCol L a j)) =
      fun α => substRow a coef ((reduceAt Q L a coef).rows L c x α) := by
  set Q' := reduceAt Q L a coef
  have hlineL : Q'.line L = combLine L coef := by
    change (if L = a then registerLine (Q.line L) else if L = L then combLine L coef else substLine a coef (Q.line L)) =
      combLine L coef
    rw [if_neg haL.ne', if_pos rfl]
  funext α j
  rw [rows_succ, hlineL, substRow_apply]
  dsimp only [reduceCol]
  by_cases hja : (j : ℕ) = a
  · rw [if_pos hja, if_pos ⟨hja, haL⟩, next_last_reg, combLine_reg]
  · rw [if_neg hja, if_neg fun h => hja h.1, next_mapSlot]

private lemma opFactor_le_mul_sumOpNorm (s : PrimitiveStep M V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ {n : ℕ} (x : PrimitiveDraw M V n), opFactor s x ≤ C * sumOpNorm x := by
  cases s with
  | register => exact ⟨0, le_rfl, fun x => by simp [opFactor]⟩
  | input _ => exact ⟨0, le_rfl, fun x => by simp [opFactor]⟩
  | matMul w _ σ =>
    refine ⟨|σ|, abs_nonneg σ, fun x => ?_⟩
    simp only [opFactor]
    exact mul_le_mul_of_nonneg_left (matOpNorm_le_sumOpNorm x w) (abs_nonneg σ)

/-- At stage `a + 1`, only G-var `a` differs between `Q` and the substituted reduced program, and its gap is
    `W^(t) · ketComb / √n`. -/
private lemma traceDistance_reduceAt_succ_a {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ}
    {u : Fin L → ℝ} {a : Fin L} (hu : DegenerateAt Q L c u a) {n : ℕ} (x : PrimitiveDraw M V n) :
    traceDistance (Q.rows ((a : ℕ) + 1) c x)
        (fun α => substRow a (reduceCoef u a) ((reduceAt Q L a (reduceCoef u a)).rows ((a : ℕ) + 1) c x α)) ≤
      sumOpNorm x * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  set coef := reduceCoef u a
  set Q' := reduceAt Q L a coef
  obtain ⟨w, t, hsupp⟩ := hu.supp
  obtain ⟨s_a, hsa⟩ := hsupp a (hu.norm ▸ one_ne_zero)
  have hline_a : Q'.line a = registerLine (Q.line a) := by
    change (if (a : ℕ) = (a : ℕ) then registerLine (Q.line a)
      else if (a : ℕ) = L then combLine (a : ℕ) coef else substLine a coef (Q.line a)) = registerLine (Q.line a)
    exact if_pos rfl
  have hprev : Q'.rows a c x = Q.rows a c x := reduceAt_rows_of_le Q a.isLt le_rfl coef c x
  have hreg_a : (registerLine (Q.line a)).reg c (Q.rows a c x) = (Q.line a).reg c (Q.rows a c x) := by
    funext α
    have hstep : (Q.line a).step = .matMul w t s_a := hsa
    simp only [Line.reg, registerLine, hstep, stepKernel]
  let j₀ : Fin (((a : ℕ) + 1) + ((a : ℕ) + 1)) := Fin.castAdd ((a : ℕ) + 1) (Fin.last a)
  have hcol_eq (j : Fin (((a : ℕ) + 1) + ((a : ℕ) + 1))) (hj : j ≠ j₀) (α : Fin n) :
      Q.rows ((a : ℕ) + 1) c x α j = substRow a coef (Q'.rows ((a : ℕ) + 1) c x α) j := by
    rw [rows_succ, rows_succ, hline_a, hprev, substRow_apply]
    revert hj
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · refine Fin.lastCases ?_ (fun j => ?_) j
      · intro hj
        exact absurd rfl hj
      · intro _
        have hne : ¬ (((Fin.castAdd ((a : ℕ) + 1) j.castSucc : Fin (((a : ℕ) + 1) + ((a : ℕ) + 1))) : ℕ) = a ∧
            (a : ℕ) < (a : ℕ) + 1) := by
          change ¬ ((j : ℕ) = (a : ℕ) ∧ (a : ℕ) < (a : ℕ) + 1)
          omega
        have hslot : (Fin.castAdd ((a : ℕ) + 1) j.castSucc : Fin (((a : ℕ) + 1) + ((a : ℕ) + 1))) =
            mapSlot Fin.castSucc (Fin.castAdd a j) := by
          simp only [mapSlot, Fin.addCases_left]
          exact Fin.ext rfl
        rw [if_neg hne, hslot, next_mapSlot, next_mapSlot]
    · refine Fin.lastCases ?_ (fun j => ?_) j
      · intro _
        have hne : ¬ (((Fin.natAdd ((a : ℕ) + 1) (Fin.last a) : Fin (((a : ℕ) + 1) + ((a : ℕ) + 1))) : ℕ) = a ∧
            (a : ℕ) < (a : ℕ) + 1) := by
          change ¬ (((a : ℕ) + 1) + (a : ℕ) = (a : ℕ) ∧ (a : ℕ) < (a : ℕ) + 1)
          omega
        rw [if_neg hne, next_last_reg, next_last_reg, hreg_a]
      · intro _
        have hne : ¬ (((Fin.natAdd ((a : ℕ) + 1) j.castSucc : Fin (((a : ℕ) + 1) + ((a : ℕ) + 1))) : ℕ) = a ∧
            (a : ℕ) < (a : ℕ) + 1) := by
          change ¬ (((a : ℕ) + 1) + (j : ℕ) = (a : ℕ) ∧ (a : ℕ) < (a : ℕ) + 1)
          omega
        have hslot : (Fin.natAdd ((a : ℕ) + 1) j.castSucc : Fin (((a : ℕ) + 1) + ((a : ℕ) + 1))) =
            mapSlot Fin.castSucc (Fin.natAdd a j) := by
          simp only [mapSlot, Fin.addCases_right]
          exact Fin.ext rfl
        rw [if_neg hne, hslot, next_mapSlot, next_mapSlot]
  let B : Fin n → Fin n → ℝ := fun i j => blk x.2 w i j / Real.sqrt n
  let A_mat : Fin n → Fin n → ℝ := if t then fun i j => B j i else B
  have hterm (k : Fin L) (α : Fin n) :
      u k * stepValue (Q.step k) x (fun β => Q.rows L c x β (Fin.natAdd L k)) α =
        ∑ β, A_mat α β * (u k * Q.encoded.scale k * Q.rows L c x β (Fin.natAdd L k)) := by
    by_cases huk : u k = 0
    · simp only [huk, zero_mul, mul_zero, Finset.sum_const_zero]
    · obtain ⟨s_k, hsk⟩ := hsupp k huk
      have hsc : Q.encoded.scale k = s_k := by
        simp only [PrimitiveProgram.encoded, hsk]
      rw [hsk, hsc]
      rcases (Bool.eq_false_or_eq_true t).symm with ht | ht
      · simp only [A_mat, B, stepValue, ht, Bool.false_eq_true, ↓reduceIte, Ops.linear_apply]
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun β _ => ?_
        ring
      · simp only [A_mat, B, stepValue, ht, ↓reduceIte, Ops.linearT_apply]
        rw [Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl fun β _ => ?_
        ring
  have hgap : (fun α => Q.rows ((a : ℕ) + 1) c x α j₀ - substRow a coef (Q'.rows ((a : ℕ) + 1) c x α) j₀) =
      fun α => 1 * ∑ β, A_mat α β * ketComb Q u (Q.rows L c x) β := by
    funext α
    have h1 : Q.rows ((a : ℕ) + 1) c x α j₀ =
        u a * stepValue (Q.step a) x (fun β => Q.rows L c x β (Fin.natAdd L a)) α := by
      have hreg_eq : (Q.line a).reg c (Q.rows a c x) = fun β => Q.rows L c x β (Fin.natAdd L a) :=
        funext fun β => (rows_reg_slot Q c x a β).symm
      rw [rows_succ, next_last_gvar, hu.norm, one_mul, hreg_eq]
      rfl
    have h2 : substRow a coef (Q'.rows ((a : ℕ) + 1) c x α) j₀ =
        -(∑ b : Fin a, u (Fin.castLT b (b.isLt.trans a.isLt)) *
          stepValue (Q.step (Fin.castLT b (b.isLt.trans a.isLt))) x
            (fun β => Q.rows L c x β (Fin.natAdd L (Fin.castLT b (b.isLt.trans a.isLt)))) α) := by
      rw [substRow_apply, if_pos ⟨rfl, Nat.lt_succ_self (a : ℕ)⟩, rows_succ, gvarComb_next le_rfl, hprev,
        gvarComb_apply, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [dif_pos b.isLt]
      have hreg_b : (Q.line b).reg c (Q.rows b c x) =
          fun β => Q.rows L c x β (Fin.natAdd L (Fin.castLT b (b.isLt.trans a.isLt))) :=
        funext fun β => (rows_reg_slot Q c x (Fin.castLT b (b.isLt.trans a.isLt)) β).symm
      have hb_eq : Q.rows a c x α (Fin.castAdd a ⟨b, b.isLt⟩) =
          stepValue (Q.step (Fin.castLT b (b.isLt.trans a.isLt))) x
            (fun β => Q.rows L c x β (Fin.natAdd L (Fin.castLT b (b.isLt.trans a.isLt)))) α := by
        change Q.rows a c x α (Fin.castAdd a b) = _
        rw [rows_gvar_slot Q c x b α, hreg_b]
        rfl
      rw [hb_eq]
      dsimp only [coef, reduceCoef]
      ring
    rw [h1, h2, sub_neg_eq_add,
      ← sum_fin_eq_add_sum_lt (a := a)
        (fun k : Fin L => u k * stepValue (Q.step k) x (fun β => Q.rows L c x β (Fin.natAdd L k)) α)
        (fun k hk => by simp only [hu.top k hk, zero_mul]),
      one_mul]
    simp_rw [hterm]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun β _ => ?_
    rw [← Finset.mul_sum]
    rfl
  have htd_eq : traceDistance (Q.rows ((a : ℕ) + 1) c x)
      (fun α => substRow a coef (Q'.rows ((a : ℕ) + 1) c x α)) =
      Real.sqrt (Stab.ms fun α =>
        Q.rows ((a : ℕ) + 1) c x α j₀ - substRow a coef (Q'.rows ((a : ℕ) + 1) c x α) j₀) := by
    unfold traceDistance
    congr 1
    refine Finset.sum_eq_single j₀ (fun j _ hj => ?_) (fun h => absurd (Finset.mem_univ j₀) h)
    simp only [hcol_eq j hj, sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      Finset.sum_const_zero, zero_div]
  have hA_op : Univ.opNorm A_mat = matOpNorm x w := by
    rcases (Bool.eq_false_or_eq_true t).symm with ht | ht
    · simp only [A_mat, ht, Bool.false_eq_true, ↓reduceIte, B, matOpNorm]
    · simp only [A_mat, ht, ↓reduceIte, B, matOpNorm]
      exact Univ.opNorm_transpose _
  rw [htd_eq, hgap]
  calc Real.sqrt (Stab.ms fun α => 1 * ∑ β, A_mat α β * ketComb Q u (Q.rows L c x) β)
      ≤ |(1 : ℝ)| * Univ.opNorm A_mat * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) :=
        sqrt_ms_mul_le 1 A_mat (ketComb Q u (Q.rows L c x))
    _ = matOpNorm x w * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
        rw [abs_one, one_mul, hA_op]
    _ ≤ sumOpNorm x * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) :=
        mul_le_mul_of_nonneg_right (matOpNorm_le_sumOpNorm x w) (Real.sqrt_nonneg _)

/-- Pathwise (as `lemma_trunc_a`): the reduced rows read through `reduceCol` move by at most a polynomial in
    `1 + ‖c‖ + Λ + Λ'` times `√ms` of the combination, the G-var gap at line `a` being `W · ketComb / √n`. -/
lemma traceDistance_reduceAt_le {Q : PrimitiveProgram M V d} {L : ℕ} {c : Fin d → ℝ} {u : Fin L → ℝ}
    {a : Fin L} (hu : DegenerateAt Q L c u a) :
    ∃ (A : ℝ) (D : ℕ), 0 ≤ A ∧ ∀ {n : ℕ} (x : PrimitiveDraw M V n),
      traceDistance (Q.rows L c x)
          (fun α j => (reduceAt Q L a (reduceCoef u a)).rows (L + 1) c x α (reduceCol L a j)) ≤
        A * (1 + ‖c‖ + Lambda Q L c x + Lambda (reduceAt Q L a (reduceCoef u a)) (L + 1) c x) ^ D *
          Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  set coef := reduceCoef u a
  set Q' := reduceAt Q L a coef
  suffices h : ∀ k ≤ L, ∃ (A : ℝ) (D : ℕ), 0 ≤ A ∧ ∀ {n : ℕ} (x : PrimitiveDraw M V n),
      traceDistance (Q.rows k c x) (fun α => substRow a coef (Q'.rows k c x α)) ≤
        A * (1 + ‖c‖ + Lambda Q L c x + Lambda Q' (L + 1) c x) ^ D *
          Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) by
    obtain ⟨A, D, hA, hL⟩ := h L le_rfl
    refine ⟨A, D, hA, fun x => ?_⟩
    rw [rows_reduceCol_eq_substRow Q a.isLt coef c x]
    exact hL x
  intro k hkL
  induction k with
  | zero =>
    refine ⟨0, 0, le_rfl, fun x => ?_⟩
    have h0 : Q.rows 0 c x = fun α => substRow a coef (Q'.rows 0 c x α) :=
      funext fun _ => funext fun j => Fin.elim0 j
    rw [h0]
    simp only [traceDistance, sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      Finset.sum_const_zero, zero_div, Real.sqrt_zero, zero_mul, le_refl]
  | succ k ih =>
    have hk_lt : k < L := hkL
    by_cases hka : k + 1 ≤ (a : ℕ)
    · refine ⟨0, 0, le_rfl, fun x => ?_⟩
      have h0 : Q.rows (k + 1) c x = fun α => substRow a coef (Q'.rows (k + 1) c x α) := by
        funext α
        rw [substRow_of_le hka, reduceAt_rows_of_le Q a.isLt hka coef c x]
      rw [h0]
      simp only [traceDistance, sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
        Finset.sum_const_zero, zero_div, Real.sqrt_zero, zero_mul, le_refl]
    · by_cases heq : k = (a : ℕ)
      · clear ih hk_lt hka hkL
        subst heq
        refine ⟨1, 1, zero_le_one, fun x => ?_⟩
        rw [one_mul, pow_one]
        refine (traceDistance_reduceAt_succ_a hu x).trans (mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _))
        dsimp only [Lambda]
        linarith [norm_nonneg c, sumOpNorm_nonneg x, norm_nonneg (Q.rows L c x), norm_nonneg (Q'.rows (L + 1) c x)]
      · have hak : (a : ℕ) < k := by omega
        obtain ⟨A₀, D₀, hA₀, hih⟩ := ih hk_lt.le
        obtain ⟨L_k, hLk, p_k, hreg_k⟩ := abs_reg_sub_le (Q.line k)
        obtain ⟨C_s, hCs, hop_k⟩ := opFactor_le_mul_sumOpNorm (Q.step k)
        let M_coef : ℝ := 1 + ∑ b : Fin a, |coef b|
        have hM1 : 1 ≤ M_coef := by
          dsimp only [M_coef]
          linarith [Finset.sum_nonneg (s := Finset.univ) fun b _ => abs_nonneg (coef b)]
        have hM0 : 0 ≤ M_coef := zero_le_one.trans hM1
        let B_base : ℝ := 2 + M_coef
        have hB0 : 0 ≤ B_base := by
          dsimp only [B_base]
          positivity
        let C₁ : ℝ := 1 + (1 + C_s) * (L_k * B_base ^ p_k * (1 + (Q.line k).order))
        have hC₁0 : 0 ≤ C₁ := by
          dsimp only [C₁]
          positivity
        let A : ℝ := C₁ * A₀
        have hA : 0 ≤ A := mul_nonneg hC₁0 hA₀
        let D : ℕ := D₀ + p_k + 1
        refine ⟨A, D, hA, fun {n} x => ?_⟩
        set X := Q.rows k c x
        set Y := fun α => substRow a coef (Q'.rows k c x α)
        set U := 1 + ‖c‖ + Lambda Q L c x + Lambda Q' (L + 1) c x
        have hU1 : 1 ≤ U := by
          dsimp only [U]
          linarith [norm_nonneg c, one_le_Lambda Q L c x, one_le_Lambda Q' (L + 1) c x]
        have hU0 : 0 ≤ U := zero_le_one.trans hU1
        have hline_k : Q'.line k = substLine a coef (Q.line k) := by
          change (if k = (a : ℕ) then registerLine (Q.line k)
            else if k = L then combLine k coef else substLine a coef (Q.line k)) = substLine a coef (Q.line k)
          rw [if_neg hak.ne', if_neg hk_lt.ne]
        have hY_succ : (fun α => substRow a coef (Q'.rows (k + 1) c x α)) = (Q.line k).next c x Y := by
          simp_rw [rows_succ, hline_k]
          exact substRow_next_substLine hak coef (Q.line k) c x (Q'.rows k c x)
        have hY_norm : ‖Y‖ ≤ M_coef * ‖Q'.rows (L + 1) c x‖ := by
          have h1 : ‖Y‖ ≤ M_coef * ‖Q'.rows k c x‖ := by
            refine (pi_norm_le_iff_of_nonneg (mul_nonneg hM0 (norm_nonneg _))).2 fun α => ?_
            exact (norm_substRow_le a coef (Q'.rows k c x α)).trans
              (mul_le_mul_of_nonneg_left (norm_le_pi_norm (Q'.rows k c x) α) hM0)
          exact h1.trans (mul_le_mul_of_nonneg_left (norm_rows_mono Q' c (hk_lt.le.trans L.le_succ) x) hM0)
        have hbase : 1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖Y‖ ≤ B_base * U := by
          have hX_le : ‖X‖ ≤ ‖Q.rows L c x‖ := norm_rows_mono Q c hk_lt.le x
          have hQ'_le : ‖Q'.rows (L + 1) c x‖ ≤ U := by
            dsimp only [U, Lambda]
            linarith [norm_nonneg c, sumOpNorm_nonneg x, norm_nonneg (Q.rows L c x)]
          have h1 : 1 + ‖c‖ + ‖c‖ + ‖X‖ ≤ 2 * U := by
            dsimp only [U, Lambda]
            linarith [hX_le, norm_nonneg c, sumOpNorm_nonneg x, norm_nonneg (Q.rows L c x),
              norm_nonneg (Q'.rows (L + 1) c x)]
          have h2 : ‖Y‖ ≤ M_coef * U := hY_norm.trans (mul_le_mul_of_nonneg_left hQ'_le hM0)
          dsimp only [B_base]
          linarith
        -- Register difference R via `abs_reg_sub_le`.
        let w : Fin n → ℝ := fun α => ‖X α - Y α‖
        have hw : Real.sqrt (Stab.ms w) ≤ traceDistance X Y := sqrt_ms_norm_le X Y
        have hmean : (∑ γ, w γ) / n ≤ traceDistance X Y := (mean_le_sqrt_ms w).trans hw
        set E_reg := L_k * (B_base * U) ^ p_k
        have hE₀ : 0 ≤ E_reg := by
          dsimp only [E_reg]
          positivity
        set R := Real.sqrt (Stab.ms fun α => (Q.line k).reg c X α - (Q.line k).reg c Y α)
        have hR : R ≤ E_reg * (1 + (Q.line k).order) * traceDistance X Y := by
          have hpt (α : Fin n) : |(Q.line k).reg c X α - (Q.line k).reg c Y α| ≤
              E_reg * ((Q.line k).order * ((∑ γ, w γ) / n)) + E_reg * w α := by
            refine (hreg_k c c X Y α).trans ?_
            rw [sub_self, norm_zero, zero_add]
            have hLle : L_k * (1 + ‖c‖ + ‖c‖ + ‖X‖ + ‖Y‖) ^ p_k ≤ E_reg :=
              mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase p_k) hLk
            have hsum0 : 0 ≤ w α + (Q.line k).order * ((∑ γ, w γ) / n) := by
              have : 0 ≤ w α := norm_nonneg _
              have : 0 ≤ ∑ γ, w γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
              positivity
            calc _ ≤ E_reg * (w α + (Q.line k).order * ((∑ γ, w γ) / n)) := mul_le_mul_of_nonneg_right hLle hsum0
              _ = _ := by ring
          have hms := sqrt_ms_le (A := E_reg * ((Q.line k).order * ((∑ γ, w γ) / n))) (B := E_reg) (u := w)
            (by
              have : 0 ≤ ∑ γ, w γ := Finset.sum_nonneg fun _ _ => norm_nonneg _
              positivity)
            hE₀ (fun _ => norm_nonneg _) hpt
          calc R ≤ _ := hms
            _ ≤ E_reg * ((Q.line k).order * traceDistance X Y) + E_reg * traceDistance X Y :=
              add_le_add (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hmean (Nat.cast_nonneg _)) hE₀)
                (mul_le_mul_of_nonneg_left hw hE₀)
            _ = _ := by ring
        -- G-var difference via `sqrt_ms_stepValue_sub_le`.
        have hop : opFactor (Q.step k) x ≤ C_s * U := by
          refine (hop_k x).trans (mul_le_mul_of_nonneg_left ?_ hCs)
          dsimp only [U, Lambda]
          linarith [norm_nonneg c, sumOpNorm_nonneg x, norm_nonneg (Q.rows L c x), norm_nonneg (Q'.rows (L + 1) c x)]
        have hG : Real.sqrt (Stab.ms fun α => stepValue (Q.line k).step x ((Q.line k).reg c X) α -
            stepValue (Q.line k).step x ((Q.line k).reg c Y) α) ≤ C_s * U * R :=
          (sqrt_ms_stepValue_sub_le (Q.step k) x ((Q.line k).reg c X) ((Q.line k).reg c Y)).trans
            (mul_le_mul_of_nonneg_right hop (Real.sqrt_nonneg _))
        have h1Up1 : 1 ≤ U ^ (p_k + 1) := one_le_pow₀ hU1
        have hT0 : 0 ≤ traceDistance X Y := Real.sqrt_nonneg _
        have h1sU : 1 + C_s * U ≤ (1 + C_s) * U := by
          rw [add_mul, one_mul]
          linarith
        have hstep : traceDistance (Q.rows (k + 1) c x) (fun α => substRow a coef (Q'.rows (k + 1) c x α)) ≤
            traceDistance X Y + (1 + C_s * U) * R := by
          rw [rows_succ, hY_succ]
          calc traceDistance ((Q.line k).next c x X) ((Q.line k).next c x Y)
              ≤ traceDistance X Y +
                  Real.sqrt (Stab.ms fun α => stepValue (Q.line k).step x ((Q.line k).reg c X) α -
                    stepValue (Q.line k).step x ((Q.line k).reg c Y) α) + R :=
                traceDistance_next_le (Q.line k) c c x x X Y
            _ ≤ traceDistance X Y + C_s * U * R + R :=
                add_le_add (add_le_add le_rfl hG) le_rfl
            _ = traceDistance X Y + (1 + C_s * U) * R := by ring
        have hΔ : traceDistance X Y ≤ A₀ * U ^ D₀ * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := hih x
        calc traceDistance (Q.rows (k + 1) c x) (fun α => substRow a coef (Q'.rows (k + 1) c x α))
            ≤ traceDistance X Y + (1 + C_s) * U * (E_reg * (1 + (Q.line k).order) * traceDistance X Y) := by
              refine hstep.trans (add_le_add le_rfl ?_)
              exact mul_le_mul h1sU hR (Real.sqrt_nonneg _) (mul_nonneg (by linarith) hU0)
          _ = (1 + (1 + C_s) * (L_k * B_base ^ p_k * (1 + (Q.line k).order)) * U ^ (p_k + 1)) *
                traceDistance X Y := by
              dsimp only [E_reg]
              rw [mul_pow, pow_succ]
              ring
          _ ≤ (C₁ * U ^ (p_k + 1)) * traceDistance X Y := by
              refine mul_le_mul_of_nonneg_right ?_ hT0
              dsimp only [C₁]
              rw [add_mul, one_mul]
              exact add_le_add h1Up1 le_rfl
          _ ≤ (C₁ * U ^ (p_k + 1)) * (A₀ * U ^ D₀ * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x)))) :=
              mul_le_mul_of_nonneg_left hΔ (mul_nonneg hC₁0 (pow_nonneg hU0 _))
          _ = A * U ^ D * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
              have hUexp : U ^ (p_k + 1) * U ^ D₀ = U ^ D := by
                dsimp only [D]
                rw [← pow_add]
                congr 1
                omega
              dsimp only [A]
              calc (C₁ * U ^ (p_k + 1)) * (A₀ * U ^ D₀ * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))))
                  = C₁ * A₀ * (U ^ (p_k + 1) * U ^ D₀) * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by ring
                _ = C₁ * A₀ * U ^ D * Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by rw [hUexp]

private lemma measurable_matOpNorm (n : ℕ) (w : Fin M) :
    Measurable fun x : PrimitiveDraw M V n => matOpNorm x w := by
  unfold matOpNorm
  exact Univ.continuous_opNorm.measurable.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
    ((measurable_pi_apply (w, i, j)).comp measurable_snd).div_const _)

private lemma measurable_sumOpNorm (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => sumOpNorm x := by
  unfold sumOpNorm
  exact Finset.measurable_sum Finset.univ fun w _ => measurable_matOpNorm n w

/-- The size parameter is measurable in the draw. -/
lemma measurable_Lambda (Q : PrimitiveProgram M V d) (L : ℕ) (c : Fin d → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => Lambda Q L c x := by
  unfold Lambda
  exact ((measurable_sumOpNorm n).const_add 1).add (measurable_rows Q L c n).norm

/-- The combination's root mean square is measurable in the draw. -/
lemma measurable_sqrt_ms_ketComb (Q : PrimitiveProgram M V d) (L : ℕ) (c : Fin d → ℝ) (u : Fin L → ℝ) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => Real.sqrt (Stab.ms (ketComb Q u (Q.rows L c x))) := by
  refine Real.continuous_sqrt.measurable.comp ?_
  unfold Stab.ms ketComb
  refine (Finset.measurable_sum Finset.univ fun α _ => ?_).div_const _
  refine (Finset.measurable_sum Finset.univ fun k _ => ?_).pow_const 2
  exact measurable_const.mul
    ((measurable_pi_apply (Fin.natAdd L k)).comp ((measurable_pi_apply α).comp (measurable_rows Q L c n)))

/-- The distance to selected columns of another prefix is measurable in the draw. -/
lemma measurable_traceDistance_cols (P Q : PrimitiveProgram M V d) (K L : ℕ) (c : Fin d → ℝ)
    (ι : Fin (K + K) → Fin (L + L)) (n : ℕ) :
    Measurable fun x : PrimitiveDraw M V n => traceDistance (P.rows K c x) fun α j => Q.rows L c x α (ι j) :=
  measurable_traceDistance.comp ((measurable_rows P K c n).prodMk
    (measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (ι j)).comp ((measurable_pi_apply α).comp (measurable_rows Q L c n))))

private lemma otilde_sumOpNorm (E : EntryLaws M) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => sumOpNorm x := by
  have hfin (s : Finset (Fin M)) :
      OTilde (fun n => drawLaw E V n) 0 fun _ x => ∑ w ∈ s, matOpNorm x w := by
    induction s using Finset.induction_on with
    | empty =>
      have h0 : (fun (n : ℕ) (x : PrimitiveDraw M V n) => ∑ w ∈ (∅ : Finset (Fin M)), matOpNorm x w) =
          fun _ _ => 0 := funext fun _ => funext fun _ => Finset.sum_empty
      rw [h0]
      exact OTilde.zero
    | insert w s hw ih =>
      have hins : (fun (n : ℕ) (x : PrimitiveDraw M V n) => ∑ u ∈ insert w s, matOpNorm x u) =
          fun _ x => matOpNorm x w + ∑ u ∈ s, matOpNorm x u :=
        funext fun _ => funext fun x => Finset.sum_insert hw
      rw [hins]
      exact (opNorm_otilde (V := V) E w).add ih
  exact hfin Finset.univ

/-- Powers of the size parameters of two smooth prefixes are `Õ(1)` (`smooth_maxRow`, `opNorm_otilde`). -/
lemma lambda_pow_otilde {Q Q' : PrimitiveProgram M V d} {L L' : ℕ} (hs : SmoothPrefix Q.encoded L)
    (hs' : SmoothPrefix Q'.encoded L') (E : EntryLaws M) (c : Fin d → ℝ) (D : ℕ) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => (1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x) ^ D := by
  have hLambda : OTilde (fun n => drawLaw E V n) 0 fun _ x => Lambda Q L c x := by
    unfold Lambda
    exact ((OTilde.const (ν := fun n => drawLaw E V n) 1).add (otilde_sumOpNorm E)).add
      (smooth_maxRow hs E c le_rfl)
  have hLambda' : OTilde (fun n => drawLaw E V n) 0 fun _ x => Lambda Q' L' c x := by
    unfold Lambda
    exact ((OTilde.const (ν := fun n => drawLaw E V n) 1).add (otilde_sumOpNorm E)).add
      (smooth_maxRow hs' E c le_rfl)
  have hbase : OTilde (fun n => drawLaw E V n) 0 fun _ x => 1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x :=
    ((OTilde.const (ν := fun n => drawLaw E V n) (1 + ‖c‖)).add hLambda).add hLambda'
  have hbm (n : ℕ) : AEStronglyMeasurable
      (fun x : PrimitiveDraw M V n => 1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x) (drawLaw E V n) :=
    (((measurable_Lambda Q L c n).const_add (1 + ‖c‖)).add (measurable_Lambda Q' L' c n)).aestronglyMeasurable
  cases D with
  | zero =>
    have h0 : (fun (n : ℕ) (x : PrimitiveDraw M V n) => (1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x) ^ 0) =
        fun _ _ => 1 :=
      funext fun _ => funext fun _ => pow_zero _
    rw [h0]
    exact OTilde.const (ν := fun n => drawLaw E V n) 1
  | succ D =>
    have hpow : OTilde (fun n => drawLaw E V n) 0 fun _ x => |1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x| ^ (D + 1) :=
      (hbase.pow hbm (D + 1) D.succ_pos).mono_exp (by simp)
    have heq : (fun (n : ℕ) (x : PrimitiveDraw M V n) => |1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x| ^ (D + 1)) =
        fun _ x => (1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x) ^ (D + 1) := by
      funext n x
      have hnn : 0 ≤ 1 + ‖c‖ + Lambda Q L c x + Lambda Q' L' c x := by
        linarith [norm_nonneg c, one_le_Lambda Q L c x, one_le_Lambda Q' L' c x]
      rw [abs_of_nonneg hnn]
    rw [heq] at hpow
    exact hpow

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
