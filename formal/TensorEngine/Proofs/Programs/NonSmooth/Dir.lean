/- Generic lemmas along a fresh direction of the row map (item 1, relu batch kinks).

   * `stdPi_zero_null_of_dir` (Fubini along a direction): a measurable F that is affine with nonzero slope along
     every line ξ + x w has no atom at 0 (a shear and Lebesgue measure reduce it to `stdPi_zero_null_of_affine`);
   * `integral_coord_mul_eq_zero_pb`: E[ξ_j F] = 0 for a PB F not depending on ξ_j;
   * `zG_add_dir`: the limit row map along a same-class direction w moves coordinate k by x Σ_j L_kj w_j;
   * `cholRec_eq_zero_of_diag`, `cholRec_diag_ne`: zero pivots and positive residuals of the Cholesky recursion. -/
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
import TensorEngine.Proofs.Programs.NonSmooth.PivPW

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-! ### Cholesky recursion -/

section Chol

variable {M : ℕ} (c : ℕ → Fin M) (Γ : ℕ → ℕ → ℝ)

/-- A zero pivot zeroes its column below (division by 0). -/
theorem cholRec_eq_zero_of_diag {j k : ℕ} (hjk : j < k) (h : cholRec c Γ j j = 0) : cholRec c Γ k j = 0 := by
  by_cases hm : c j = c k
  · rw [cholRec_lt_same c Γ hjk hm, h, div_zero]
  · exact cholRec_lt_ne c Γ hjk hm

/-- The pivot is nonzero when the instruction is orthogonal to the earlier ones of its class and has positive
    Gram diagonal. -/
theorem cholRec_diag_ne {k : ℕ} (h0 : ∀ t < k, c t = c k → cholRec c Γ k t = 0) (hΓ : 0 < Γ k k) :
    cholRec c Γ k k ≠ 0 := by
  rw [cholRec_diag]
  have : (∑ t : Fin k, if c t = c k then cholRec c Γ k t ^ 2 else 0) = 0 :=
    Finset.sum_eq_zero fun t _ => by
      split_ifs with hc
      · rw [h0 t t.isLt hc]; norm_num
      · rfl
  rw [this, sub_zero]
  exact (Real.sqrt_pos.2 hΓ).ne'

end Chol

/-! ### Independence integral -/

/-- E[ξ_j F(ξ)] = 0 when F is PB and does not depend on ξ_j: integrate ξ_j out. -/
lemma integral_coord_mul_eq_zero_pb {k : ℕ} (j : Fin k) {F : (Fin k → ℝ) → ℝ} (hF : PB F)
    (hind : ∀ ξ x, F (Function.update ξ j x) = F ξ) : ∫ ξ, ξ j * F ξ ∂(stdPi k) = 0 := by
  cases k with
  | zero => exact j.elim0
  | succ m =>
      rw [integral_stdPi_insertNth j ((PB.coord j).integrable_mul hF)]
      have hin : ∀ y : Fin m → ℝ, ∫ t, (Fin.insertNth (α := fun _ => ℝ) j t y) j
          * F (Fin.insertNth (α := fun _ => ℝ) j t y) ∂(gaussianReal 0 1) = 0 := by
        intro y
        have h1 : ∀ t, (Fin.insertNth (α := fun _ => ℝ) j t y) j * F (Fin.insertNth (α := fun _ => ℝ) j t y)
            = t * F (Fin.insertNth (α := fun _ => ℝ) j 0 y) := by
          intro t
          rw [Fin.insertNth_apply_same, ← Fin.update_insertNth (α := fun _ => ℝ) j 0 t y, hind]
        simp_rw [h1]
        rw [integral_mul_const, integral_id_gaussianReal, zero_mul]
      simp_rw [hin]
      simp

/-! ### Fubini along a direction -/

/-- Products of absolutely continuous σ-finite measures are absolutely continuous. -/
theorem pi_absolutelyContinuous : ∀ {k : ℕ} {μ ν : Fin k → Measure ℝ} [∀ i, SigmaFinite (μ i)]
    [∀ i, SigmaFinite (ν i)], (∀ i, μ i ≪ ν i) → Measure.pi μ ≪ Measure.pi ν
  | 0, μ, ν, _, _, _ => by rw [Measure.pi_of_empty μ, Measure.pi_of_empty ν]
  | k + 1, μ, ν, _, _, h => by
    set e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) 0
    have key : ∀ (m : Fin (k + 1) → Measure ℝ) [∀ i, SigmaFinite (m i)] (s : Set (Fin (k + 1) → ℝ)),
        Measure.pi m s = ((m 0).prod (Measure.pi fun j => m (Fin.succAbove 0 j))) (e.symm ⁻¹' s) := by
      intro m _ s
      rw [← (measurePreserving_piFinSuccAbove m 0).measure_preimage_equiv]
      congr 1
      ext ξ
      simp [e]
    refine Measure.AbsolutelyContinuous.mk fun s _ hs => ?_
    rw [key] at hs ⊢
    exact (Measure.AbsolutelyContinuous.prod (h 0)
      (pi_absolutelyContinuous fun j => h (Fin.succAbove 0 j))) hs

/-- The standard Gaussian and Lebesgue measures have the same null sets. -/
theorem stdPi_null_iff (k : ℕ) {S : Set (Fin k → ℝ)} : stdPi k S = 0 ↔ volume S = 0 :=
  ⟨fun h => pi_absolutelyContinuous (fun _ => gaussianReal_absolutelyContinuous' 0 one_ne_zero) h,
    fun h => pi_absolutelyContinuous (fun _ => gaussianReal_absolutelyContinuous 0 one_ne_zero) h⟩

/-- **Fubini along a direction.** If F is measurable and affine with nonzero slope along every line ξ + x w
    (w ≠ 0; slope and intercept may depend on the line), the zero set of F has standard Gaussian measure 0. -/
theorem stdPi_zero_null_of_dir {k : ℕ} {w : Fin k → ℝ} (hw : w ≠ 0) {F : (Fin k → ℝ) → ℝ} (hF : Measurable F)
    (h : ∀ ξ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, F (ξ + x • w) = a * x + b) : stdPi k {ξ | F ξ = 0} = 0 := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hw
  replace hj : w j ≠ 0 := hj
  -- the shear A ξ = ξ - ξ_j e_j + (ξ_j / w_j) w: the identity matrix with column j replaced by w / w_j
  set M : Matrix (Fin k) (Fin k) ℝ := Matrix.updateCol 1 j fun i => w i / w j with hM
  set A : (Fin k → ℝ) →ₗ[ℝ] (Fin k → ℝ) := Matrix.toLin' M with hA
  have hdet : LinearMap.det A ≠ 0 := by
    rw [hA, LinearMap.det_toLin', hM, ← Matrix.cramer_apply, Matrix.cramer_one]
    simpa using div_self hj
  have hAj : A (Pi.single j 1) = fun i => w i / w j := by
    rw [hA, Matrix.toLin'_apply, Matrix.mulVec_single_one]
    funext i
    simp [hM]
  have hAu : ∀ ξ y, A (Function.update ξ j y) = A ξ + ((y - ξ j) / w j) • w := by
    intro ξ y
    have : Function.update ξ j y = ξ + (y - ξ j) • (Pi.single j 1 : Fin k → ℝ) := by
      funext i
      by_cases hi : i = j
      · subst hi
        simp
      · simp [hi]
    rw [this, map_add, map_smul, hAj]
    funext i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hAm : Measurable A := (LinearMap.continuous_of_finiteDimensional A).measurable
  have h1 : stdPi k {ξ | F (A ξ) = 0} = 0 := by
    refine stdPi_zero_null_of_affine j (hF.comp hAm) fun ξ => ?_
    obtain ⟨a, b, ha, hab⟩ := h (A ξ)
    refine ⟨a / w j, b - a * ξ j / w j, div_ne_zero ha hj, fun x => ?_⟩
    simp only [hAu, hab]
    field_simp
    ring
  have h2 : volume (A ⁻¹' {ξ | F ξ = 0}) = 0 := (stdPi_null_iff k).1 h1
  rw [Measure.addHaar_preimage_linearMap volume hdet] at h2
  refine (stdPi_null_iff k).2 ?_
  rcases mul_eq_zero.1 h2 with h3 | h3
  · exact absurd h3 (by simpa using inv_ne_zero hdet)
  · exact h3

/-! ### The row map along a same-class direction -/

section RowDir

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma eg_apply {u : ℕ} (e : Fin u → ℝ) {s : ℕ} (h : s < u) : eg e s = e ⟨s, h⟩ := by simp [eg, h]

lemma eg_add_smul {u : ℕ} (ξ w : Fin u → ℝ) (x : ℝ) (s : ℕ) : eg (ξ + x • w) s = eg ξ s + x * eg w s := by
  unfold eg
  split_ifs <;> simp

lemma oppClass_eq_of_cls {s k : ℕ} (h : cls mat tr s = cls mat tr k) : oppClass mat tr s = oppClass mat tr k := by
  obtain ⟨h1, h2⟩ := (cls_eq_iff mat tr).1 h
  simp [oppClass, h1, h2]

/-- **The row map along a same-class direction.** For parameters with h = 0 and a direction w supported on the
    class of instruction k, G-var k moves by x Σ_{j ≤ k} L_kj w_j, provided (hinv) every used-again earlier pivot
    inverts (or its L_kj vanishes), and (hdir) wherever an opposite-class direction t < k changes along the line,
    the Ż coefficient of k on t vanishes, as does that of every same-class j between t and k (or L_kj does). -/
theorem zG_add_dir {u : ℕ} (θ : ParG u) (hθ1 : ∀ s t, pg θ 1 s t = 0) (ξ w : Fin u → ℝ) (x : ℝ) (k : Fin u)
    (hw : ∀ j, w j ≠ 0 → cls mat tr j = cls mat tr k)
    (hinv : ∀ j : Fin u, j < k → cls mat tr j = cls mat tr k →
      pg θ 3 j j * pg θ 0 j j = 1 ∨ pg θ 0 k j = 0)
    (hdir : ∀ t : Fin u, t < k → cls mat tr t = oppClass mat tr k →
      sg (stG mat tr σ φ u θ (ξ + x • w)) 1 t ≠ sg (stG mat tr σ φ u θ ξ) 1 t →
      pg θ 2 k t = 0 ∧ ∀ j : Fin u, t < j → j < k → cls mat tr j = cls mat tr k →
        pg θ 0 k j = 0 ∨ pg θ 2 j t = 0) :
    zG mat tr σ φ u θ (ξ + x • w) k
      = zG mat tr σ φ u θ ξ k + x * ∑ j : Fin u, if j ≤ k then pg θ 0 k j * w j else 0 := by
  obtain ⟨k, hk⟩ := k
  have haR : ∀ {m : ℕ} (S : Fin m → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ), aRow mat tr θ S e s = e s := by
    intro m S e s
    simp [aRow, hθ1]
  rw [zG_rec mat tr σ φ hk, zG_rec mat tr σ φ hk]
  simp only [gamRow, haR]
  set S₁ := stG mat tr σ φ u θ (ξ + x • w)
  set S₀ := stG mat tr σ φ u θ ξ
  have hk' : ∀ s : Fin k, (s : ℕ) < u := fun s => s.isLt.trans hk
  -- the opposite-class terms of instruction k do not change
  have hC : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 k t * sg S₁ 1 t else 0)
      = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 k t * sg S₀ 1 t else 0 := by
    refine Finset.sum_congr rfl fun t _ => ?_
    split_ifs with ho
    · by_cases hs : sg S₁ 1 t = sg S₀ 1 t
      · rw [hs]
      · rw [(hdir ⟨t, hk' t⟩ t.isLt ho hs).1, zero_mul, zero_mul]
    · rfl
  -- the revealed columns of the same-class earlier uses move by x w_s
  have hG : (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s *
        (pg θ 3 s s * (pg θ 0 s s * eg (ξ + x • w) s + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
          pg θ 2 s t * sg S₁ 1 t else 0)) else 0)
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s *
        (pg θ 3 s s * (pg θ 0 s s * eg ξ s + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
          pg θ 2 s t * sg S₀ 1 t else 0)) else 0)
        + x * ∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * eg w s else 0 := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs with hc
    · have hsum : pg θ 0 k s * ∑ t : Fin s, (if cls mat tr t = oppClass mat tr s then
            pg θ 2 s t * sg S₁ 1 t else 0)
          = pg θ 0 k s * ∑ t : Fin s, (if cls mat tr t = oppClass mat tr s then
            pg θ 2 s t * sg S₀ 1 t else 0) := by
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => ?_
        split_ifs with ho
        · by_cases hs : sg S₁ 1 t = sg S₀ 1 t
          · rw [hs]
          · have hts : (t : ℕ) < s := t.isLt
            have := (hdir ⟨t, (hts.trans s.isLt).trans hk⟩ (hts.trans s.isLt)
              (by rwa [← oppClass_eq_of_cls mat tr hc]) hs).2 ⟨s, hk' s⟩ hts s.isLt hc
            rcases this with h | h
            · have h' : pg θ 0 k s = 0 := h
              simp [h']
            · have h' : pg θ 2 s t = 0 := h
              simp [h']
        · rfl
      have hlam : pg θ 0 k s * pg θ 3 s s * pg θ 0 s s = pg θ 0 k s := by
        rcases hinv ⟨s, hk' s⟩ s.isLt hc with h | h
        · have h' : pg θ 3 s s * pg θ 0 s s = 1 := h
          linear_combination (pg θ 0 k s) * h'
        · have h' : pg θ 0 k s = 0 := h
          simp [h']
      rw [eg_add_smul]
      linear_combination (x * eg w s) * hlam + pg θ 3 s s * hsum
    · simp
  -- the sum of L_kj w_j over j ≤ k
  have hW : (∑ j : Fin u, if j ≤ (⟨k, hk⟩ : Fin u) then pg θ 0 k j * w j else 0)
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * eg w s else 0) + pg θ 0 k k * eg w k := by
    have h1 : (∑ j : Fin u, if j ≤ (⟨k, hk⟩ : Fin u) then pg θ 0 k j * w j else 0)
        = ∑ j ∈ Finset.range u, if j ≤ k then pg θ 0 k j * eg w j else 0 := by
      rw [← Fin.sum_univ_eq_sum_range (fun j => if j ≤ k then pg θ 0 k j * eg w j else 0) u]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [eg_apply w j.isLt]
      simp [Fin.le_def]
    rw [h1, ← Finset.sum_subset (Finset.range_mono (Nat.succ_le_of_lt hk)) (fun j _ hj => by
      have : ¬ j ≤ k := by simpa [Nat.lt_succ_iff] using hj
      simp [this]), Finset.sum_range_succ, ← Fin.sum_univ_eq_sum_range
        (fun j => if j ≤ k then pg θ 0 k j * eg w j else 0) k]
    simp only [le_refl, ite_true]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    simp only [s.isLt.le, ite_true]
    split_ifs with hc
    · rfl
    · have : w ⟨s, hk' s⟩ = 0 := by
        by_contra hne
        exact hc (hw _ hne)
      rw [eg_apply w (hk' s), this, mul_zero]
  rw [hG, hC, hW, eg_add_smul]
  ring

end RowDir

end TensorEngine.Programs.GenX.NonSmooth
