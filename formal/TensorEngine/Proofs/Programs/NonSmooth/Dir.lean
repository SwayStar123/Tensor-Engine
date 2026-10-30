/- Generic lemmas along a fresh direction of the row map (item 1, relu batch kinks).

   * `stdPi_zero_null_of_dir` (Fubini along a direction): a measurable F that is affine with nonzero slope along
     every line ξ + x w has no atom at 0 (a shear and Lebesgue measure reduce it to `stdPi_zero_null_of_affine`);
   * `stdPi_pos_of_dir`: positivity by Fubini along a direction (the same shear, with `stdPi_pos_of_sections`);
   * `integral_coord_mul_eq_zero_pb`: E[ξ_j F] = 0 for a PB F not depending on ξ_j;
   * `zG_add_dir`: the limit row map along a same-class direction w moves coordinate k by x Σ_j L_kj w_j;
   * `cholRec_eq_zero_of_diag`, `cholRec_diag_ne`: zero pivots and positive residuals of the Cholesky recursion;
   * `stdPi_form_null` / `stdPi_form_pos`, `stdPi_lin_add_null`: zero sets of Gaussian forms with sign-pattern
     coefficients (`formF`), and of a nonzero linear form plus ξ_j times a function of the others;
   * `IsDG`: functions ξ_j G(ξ) (G free of ξ_j), with `E[ξ_t F] = 0`;
   * `zG_split`: the row map as a linear form (`ecf`) plus the Ż terms (`dterm`). -/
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

/-- The shear A ξ = ξ - ξ_j e_j + (ξ_j / w_j) w (the identity matrix with column j replaced by w / w_j): it is
    invertible, measurable, and moves ξ_j along w. -/
lemma shear {k : ℕ} {w : Fin k → ℝ} {j : Fin k} (hj : w j ≠ 0) :
    ∃ A : (Fin k → ℝ) →ₗ[ℝ] (Fin k → ℝ), LinearMap.det A ≠ 0 ∧ Measurable A ∧
      ∀ (ξ : Fin k → ℝ) (y : ℝ), A (Function.update ξ j y) = A ξ + ((y - ξ j) / w j) • w := by
  set M : Matrix (Fin k) (Fin k) ℝ := Matrix.updateCol 1 j fun i => w i / w j with hM
  set A : (Fin k → ℝ) →ₗ[ℝ] (Fin k → ℝ) := Matrix.toLin' M with hA
  have hdet : LinearMap.det A ≠ 0 := by
    rw [hA, LinearMap.det_toLin', hM, ← Matrix.cramer_apply, Matrix.cramer_one]
    simpa using div_self hj
  have hAj : A (Pi.single j 1) = fun i => w i / w j := by
    rw [hA, Matrix.toLin'_apply, Matrix.mulVec_single_one]
    funext i
    simp [hM]
  refine ⟨A, hdet, (LinearMap.continuous_of_finiteDimensional A).measurable, fun ξ y => ?_⟩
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

/-- **Fubini along a direction.** If F is measurable and affine with nonzero slope along every line ξ + x w
    (w ≠ 0; slope and intercept may depend on the line), the zero set of F has standard Gaussian measure 0. -/
theorem stdPi_zero_null_of_dir {k : ℕ} {w : Fin k → ℝ} (hw : w ≠ 0) {F : (Fin k → ℝ) → ℝ} (hF : Measurable F)
    (h : ∀ ξ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, F (ξ + x • w) = a * x + b) : stdPi k {ξ | F ξ = 0} = 0 := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hw
  replace hj : w j ≠ 0 := hj
  obtain ⟨A, hdet, hAm, hAu⟩ := shear hj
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

/-- **Fubini positivity along a direction.** If A0 has positive measure, is invariant along the direction w, and
    the section along w of S at every point of A0 has positive length, then S has positive measure. -/
theorem stdPi_pos_of_dir {k : ℕ} {w : Fin k → ℝ} (hw : w ≠ 0) {S A0 : Set (Fin k → ℝ)} (hS : MeasurableSet S)
    (hA : MeasurableSet A0) (hAinv : ∀ (ξ : Fin k → ℝ) (x : ℝ), ξ + x • w ∈ A0 ↔ ξ ∈ A0) (hApos : stdPi k A0 ≠ 0)
    (hsec : ∀ ξ : Fin k → ℝ, ξ ∈ A0 → volume {x : ℝ | ξ + x • w ∈ S} ≠ 0) : stdPi k S ≠ 0 := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hw
  replace hj : w j ≠ 0 := hj
  obtain ⟨A, hdet, hAm, hAu⟩ := shear hj
  have key : stdPi k (A ⁻¹' S) ≠ 0 := by
    refine stdPi_pos_of_sections j (S := A ⁻¹' S) (A := A ⁻¹' A0) (hAm hS) (hAm hA) (fun ξ x => ?_) ?_ ?_
    · simp only [Set.mem_preimage, hAu]
      exact hAinv _ _
    · intro h0
      have h1 : volume (A ⁻¹' A0) = 0 := (stdPi_null_iff k).1 h0
      rw [Measure.addHaar_preimage_linearMap volume hdet] at h1
      apply hApos
      refine (stdPi_null_iff k).2 ?_
      rcases mul_eq_zero.1 h1 with h3 | h3
      · exact absurd h3 (by simpa using inv_ne_zero hdet)
      · exact h3
    · intro ξ hξ
      have h := hsec (A ξ) hξ
      have e : {x : ℝ | Function.update ξ j x ∈ A ⁻¹' S}
          = (fun x : ℝ => (w j)⁻¹ * (x + -ξ j)) ⁻¹' {y : ℝ | A ξ + y • w ∈ S} := by
        ext x
        simp only [Set.mem_preimage, Set.mem_ofPred_eq, hAu]
        congr! 2
        rw [sub_eq_add_neg, div_eq_inv_mul]
      rw [e]
      intro h0
      apply h
      have h1 : volume ((fun x : ℝ => x + -ξ j) ⁻¹' ((fun y : ℝ => (w j)⁻¹ * y) ⁻¹' {y : ℝ | A ξ + y • w ∈ S})) = 0 := h0
      rw [measure_preimage_add_right, Real.volume_preimage_mul_left (inv_ne_zero hj)] at h1
      rcases mul_eq_zero.1 h1 with h3 | h3
      · exact absurd h3 (by simpa using hj)
      · exact h3
  intro h0
  apply key
  have h1 : volume S = 0 := (stdPi_null_iff k).1 h0
  refine (stdPi_null_iff k).2 ?_
  rw [Measure.addHaar_preimage_linearMap volume hdet, h1, mul_zero]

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

/-! ### Gaussian forms with coefficients that read only the first d coordinates -/

section Forms

variable {a d : ℕ} {ι : Type*} (R : Finset ι) (X : Fin a → ℝ) (h : ι → (Fin a → ℝ) → ℝ) (ℓ : ι → Fin a → ℝ)

/-- The coefficient of ξ_i in `formF`. -/
def formB (i : Fin a) (ξ : Fin a → ℝ) : ℝ := ∑ r ∈ R, h r ξ * ℓ r i

/-- α(ξ) − Σ_r h_r(ξ) Σ_i ℓ_ri ξ_i with α linear. -/
def formF (ξ : Fin a → ℝ) : ℝ := ∑ j, X j * ξ j - ∑ i, formB R h ℓ i ξ * ξ i

variable {R X h ℓ}

lemma formF_update (hind : ∀ r ξ (i : Fin a) x, d ≤ i.val → h r (Function.update ξ i x) = h r ξ)
    (hXd : ∀ j : Fin a, d ≤ j.val → X j = 0) {i : Fin a} (hi : d ≤ i.val) (ξ : Fin a → ℝ) (x : ℝ) :
    formF R X h ℓ (Function.update ξ i x) = formF R X h ℓ ξ - formB R h ℓ i ξ * (x - ξ i) := by
  have hB : ∀ i' ξ' , formB R h ℓ i' (Function.update ξ' i x) = formB R h ℓ i' ξ' := fun i' ξ' => by
    unfold formB
    simp only [hind _ _ i x hi]
  have hupd : ∀ (g : Fin a → ℝ) (i' : Fin a), g i' * Function.update ξ i x i'
      = g i' * ξ i' + (if i' = i then g i' * (x - ξ i) else 0) := fun g i' => by
    by_cases h' : i' = i
    · subst h'
      simp
      ring
    · simp [h']
  unfold formF
  simp only [hB]
  rw [Finset.sum_congr rfl fun j _ => hupd (X ·) j, Finset.sum_congr rfl fun j _ => hupd (formB R h ℓ · ξ) j]
  simp only [Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true, hXd i hi]
  ring

end Forms

section FormsNull

variable {a d : ℕ} {ι : Type*} {R : Finset ι} {X : Fin a → ℝ} {h : ι → (Fin a → ℝ) → ℝ} {ℓ : ι → Fin a → ℝ}
  (hX : ∃ j, X j ≠ 0) (hXd : ∀ j : Fin a, d ≤ j.val → X j = 0) (hm : ∀ r, Measurable (h r))
  (hind : ∀ r ξ (i : Fin a) x, d ≤ i.val → h r (Function.update ξ i x) = h r ξ)
  (hℓ : ∀ r (i : Fin a), i.val < d → ℓ r i = 0)

include hℓ in
lemma formB_zero {i : Fin a} (hi : i.val < d) (ξ : Fin a → ℝ) : formB R h ℓ i ξ = 0 := by
  simp [formB, hℓ _ _ hi]

include hm in
lemma measurable_formB (i : Fin a) : Measurable (formB R h ℓ i) :=
  Finset.measurable_sum _ fun r _ => (hm r).mul measurable_const

include hm in
lemma measurable_formF : Measurable (formF R X h ℓ) :=
  (Finset.measurable_sum _ fun j _ => measurable_const.mul (measurable_pi_apply j)).sub
    (Finset.measurable_sum _ fun i _ => (measurable_formB hm i).mul (measurable_pi_apply i))

include hind in
lemma formB_update {i : Fin a} (hi : d ≤ i.val) (ξ : Fin a → ℝ) (x : ℝ) (i' : Fin a) :
    formB R h ℓ i' (Function.update ξ i x) = formB R h ℓ i' ξ := by
  unfold formB
  simp only [hind _ _ i x hi]

/-- The linear part α is affine with slope X_j0 along the coordinate j0. -/
lemma lin_update_slope (j0 : Fin a) (ξ : Fin a → ℝ) (x : ℝ) :
    ∑ j, X j * Function.update ξ j0 x j = ∑ j, X j * ξ j + X j0 * (x - ξ j0) := by
  have : ∀ j, X j * Function.update ξ j0 x j = X j * ξ j + (if j = j0 then X j * (x - ξ j0) else 0) := fun j => by
    by_cases h' : j = j0
    · subst h'
      simp
      ring
    · simp [h']
  simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

lemma stdPi_lin_null (hX : ∃ j, X j ≠ 0) : stdPi a {ξ | ∑ j, X j * ξ j = 0} = 0 := by
  obtain ⟨j0, hj0⟩ := hX
  refine stdPi_zero_null_of_affine j0 (Finset.measurable_sum _ fun j _ => measurable_const.mul
    (measurable_pi_apply j)) fun ξ => ⟨X j0, ∑ j, X j * ξ j - X j0 * ξ j0, hj0, fun x => ?_⟩
  rw [lin_update_slope]
  ring

include hX hXd hm hind hℓ in
/-- **The zero set of a form with coefficients reading only the first d coordinates is null**: α(ξ) − Σ_r h_r(ξ)
    Σ_i ℓ_ri ξ_i, α a nonzero linear form of the first d coordinates, the h_r functions of the first d coordinates,
    the ℓ_r supported on the others. -/
theorem stdPi_form_null : stdPi a {ξ | formF R X h ℓ ξ = 0} = 0 := by
  have hsub : {ξ | formF R X h ℓ ξ = 0} ⊆ {ξ | ∑ j, X j * ξ j = 0} ∪
      ⋃ i : Fin a, {ξ | formF R X h ℓ ξ = 0 ∧ formB R h ℓ i ξ ≠ 0} := by
    intro ξ hξ
    by_cases hall : ∀ i, formB R h ℓ i ξ = 0
    · left
      simpa [formF, hall] using hξ
    · right
      push Not at hall
      obtain ⟨i, hi⟩ := hall
      exact Set.mem_iUnion.2 ⟨i, hξ, hi⟩
  refine measure_mono_null hsub (measure_union_null (stdPi_lin_null hX) (measure_iUnion_null fun i => ?_))
  by_cases hi : i.val < d
  · convert measure_empty (μ := stdPi a)
    ext ξ
    simp [formB_zero hℓ hi]
  · have hi' : d ≤ i.val := not_lt.1 hi
    refine stdPi_null_of_affine i ((measurable_formF hm (X := X) (ℓ := ℓ)) (measurableSet_singleton 0)
      |>.inter ((measurable_formB hm i) (measurableSet_singleton 0)).compl) fun ξ => ?_
    by_cases hb : formB R h ℓ i ξ = 0
    · refine ⟨1, 0, one_ne_zero, fun x hx => ?_⟩
      exact absurd (by simpa [formB_update hind hi'] using hx.2) (by simpa using hb)
    · refine ⟨-formB R h ℓ i ξ, formF R X h ℓ ξ + formB R h ℓ i ξ * ξ i, neg_ne_zero.2 hb, fun x hx => ?_⟩
      have : formF R X h ℓ (Function.update ξ i x) = 0 := hx.1
      rw [formF_update hind hXd hi'] at this
      linarith

include hX hXd hm hind hℓ in
/-- The positivity version of `stdPi_form_null`: the form is positive with positive probability. -/
theorem stdPi_form_pos : stdPi a {ξ | 0 < formF R X h ℓ ξ} ≠ 0 := by
  intro h0
  have hS : MeasurableSet {ξ | 0 < formF R X h ℓ ξ} :=
    measurableSet_lt measurable_const (measurable_formF hm)
  have hA : ∀ i : Fin a, stdPi a {ξ | formB R h ℓ i ξ ≠ 0} = 0 := by
    intro i
    by_cases hi : i.val < d
    · convert measure_empty (μ := stdPi a)
      ext ξ
      simp [formB_zero hℓ hi]
    · have hi' : d ≤ i.val := not_lt.1 hi
      by_contra hpos
      refine stdPi_pos_of_sections i hS ((measurable_formB hm i) (measurableSet_singleton 0)).compl
        (fun ξ x => by simp [formB_update hind hi']) hpos (fun ξ hξ => ?_) h0
      have hb : formB R h ℓ i ξ ≠ 0 := hξ
      have : {x : ℝ | Function.update ξ i x ∈ {ξ | 0 < formF R X h ℓ ξ}}
          = {x : ℝ | 0 < -formB R h ℓ i ξ * x + (formF R X h ℓ ξ + formB R h ℓ i ξ * ξ i)} := by
        ext x
        simp only [Set.mem_ofPred_eq, formF_update hind hXd hi']
        constructor <;> intro h <;> linarith
      rw [this]
      exact volume_affine_pos_ne (neg_ne_zero.2 hb)
  obtain ⟨j0, hj0⟩ := hX
  have hlin : stdPi a {ξ | 0 < ∑ j, X j * ξ j} ≠ 0 := by
    refine stdPi_pos_of_sections j0 (measurableSet_lt measurable_const (Finset.measurable_sum _ fun j _ =>
      measurable_const.mul (measurable_pi_apply j))) MeasurableSet.univ (fun _ _ => by simp)
      (by simp) fun ξ _ => ?_
    have : {x : ℝ | Function.update ξ j0 x ∈ {ξ | 0 < ∑ j, X j * ξ j}}
        = {x : ℝ | 0 < X j0 * x + (∑ j, X j * ξ j - X j0 * ξ j0)} := by
      ext x
      simp only [Set.mem_ofPred_eq, lin_update_slope]
      constructor <;> intro h <;> linarith
    rw [this]
    exact volume_affine_pos_ne hj0
  refine hlin (measure_mono_null (fun ξ hξ => ?_) (measure_union_null h0 (measure_iUnion_null hA)))
  by_cases hall : ∀ i, formB R h ℓ i ξ = 0
  · left
    have : 0 < ∑ j, X j * ξ j := hξ
    show 0 < formF R X h ℓ ξ
    simpa [formF, hall] using this
  · right
    push Not at hall
    obtain ⟨i, hi⟩ := hall
    exact Set.mem_iUnion.2 ⟨i, hi⟩

/-- **The zero set of E(ξ) + ξ_d B(ξ) is null** when the linear form E is nonzero, does not read ξ_d, and B does
    not depend on ξ_d. -/
theorem stdPi_lin_add_null {e : Fin a → ℝ} (he : ∃ i, e i ≠ 0) (j : Fin a) (hej : e j = 0) {B : (Fin a → ℝ) → ℝ}
    (hB : Measurable B) (hBj : ∀ ξ x, B (Function.update ξ j x) = B ξ) :
    stdPi a {ξ | ∑ i, e i * ξ i + ξ j * B ξ = 0} = 0 := by
  have hsub : {ξ | ∑ i, e i * ξ i + ξ j * B ξ = 0} ⊆ {ξ | ∑ i, e i * ξ i = 0} ∪
      {ξ | ∑ i, e i * ξ i + ξ j * B ξ = 0 ∧ B ξ ≠ 0} := fun ξ hξ => by
    by_cases hb : B ξ = 0
    · left
      simpa [hb] using hξ
    · exact Or.inr ⟨hξ, hb⟩
  refine measure_mono_null hsub (measure_union_null (stdPi_lin_null he) ?_)
  refine stdPi_null_of_affine j (((Finset.measurable_sum _ fun i _ => measurable_const.mul (measurable_pi_apply i)).add
    ((measurable_pi_apply j).mul hB)) (measurableSet_singleton 0) |>.inter (hB (measurableSet_singleton 0)).compl)
    fun ξ => ?_
  by_cases hb : B ξ = 0
  · refine ⟨1, 0, one_ne_zero, fun x hx => absurd (by simpa [hBj] using hx.2) (by simpa using hb)⟩
  · refine ⟨B ξ, ∑ i, e i * ξ i, hb, fun x hx => ?_⟩
    have h1 : ∑ i, e i * Function.update ξ j x i + Function.update ξ j x j * B (Function.update ξ j x) = 0 := hx.1
    rw [lin_update_slope, hBj] at h1
    simp only [Function.update_self, hej] at h1
    linarith

end FormsNull

/-! ### Functions of the form ξ_j · G with G independent of ξ_j -/

section DG

variable {a : ℕ} (j : Fin a)

/-- F(ξ) = ξ_j G(ξ) with G a measurable function of polynomial growth that does not depend on ξ_j. -/
def IsDG (F : (Fin a → ℝ) → ℝ) : Prop :=
  ∃ G : (Fin a → ℝ) → ℝ, PB G ∧ (∀ ξ x, G (Function.update ξ j x) = G ξ) ∧ ∀ ξ, F ξ = ξ j * G ξ

variable {j}

lemma IsDG.zero : IsDG j (fun _ => 0) := ⟨fun _ => 0, PB.const 0, fun _ _ => rfl, fun ξ => by simp⟩

lemma IsDG.mul_const {F : (Fin a → ℝ) → ℝ} (hF : IsDG j F) (r : ℝ) : IsDG j (fun ξ => r * F ξ) := by
  obtain ⟨G, hG, hI, he⟩ := hF
  exact ⟨fun ξ => r * G ξ, (PB.const r).mul hG, fun ξ x => by simp only [hI], fun ξ => by simp only [he]; ring⟩

lemma IsDG.add {F F' : (Fin a → ℝ) → ℝ} (hF : IsDG j F) (hF' : IsDG j F') : IsDG j (fun ξ => F ξ + F' ξ) := by
  obtain ⟨G, hG, hI, he⟩ := hF
  obtain ⟨G', hG', hI', he'⟩ := hF'
  exact ⟨fun ξ => G ξ + G' ξ, hG.add hG', fun ξ x => by simp only [hI, hI'], fun ξ => by simp only [he, he']; ring⟩

lemma IsDG.sub {F F' : (Fin a → ℝ) → ℝ} (hF : IsDG j F) (hF' : IsDG j F') : IsDG j (fun ξ => F ξ - F' ξ) := by
  have := hF.add (hF'.mul_const (-1))
  simpa [sub_eq_add_neg] using this

lemma IsDG.ite (p : Prop) [Decidable p] {F : (Fin a → ℝ) → ℝ} (hF : p → IsDG j F) :
    IsDG j (fun ξ => if p then F ξ else 0) := by
  by_cases hp : p
  · simpa [hp] using hF hp
  · simpa [hp] using IsDG.zero (j := j)

lemma IsDG.sum {ι : Type*} (S : Finset ι) {F : ι → (Fin a → ℝ) → ℝ} (hF : ∀ i ∈ S, IsDG j (F i)) :
    IsDG j (fun ξ => ∑ i ∈ S, F i ξ) := by
  classical
  have : ∀ i, ∃ G : (Fin a → ℝ) → ℝ, i ∈ S → (PB G ∧ (∀ ξ x, G (Function.update ξ j x) = G ξ) ∧
      ∀ ξ, F i ξ = ξ j * G ξ) := fun i => by
    by_cases hi : i ∈ S
    · obtain ⟨G, h⟩ := hF i hi
      exact ⟨G, fun _ => h⟩
    · exact ⟨fun _ => 0, fun h => absurd h hi⟩
  choose G hG using this
  refine ⟨fun ξ => ∑ i ∈ S, G i ξ, PB.finset_sum S fun i hi => (hG i hi).1,
    fun ξ x => Finset.sum_congr rfl fun i hi => (hG i hi).2.1 ξ x, fun ξ => ?_⟩
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i hi => (hG i hi).2.2 ξ

/-- E[ξ_t F] = 0 for t ≠ j when F = ξ_j G: independence of ξ_j (Gaussian, centred). -/
lemma IsDG.integral_coord_mul {F : (Fin a → ℝ) → ℝ} (hF : IsDG j F) {t : Fin a} (ht : t ≠ j) :
    ∫ ξ, ξ t * F ξ ∂(stdPi a) = 0 := by
  obtain ⟨G, hG, hI, he⟩ := hF
  have : ∀ ξ, ξ t * F ξ = ξ j * (ξ t * G ξ) := fun ξ => by rw [he]; ring
  simp_rw [this]
  exact integral_coord_mul_eq_zero_pb j ((PB.coord t).mul hG) fun ξ x => by
    rw [Function.update_of_ne ht, hI]

end DG

/-! ### The limit row map as a linear form plus the Ż terms -/

section Split

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {u : ℕ}

/-- The coefficient of the row coordinate i in G-var k when the Ż terms are left out. -/
def ecf (θ : ParG u) (k i : ℕ) : ℝ :=
  if i < k then (if cls mat tr i = cls mat tr k then pg θ 0 k i * (pg θ 3 i i * pg θ 0 i i) else 0)
  else if i = k then pg θ 0 k k else 0

/-- The Ż terms of G-var k: those of the revealed columns of its earlier uses and its own. -/
def dterm (θ : ParG u) (S : Fin u → Fin 2 → ℝ) (k : ℕ) : ℝ :=
  (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s *
      ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then pg θ 2 s t * sg S 1 t else 0) else 0)
    + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 k t * sg S 1 t else 0

lemma sum_ecf (θ : ParG u) {k : ℕ} (hk : k < u) (ξ : Fin u → ℝ) :
    ∑ i : Fin u, ecf mat tr θ k i * ξ i = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
      pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * eg ξ s)) else 0) + pg θ 0 k k * eg ξ k := by
  have h1 : ∑ i : Fin u, ecf mat tr θ k i * ξ i = ∑ i ∈ Finset.range u, ecf mat tr θ k i * eg ξ i := by
    rw [← Fin.sum_univ_eq_sum_range (fun i => ecf mat tr θ k i * eg ξ i) u]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [eg_apply ξ i.isLt]
  rw [h1, ← Finset.sum_subset (Finset.range_mono (Nat.succ_le_of_lt hk)) (fun i _ hi => by
      have : ¬ i ≤ k := by simpa [Nat.lt_succ_iff] using hi
      simp [ecf, show ¬ i < k by omega, show ¬ i = k by omega]),
    Finset.sum_range_succ, ← Fin.sum_univ_eq_sum_range (fun i => ecf mat tr θ k i * eg ξ i) k]
  simp only [ecf, lt_irrefl, ite_false, ite_true]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [s.isLt, ite_true]
  split_ifs <;> ring

variable {mat tr σ φ}

lemma zG_split (θ : ParG u) (hθ1 : ∀ s t, pg θ 1 s t = 0) {k : ℕ} (hk : k < u) (ξ : Fin u → ℝ) :
    zG mat tr σ φ u θ ξ ⟨k, hk⟩
      = ∑ i : Fin u, ecf mat tr θ k i * ξ i + dterm mat tr θ (stG mat tr σ φ u θ ξ) k := by
  have haR : ∀ {m : ℕ} (S : Fin m → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ), aRow mat tr θ S e s = e s := by
    intro m S e s
    simp [aRow, hθ1]
  rw [zG_rec mat tr σ φ hk, sum_ecf mat tr θ hk]
  simp only [gamRow, haR, dterm]
  have hs : (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s *
        (pg θ 0 s s * eg ξ s + ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then
          pg θ 2 s t * sg (stG mat tr σ φ u θ ξ) 1 t else 0)) else 0)
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s * (pg θ 0 s s * eg ξ s))
          else 0) + ∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * (pg θ 3 s s *
        ∑ t : Fin s, if cls mat tr t = oppClass mat tr s then pg θ 2 s t * sg (stG mat tr σ φ u θ ξ) 1 t else 0)
          else 0 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs <;> ring
  rw [hs]
  ring

lemma dterm_zero (θ : ParG u) (S : Fin u → Fin 2 → ℝ) {k : ℕ}
    (hc : ∀ s ≤ k, cls mat tr s = cls mat tr k → ∀ t < s, cls mat tr t = oppClass mat tr s → pg θ 2 s t = 0) :
    dterm mat tr θ S k = 0 := by
  unfold dterm
  rw [Finset.sum_eq_zero (fun s _ => ?_), Finset.sum_eq_zero (fun t _ => ?_), add_zero]
  · split_ifs with ht
    · rw [hc k le_rfl rfl t t.isLt ht, zero_mul]
    · rfl
  · split_ifs with hs
    · rw [Finset.sum_eq_zero (fun t _ => ?_), mul_zero, mul_zero]
      split_ifs with ht
      · rw [hc s s.isLt.le hs t t.isLt ht, zero_mul]
      · rfl
    · rfl

lemma isDG_dterm {j : Fin u} (θ : ParG u) (k : ℕ)
    (hD : ∀ t < k, cls mat tr t = oppClass mat tr k → IsDG j (fun ξ => sg (stG mat tr σ φ u θ ξ) 1 t)) :
    IsDG j (fun ξ => dterm mat tr θ (stG mat tr σ φ u θ ξ) k) := by
  unfold dterm
  refine IsDG.add (IsDG.sum _ fun (s : Fin k) _ => IsDG.ite _ fun hs => IsDG.mul_const (IsDG.mul_const
    (IsDG.sum _ fun (t : Fin s) _ => IsDG.ite _ fun ht => IsDG.mul_const (hD t (t.isLt.trans s.isLt) ?_) _) _) _)
    (IsDG.sum _ fun (t : Fin k) _ => IsDG.ite _ fun ht => IsDG.mul_const (hD t t.isLt ht) _)
  rwa [← oppClass_eq_of_cls mat tr hs]

end Split

end TensorEngine.Programs.GenX.NonSmooth
