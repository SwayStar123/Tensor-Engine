/- Structural facts about the real-ratio recursion: stages extend each other, rows read only their prefix, the
   hat covariance is positive semidefinite, the first k hats of a later stage have stage k's law, and only the
   ratios of ρ matter. -/
import TensorEngine.Proofs.VardimReal.RealRowLip

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

theorem Spec.stage_cov_of_le {k T : ℕ} (hk : k ≤ T) {i j : ℕ} (hi : i < k) (hj : j < k) :
    (S.stage ρ T).cov i j = (S.stage ρ k).cov i j := by
  induction T, hk using Nat.le_induction with
  | base => rfl
  | succ T hT ih =>
    rw [← ih]
    have h1 : ¬ (i = T ∧ j ≤ T) := fun h => by omega
    have h2 : ¬ (j = T ∧ i ≤ T) := fun h => by omega
    simp [Spec.stage, Stage.step, h1, h2]

theorem Spec.stage_coef_of_le {k T : ℕ} (hk : k ≤ T) {i : ℕ} (hi : i < k) (j : ℕ) :
    (S.stage ρ T).coef i j = (S.stage ρ k).coef i j := by
  induction T, hk using Nat.le_induction with
  | base => rfl
  | succ T hT ih =>
    rw [← ih]
    have h1 : i ≠ T := by omega
    simp [Spec.stage, Stage.step, h1]

theorem Spec.row_congr {a a' : ℕ → ℕ → ℝ} {h h' : ℕ → ℝ} {k : ℕ}
    (ha : ∀ i < k, ∀ j, a i j = a' i j) (hh : ∀ i < k, h i = h' i) : S.row a h k = S.row a' h' k := by
  induction k with
  | zero => exact Subsingleton.elim _ _
  | succ k ih =>
    have hrow := ih (fun i hi => ha i (by omega)) (fun i hi => hh i (by omega))
    simp only [Spec.row, hrow, ha k (by omega), hh k (by omega)]

theorem Spec.row_castLE (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) {k k' : ℕ} (hk : k ≤ k') (t : Fin k) :
    S.row a h k' (Fin.castLE hk t) = S.row a h k t := by
  induction k', hk using Nat.le_induction with
  | base => rfl
  | succ k' hk' ih =>
    have : Fin.castLE (hk'.trans (Nat.le_succ k')) t = Fin.castSucc (Fin.castLE hk' t) := rfl
    rw [this, Spec.row, Fin.snoc_castSucc, ih]

lemma Spec.rowInput_row_of_le (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) {i m : ℕ} (hi : i ≤ m) :
    S.rowInput (S.row a h m) i = S.rowInput (S.row a h i) i := by
  have key : ∀ t : Fin i,
      (if hh : t.val < m then (if S.outputClass t = S.inputClass i then S.row a h m ⟨t, hh⟩ else 0) else 0) =
      (if hh : t.val < i then (if S.outputClass t = S.inputClass i then S.row a h i ⟨t, hh⟩ else 0) else 0) := by
    intro t
    have h1 : t.val < m := lt_of_lt_of_le t.isLt hi
    simp only [h1, t.isLt, dite_true]
    rw [show (⟨t.val, h1⟩ : Fin m) = Fin.castLE hi t from rfl, S.row_castLE a h hi t]
  unfold Spec.rowInput
  rw [funext key]

/-- Entry (i, j) of the covariance of stage T, written at the stage m = max i j < T where it was set. -/
lemma Spec.cov_eq {T m i j : ℕ} (hmT : m < T) (hi : i ≤ m) (hj : j ≤ m) (hij : i = m ∨ j = m) :
    (S.stage ρ T).cov i j = if S.sameClass i j then S.hatScale ρ i * (S.stage ρ m).expect m
      (fun h => S.rowInput (S.row (S.stage ρ T).coef h i) i * S.rowInput (S.row (S.stage ρ T).coef h j) j)
      else 0 := by
  have hX : ∀ (i : ℕ), i ≤ m → ∀ h, S.rowInput (S.row (S.stage ρ m).coef h m) i =
      S.rowInput (S.row (S.stage ρ T).coef h i) i := fun i hi h => by
    rw [Spec.rowInput_row_of_le S _ h hi]
    rw [S.row_congr (a' := (S.stage ρ T).coef) (h' := h) (fun i' hi' j => ?_) (fun _ _ => rfl)]
    exact (S.stage_coef_of_le ρ hmT.le (by omega) j).symm
  have hc : (i = m ∧ j ≤ m) ∨ (j = m ∧ i ≤ m) := by omega
  rw [S.stage_cov_of_le ρ (k := m + 1) hmT (by omega) (by omega)]
  simp only [Spec.stage, Stage.step, Stage.input, hc, ite_true, Stage.expect, hX i hi, hX j hj]

theorem Spec.stage_posSemidef {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    {k : ℕ} (hk : k ≤ T) : ((S.stage ρ k).hatCov k).PosSemidef := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    cases k with
    | zero =>
      refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun x => by simp
      ext i
      exact i.elim0
    | succ k =>
      have hkT : k < T := hk
      set μ := multivariateGaussian 0 ((S.stage ρ k).hatCov k) with hμ
      set X : ℕ → EuclideanSpace ℝ (Fin k) → ℝ := fun i h =>
        S.rowInput (S.row (S.stage ρ (k + 1)).coef (padHats h) i) i with hX
      have hmem : ∀ i ≤ k, Continuous (X i) ∧ MemLp (X i) 2 μ := fun i hi => by
        obtain ⟨K, e, hX⟩ := S.exists_prefixPL_rowInput P (S.stage ρ (k + 1)).coef (k := i) (i := i)
          (by omega) le_rfl (by omega)
        exact ⟨hX.continuous k, hX.memLp_gaussian μ⟩
      have hmarg : ∀ i j m, i ≤ m → j ≤ m → m ≤ k →
          (S.stage ρ m).expect m (fun h => S.rowInput (S.row (S.stage ρ (k + 1)).coef h i) i *
            S.rowInput (S.row (S.stage ρ (k + 1)).coef h j) j) = ∫ h, X i h * X j h ∂μ := by
        intro i j m hi hj hm
        refine (integral_trunc hm (ih k (by omega) (by omega)) (ih m (by omega) (by omega)) ?_
          (fun h => S.rowInput (S.row (S.stage ρ (k + 1)).coef h i) i *
            S.rowInput (S.row (S.stage ρ (k + 1)).coef h j) j) ?_ ?_).symm
        · intro a b
          simp [Stage.hatCov, S.stage_cov_of_le ρ hm a.isLt b.isLt]
        · intro h h' hh
          have hrow : ∀ i ≤ m, S.rowInput (S.row (S.stage ρ (k + 1)).coef h i) i =
              S.rowInput (S.row (S.stage ρ (k + 1)).coef h' i) i := fun i hi =>
            by rw [S.row_congr (a' := (S.stage ρ (k + 1)).coef) (h' := h') (fun _ _ _ => rfl)
              (fun i' hi' => hh i' (by omega))]
          rw [hrow i hi, hrow j hj]
        · have hc : ∀ i ≤ m, Continuous fun h : EuclideanSpace ℝ (Fin m) =>
              S.rowInput (S.row (S.stage ρ (k + 1)).coef (padHats h) i) i := fun i hi => by
            obtain ⟨K, e, hX⟩ := S.exists_prefixPL_rowInput P (S.stage ρ (k + 1)).coef (k := i)
              (i := i) (by omega) le_rfl (by omega)
            exact hX.continuous m
          exact ((hc i hi).mul (hc j hj)).aestronglyMeasurable
      have hentry : (S.stage ρ (k + 1)).hatCov (k + 1) = Matrix.of fun i j : Fin (k + 1) =>
          if (S.mat i, S.tr i) = (S.mat j, S.tr j) then
            (fun q : Fin S.M × Bool => ρ (if q.2 then S.target q.1 else S.source q.1) / ρ (S.source q.1))
              (S.mat i, S.tr i) * ∫ h, X i h * X j h ∂μ else 0 := by
        ext i j
        have hm : max i.val j.val ≤ k := by omega
        rw [Stage.hatCov, Matrix.of_apply, Matrix.of_apply,
          Spec.cov_eq S ρ (m := max i.val j.val) (by omega) (le_max_left _ _) (le_max_right _ _)
            (by omega), Stage.expect]
        simp only [Spec.sameClass, Prod.mk.injEq]
        rw [← hmarg i j (max i.val j.val) (le_max_left _ _) (le_max_right _ _) hm]
        rfl
      rw [hentry]
      exact posSemidef_gram (fun i : Fin (k + 1) => (S.mat i, S.tr i))
        (fun q : Fin S.M × Bool => ρ (if q.2 then S.target q.1 else S.source q.1) / ρ (S.source q.1))
        (fun q => div_nonneg (hρ _).le (hρ _).le) (fun i => X i)
        fun i j => (hmem i (by omega)).2.integrable_mul (hmem j (by omega)).2

/-- The first k hats of stage T have the law of stage k's hats. -/
theorem Spec.expect_stage_of_le {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    {k : ℕ} (hk : k ≤ T) (f : (ℕ → ℝ) → ℝ) (hf : ∀ h h', (∀ i < k, h i = h' i) → f h = f h')
    (hm : AEStronglyMeasurable (fun h : EuclideanSpace ℝ (Fin k) => f (padHats h))
      (multivariateGaussian 0 ((S.stage ρ k).hatCov k))) :
    (S.stage ρ T).expect T f = (S.stage ρ k).expect k f :=
  integral_trunc hk (S.stage_posSemidef ρ P hρ le_rfl) (S.stage_posSemidef ρ P hρ hk)
    (fun a b => by simp [Stage.hatCov, S.stage_cov_of_le ρ hk a.isLt b.isLt]) f hf hm

/-- Only the ratios of ρ enter the recursion. -/
theorem Spec.stage_smul {κ : ℝ} (hκ : κ ≠ 0) (k : ℕ) : S.stage (fun c => κ * ρ c) k = S.stage ρ k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [Spec.stage, ih, Stage.step, Stage.coefVec, Spec.aspect, Spec.hatScale, mul_div_mul_left _ _ hκ]

theorem Spec.realLimit_smul {κ : ℝ} (hκ : κ ≠ 0) {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) :
    S.realLimit (fun c => κ * ρ c) c ψ = S.realLimit ρ c ψ := by
  unfold Spec.realLimit Spec.realRow
  simp only [S.stage_smul ρ hκ]

/-- The limit reads only the matrix data and the inputs `σ_i φ_i(0, ·)`, `i < k`: changing the nonlinearities
    elsewhere and the moment maps leaves it unchanged. -/
theorem Spec.realLimit_congr_input (φ' ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {k : ℕ}
    (h : ∀ i < k, ∀ u, S.σ i * φ' i 0 u = S.σ i * S.φ i 0 u) (c : C) (f : (Fin k → ℝ) → ℝ) :
    ({ S with φ := φ', ψ := ψ' } : Spec C).realLimit ρ c f = S.realLimit ρ c f := by
  set S' : Spec C := { S with φ := φ', ψ := ψ' }
  have hinput {n i : ℕ} (hi : i < k) (z : Fin n → ℝ) : S'.rowInput z i = S.rowInput z i := h i hi _
  -- With the coefficients fixed, snoc uses only inputs from the preceding row.
  have hrow (q : ℕ → ℕ → ℝ) (x : ℕ → ℝ) (n : ℕ) (hn : n ≤ k) : S'.row q x n = S.row q x n := by
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn' : n ≤ k := (Nat.le_succ n).trans hn
      have ht (i : Fin n) := hinput (i.isLt.trans_le hn') (S.row q x n)
      simp only [Spec.row, ih hn', ht]
  have hstage (n : ℕ) (hn : n ≤ k) : S'.stage ρ n = S.stage ρ n := by
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn' : n ≤ k := (Nat.le_succ n).trans hn
      let st := S.stage ρ n
      simp only [Spec.stage, ih hn']
      change st.step S' ρ n = st.step S ρ n
      have hx (i : ℕ) (hi : i ≤ n) : st.input S' n i = st.input S n i := by
        funext x
        rw [Stage.input, hrow st.coef x n hn']
        exact hinput (hi.trans_lt hn) _
      -- The two fits use the same reverse Gram matrix and cross moments, including at singular stages.
      have hg : st.gram S' n = st.gram S n := by
        ext i j
        simp only [Stage.gram, Matrix.of_apply, hx i i.isLt.le, hx j j.isLt.le]
        rfl
      have hb : st.cross S' n = st.cross S n := by
        funext i
        simp only [Stage.cross, hx n le_rfl]
        rfl
      have hq : st.coefVec S' ρ n = st.coefVec S ρ n := by
        simp only [Stage.coefVec, hg, hb]
        rfl
      unfold Stage.step
      apply congrArg₂ Stage.mk
      · funext i j
        by_cases hij : (i = n ∧ j ≤ n) ∨ (j = n ∧ i ≤ n)
        · obtain ⟨hi, hj⟩ : i ≤ n ∧ j ≤ n := by
            rcases hij with ⟨rfl, hj⟩ | ⟨rfl, hi⟩
            · exact ⟨le_rfl, hj⟩
            · exact ⟨hi, le_rfl⟩
          simp only [ite_eq_left hij, hx i hi, hx j hj]
          rfl
        · simp only [ite_eq_right hij]
      · funext i j
        simp only [hq]
  -- Both the Gaussian measure and the tested class row now agree pointwise.
  unfold Spec.realLimit
  rw [hstage k le_rfl]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  apply congrArg f
  funext i
  change (if S.outputClass i = c then S'.row (S'.stage ρ k).coef (padHats x) k i else 0) =
    (if S.outputClass i = c then S.row (S.stage ρ k).coef (padHats x) k i else 0)
  rw [hstage k le_rfl, hrow _ _ k le_rfl]

#print axioms Spec.stage_posSemidef
#print axioms Spec.realLimit_congr_input
#print axioms Spec.realLimit_smul

end TensorEngine.VardimReal
