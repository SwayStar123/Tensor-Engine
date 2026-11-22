import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Combinatorics.Enumerative.Catalan.Basic
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.General.X.MZdotId
import TensorEngine.Proofs.ProgramsModes.Mean
import TensorEngine.Proofs.TPCor.RMT.Moments

open Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

def semicircleLaw : Measure ℝ :=
  volume.withDensity fun x : ℝ => ENNReal.ofReal (Real.sqrt (4 - x ^ 2) / (2 * Real.pi))

def semicircleMoment (k : ℕ) : ℝ := if k % 2 = 0 then (catalan (k / 2) : ℝ) else 0

def goe {n : ℕ} (G : Square n) : Square n :=
  let W := (Real.sqrt 2)⁻¹ • G
  W + W.conjTranspose

theorem goe_hermitian {n : ℕ} (G : Square n) : (goe G).IsHermitian :=
  Matrix.isHermitian_add_transpose_self _

def powerRead {k : ℕ} (t : ℕ) (u : Fin k → ℝ) : ℝ :=
  if t = 0 then Programs.eg u 0 else Programs.eg u (2 * t - 1) + Programs.eg u (2 * t)

/-- Register zero is a fresh probe and each subsequent pair uses opposite orientations [S:59–64]. -/
def goeProgram (t : ℕ) :=
  ProgramsModes.momentFreeRowModel
    (fun k => if k = 0 then (0 : Fin 2) else 1)
    (fun k => decide (0 < k ∧ k % 2 = 0))
    (fun k => if k = 0 then 1 else (Real.sqrt 2)⁻¹)
    (fun k u => if k = 0 then 1 else powerRead ((k - 1) / 2) u) (2 * t + 1)

def goeLimit (t : ℕ) : ℝ :=
  (goeProgram t).expectation (fun u => Programs.eg u 0 * powerRead t u)

/-- The two-register implementation executes the power probe exactly [S:51–64]. -/
theorem goe_program_power (t n : ℕ) (G : Programs.Idx 2 n → ℝ) (i : Fin n) :
    let D := goeProgram t
    let A := goe (gaussianFamily G 1)
    let z := (goeProgram 0).row n G
    powerRead t (D.row n G i) = ((A ^ t).mulVec (fun j => Programs.eg (z j) 0)) i := by
  sorry

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- Conditional mean convergence in the probe variable gives the trace limit [S:150–161]. -/
theorem goe_trace_to_program (X : SquareDraw P 1) (t : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (goe (X.weight n ω 0) ^ t)) (goeLimit t) := by
  sorry

def GoeRecurrence (b : ℕ → ℕ → ℝ) : Prop :=
  (∀ t, b t t = 1) ∧ ∀ t r, r ≤ t →
    b (t + 1) r = ∑ s : Fin t, if r ≤ (s : ℕ) then b s r * b t ((s : ℕ) + 1) else 0

/-- In a convolution of two moments only pairs of even gaps contribute. -/
private lemma semicircleMoment_convolution (n : ℕ) :
    (∑ j ∈ Finset.range n, semicircleMoment j * semicircleMoment (n - 1 - j)) =
      semicircleMoment (n + 1) := by
  classical
  by_cases hn : n % 2 = 0
  · rw [show semicircleMoment (n + 1) = 0 by
      simp [semicircleMoment, show (n + 1) % 2 ≠ 0 by omega]]
    apply Finset.sum_eq_zero
    intro j hj
    have hjn := Finset.mem_range.mp hj
    by_cases he : j % 2 = 0
    · simp [semicircleMoment, show (n - 1 - j) % 2 ≠ 0 by omega]
    · simp [semicircleMoment, he]
  · let m := n / 2
    have hn' : n = 2 * m + 1 := by
      dsimp [m]
      omega
    let E := (Finset.range (m + 1)).image (fun j : ℕ => 2 * j)
    have hE : E ⊆ Finset.range n := by
      intro j hj
      obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hj
      have := Finset.mem_range.mp hi
      exact Finset.mem_range.mpr (by omega)
    calc
      _ = ∑ j ∈ E, semicircleMoment j * semicircleMoment (n - 1 - j) := by
        symm
        apply Finset.sum_subset hE
        intro j hj hjE
        have hjn := Finset.mem_range.mp hj
        have ho : j % 2 ≠ 0 := by
          intro he
          apply hjE
          exact Finset.mem_image.mpr ⟨j / 2, Finset.mem_range.mpr (by omega), by omega⟩
        simp [semicircleMoment, ho]
      _ = ∑ j ∈ Finset.range (m + 1), (catalan j : ℝ) * catalan (m - j) := by
        dsimp only [E]
        have hinj : Function.Injective (fun j : ℕ => 2 * j) := by
          intro a b hab
          omega
        rw [Finset.sum_image (fun _ _ _ _ h => hinj h)]
        apply Finset.sum_congr rfl
        intro j hj
        have := Finset.mem_range.mp hj
        have hd : n - 1 - 2 * j = 2 * (m - j) := by omega
        simp [hd, semicircleMoment]
      _ = semicircleMoment (n + 1) := by
        have h := congrArg (fun z : ℕ => (z : ℝ)) (catalan_succ m)
        rw [Fin.sum_univ_eq_sum_range (fun i => catalan i * catalan (m - i))] at h
        simpa [semicircleMoment, show (n + 1) % 2 = 0 by omega,
          show (n + 1) / 2 = m + 1 by omega] using h.symm

/-- The shifted convolution includes the empty sum at r = t omitted in [S:200]. -/
private lemma semicircleMoment_goeRecurrence :
    GoeRecurrence (fun t r => semicircleMoment (t - r)) := by
  refine ⟨fun t => by simp [semicircleMoment], ?_⟩
  intro t r hr
  let f (s : ℕ) := if r ≤ s then
    semicircleMoment (s - r) * semicircleMoment (t - (s + 1)) else 0
  change semicircleMoment (t + 1 - r) = ∑ s : Fin t, f s
  rw [Fin.sum_univ_eq_sum_range f]
  have hfirst : ∑ s ∈ Finset.range r, f s = 0 :=
    Finset.sum_eq_zero fun s hs => if_neg (Nat.not_le.mpr (Finset.mem_range.mp hs))
  calc
    _ = ∑ j ∈ Finset.range (t - r),
        semicircleMoment j * semicircleMoment (t - r - 1 - j) := by
      rw [semicircleMoment_convolution, show t + 1 - r = t - r + 1 by omega]
    _ = ∑ j ∈ Finset.range (t - r), f (r + j) := by
      apply Finset.sum_congr rfl
      intro j _
      simp [f, show t - (r + j + 1) = t - r - 1 - j by omega]
    _ = ∑ s ∈ Finset.range t, f s := by
      simpa only [hfirst, zero_add, Nat.add_sub_of_le hr] using
        (Finset.sum_range_add f r (t - r)).symm

private abbrev goeMat (k : ℕ) : Fin 2 := if k = 0 then 0 else 1
private abbrev goeTr (k : ℕ) := decide (0 < k ∧ k % 2 = 0)
private abbrev goeScale (k : ℕ) : ℝ := if k = 0 then 1 else (Real.sqrt 2)⁻¹
private abbrev goePhi (k : ℕ) (u : Fin k → ℝ) := if k = 0 then 1 else powerRead ((k - 1) / 2) u

open Programs in
/-- The affine instructions satisfy the row regularity used in the hat identification. -/
private lemma goePhi_pl (k : ℕ) : ∃ L p, Limits.PseudoLipschitz (goePhi k) L p := by
  by_cases hk : k = 0
  · exact ⟨0, 0, fun u v => by simp [goePhi, hk]⟩
  · have he (j : ℕ) : GenX.Plx (fun u : Fin k → ℝ => eg u j) := locPL_eg j
    by_cases ht : (k - 1) / 2 = 0
    · simpa only [goePhi, if_neg hk, powerRead, if_pos ht] using (he 0).pl
    · simpa only [goePhi, if_neg hk, powerRead, if_neg ht] using
        ((he (2 * ((k - 1) / 2) - 1)).add (he (2 * ((k - 1) / 2)))).pl

/-- Every positive power has two hats with the same coefficient. -/
private def hatCoeff (t j : ℕ) : ℝ :=
  if j ≤ 2 * t then semicircleMoment (t - (j + 1) / 2) else 0

/-- Coefficient matching also covers the seed and the two newly created hats. -/
private lemma hatCoeff_step (t j : ℕ) :
    hatCoeff (t + 1) j = ((if j = 2 * t + 1 then 1 else 0) +
      (if j = 2 * t + 2 then 1 else 0)) +
      ∑ s : Fin t, semicircleMoment (t - (s.val + 1)) * hatCoeff s j := by
  by_cases hj : j ≤ 2 * t
  · have hr : (j + 1) / 2 ≤ t := by omega
    simp only [hatCoeff, if_pos (show j ≤ 2 * (t + 1) by omega),
      if_neg (show j ≠ 2 * t + 1 by omega), if_neg (show j ≠ 2 * t + 2 by omega), zero_add]
    rw [semicircleMoment_goeRecurrence.2 t _ hr]
    apply Finset.sum_congr rfl
    intro s _
    by_cases h : j ≤ 2 * s.val
    · simp only [if_pos h, if_pos (show (j + 1) / 2 ≤ s.val by omega), mul_comm]
    · simp only [if_neg h, if_neg (show ¬ (j + 1) / 2 ≤ s.val by omega), mul_zero]
  · have hzero (s : Fin t) : hatCoeff s j = 0 := by
      have hs := s.isLt
      exact if_neg (by omega)
    simp only [hzero, mul_zero, Finset.sum_const_zero, add_zero]
    by_cases h : j ≤ 2 * (t + 1)
    · rw [hatCoeff, if_pos h, show t + 1 - (j + 1) / 2 = 0 by omega]
      rcases (show j = 2 * t + 1 ∨ j = 2 * t + 2 by omega) with h₁ | h₂
      · simp [h₁, semicircleMoment, show 2 * t + 1 ≠ 2 * t + 2 by omega]
      · simp [h₂, semicircleMoment, show 2 * t + 2 ≠ 2 * t + 1 by omega]
    · simp [hatCoeff, h, show j ≠ 2 * t + 1 by omega, show j ≠ 2 * t + 2 by omega]

/-- Extending the hat history past the last hat of a power adds zero terms. -/
private lemma hatCoeff_prefix {t k K : ℕ} (ht : 2 * t < k) (hk : k ≤ K) (H : ℕ → ℝ) :
    (∑ j : Fin k, hatCoeff t j * H j) = ∑ j : Fin K, hatCoeff t j * H j := by
  simp only [Fin.sum_univ_eq_sum_range (fun j => hatCoeff t j * H j)]
  apply Finset.sum_subset (Finset.range_mono hk)
  intro j _ hj
  have := mt Finset.mem_range.mpr hj
  simp [hatCoeff, show ¬ j ≤ 2 * t by omega]

/-- Before a new register, each earlier power contributes one oppositely oriented use. -/
private lemma goe_opposite_sum (t k : ℕ) (hk : k = 2 * t + 1 ∨ k = 2 * t + 2)
    (F : ℕ → ℝ) :
    (∑ j : Fin k, if Programs.cls goeMat goeTr j = Programs.oppClass goeMat goeTr k then
      hatCoeff t j * F ((j.val - 1) / 2) else 0) =
      ∑ s : Fin t, semicircleMoment (t - (s.val + 1)) * F s := by
  let term (j : ℕ) := if Programs.cls goeMat goeTr j = Programs.oppClass goeMat goeTr k then
    hatCoeff t j * F ((j - 1) / 2) else 0
  have classes (s : ℕ) :
      Programs.cls goeMat goeTr (2 * s + 1) = 2 ∧ Programs.cls goeMat goeTr (2 * s + 2) = 3 ∧
      Programs.oppClass goeMat goeTr (2 * s + 1) = 3 ∧
      Programs.oppClass goeMat goeTr (2 * s + 2) = 2 := by
    norm_num [Programs.cls, Programs.oppClass, Programs.fClass, Programs.bClass, goeMat, goeTr,
      show 0 < 2 * s + 1 by omega, show 0 < 2 * s + 2 by omega,
      show (2 * s + 1) % 2 = 1 by omega, show (2 * s + 2) % 2 = 0 by omega]
  have hzero : term 0 = 0 := by
    rcases hk with h | h
    · simp [term, h, (classes t).2.2.1, Programs.cls, goeMat, goeTr]
    · simp [term, h, (classes t).2.2.2, Programs.cls, goeMat, goeTr]
  have hpair (s : ℕ) (hs : s < t) : term (2 * s + 1) + term (2 * s + 2) =
      semicircleMoment (t - (s + 1)) * F s := by
    rcases hk with h | h <;>
      norm_num [term, h, (classes s).1, (classes s).2.1, (classes t).2.2.1,
        (classes t).2.2.2, hatCoeff, show 2 * s + 1 ≤ 2 * t by omega,
        show 2 * s + 2 ≤ 2 * t by omega,
        show (2 * s + 1 + 1) / 2 = s + 1 by omega, show (2 * s + 2 + 1) / 2 = s + 1 by omega,
        show (2 * s + 1 - 1) / 2 = s by omega, show (2 * s + 2 - 1) / 2 = s by omega]
  have hsum (m : ℕ) (hm : m ≤ t) : (∑ j ∈ Finset.range (2 * m + 1), term j) =
      ∑ s ∈ Finset.range m, semicircleMoment (t - (s + 1)) * F s := by
    induction m with
    | zero => simp [hzero]
    | succ m ih =>
      rw [show 2 * (m + 1) + 1 = (2 * m + 1 + 1) + 1 by omega,
        Finset.sum_range_succ, Finset.sum_range_succ, add_assoc, hpair m (by omega),
        ih (by omega), Finset.sum_range_succ]
  change (∑ j : Fin k, term j) = _
  rw [Fin.sum_univ_eq_sum_range term,
    Fin.sum_univ_eq_sum_range (fun s => semicircleMoment (t - (s + 1)) * F s)]
  rcases hk with rfl | rfl
  · exact hsum t le_rfl
  · rw [Finset.sum_range_succ, hsum t le_rfl]
    simp [term, hatCoeff, show ¬ 2 * t + 1 ≤ 2 * t by omega]

/-- The linear functional on formal hats has one partial derivative per register. -/
private def hatFunctional (t k : ℕ) : (Fin k → ℝ) →L[ℝ] ℝ :=
  ∑ j : Fin k, hatCoeff t j • ContinuousLinearMap.proj j

/-- Evaluating the functional contracts the register coefficients with their hats. -/
private lemma hatFunctional_apply (t k : ℕ) (v : Fin k → ℝ) :
    hatFunctional t k v = ∑ j : Fin k, hatCoeff t j * v j := by
  simp [hatFunctional, ContinuousLinearMap.sum_apply, smul_eq_mul]

/-- A basis direction selects one coefficient even when evaluated hats are dependent. -/
private lemma hatFunctional_single (t k : ℕ) (j : Fin k) :
    hatFunctional t k (Pi.single j 1) = hatCoeff t j := by
  classical
  simp [hatFunctional_apply, Pi.single_apply, mul_ite]

/-- The operator norm gives the degree-zero pseudo-Lipschitz bound for a linear read. -/
private lemma hatFunctional_pl {k : ℕ} (L : (Fin k → ℝ) →L[ℝ] ℝ) :
    Limits.PseudoLipschitz L ‖L‖ 0 := by
  intro u v
  simpa [map_sub, Real.norm_eq_abs] using L.le_opNorm (u - v)

private abbrev goeGenPhi := Programs.phiMF goePhi
private abbrev goeRow (K : ℕ) := Programs.GenX.zG goeMat goeTr goeScale goeGenPhi K
  (Programs.GenX.thetaStarG goeMat goeTr goeScale goeGenPhi Programs.psi0 K K)
private abbrev goeHat := Programs.GenX.zHat goeMat goeTr goeScale goeGenPhi Programs.psi0
private abbrev goeInput := Programs.GenX.xStar goeMat goeTr goeScale Programs.psi0 (φ := goeGenPhi)

/-- The scaled input of either orientation reads the same preceding power. -/
private lemma goeInput_read {K j : ℕ} (hj : j < K) (hj₀ : j ≠ 0) (ξ : Fin K → ℝ) :
    goeInput K j ξ = (Real.sqrt 2)⁻¹ * powerRead ((j - 1) / 2) (goeRow K ξ) := by
  simp only [goeInput, Programs.GenX.xStar, Programs.GenX.inpM, dif_pos hj.le, goeGenPhi, Programs.phiMF,
    goePhi, goeScale, if_neg hj₀]
  congr 1
  have h (i : ℕ) (hi : i < j) :
      Programs.eg (fun c : Fin j => goeRow K ξ (Fin.castLE hj.le c)) i =
        Programs.eg (goeRow K ξ) i := by
    simp [Programs.eg, hi, hi.trans hj]
  by_cases hz : (j - 1) / 2 = 0
  · simpa only [powerRead, if_pos hz] using h 0 (by omega)
  · simp only [powerRead, if_neg hz, h _ (show 2 * ((j - 1) / 2) - 1 < j by omega),
      h _ (show 2 * ((j - 1) / 2) < j by omega)]

/-- The fresh probe has no dot term. -/
private lemma goeRow_seed {K : ℕ} (hK : 0 < K) (ξ : Fin K → ℝ) :
    Programs.eg (goeRow K ξ) 0 = goeHat K 0 ξ := by
  obtain ⟨_, h⟩ := ((Programs.GenX.zdot_identification goeMat goeTr goeScale Programs.psi0
    (Programs.jointPL_phiMF goePhi goePhi_pl) K).2.2 0 hK).1
  simpa [Programs.eg, hK] using h ξ

/-- Differentiating the linear input in the opposite hats gives half of the dot contribution. -/
private lemma goeRow_register {K t k : ℕ} (hk : k = 2 * t + 1 ∨ k = 2 * t + 2) (hkK : k < K)
    (prev : ∀ ξ, powerRead t (goeRow K ξ) = hatFunctional t K (fun j => goeHat K j ξ))
    (ξ : Fin K → ℝ) :
    Programs.eg (goeRow K ξ) k = goeHat K k ξ +
      (1 / 2 : ℝ) * ∑ s : Fin t, semicircleMoment (t - (s.val + 1)) * powerRead s (goeRow K ξ) := by
  let a : ℝ := (Real.sqrt 2)⁻¹
  let L : (Fin k → ℝ) →L[ℝ] ℝ := a • hatFunctional t k
  have hk₀ : k ≠ 0 := by omega
  have hprev (η : Fin K → ℝ) : goeInput K k η = L (fun j => goeHat K j η) := by
    rw [goeInput_read hkK hk₀, show (k - 1) / 2 = t by omega, prev]
    change a * hatFunctional t K _ = a * hatFunctional t k _
    simp only [hatFunctional_apply]
    exact congrArg (a * ·) (hatCoeff_prefix (t := t) (by omega : 2 * t < k) hkK.le
      (fun i => goeHat K i η)).symm
  have hdot := (((Programs.GenX.zdot_identification goeMat goeTr goeScale Programs.psi0
    (Programs.jointPL_phiMF goePhi goePhi_pl) K).2.2 k hkK).2.2.2.1
    L L.differentiable ⟨_, 0, hatFunctional_pl L⟩ hprev ξ)
  have hd (j : Fin k) : (∫ η, fderiv ℝ (⇑L) (fun i : Fin k => goeHat K i η) (Pi.single j 1)
      ∂(Programs.stdPi K)) = a * hatCoeff t j := by
    simp [L.fderiv, L, ContinuousLinearMap.smul_apply, hatFunctional_single, smul_eq_mul]
  have ha : a * a = 1 / 2 := by
    calc
      _ = a ^ 2 := (pow_two a).symm
      _ = ((Real.sqrt 2) ^ 2)⁻¹ := by simp only [a, inv_pow]
      _ = _ := by rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), one_div]
  have hseed : Programs.cls goeMat goeTr 0 ≠ Programs.oppClass goeMat goeTr k := by
    unfold Programs.oppClass
    split <;> norm_num [Programs.cls, Programs.fClass, Programs.bClass, goeMat, goeTr, hk₀]
  rw [Programs.eg, dif_pos hkK, hdot,
    ← goe_opposite_sum t k hk (fun s => powerRead s (goeRow K ξ)), Finset.mul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  by_cases ho : Programs.cls goeMat goeTr j = Programs.oppClass goeMat goeTr k
  · have hj₀ : j.val ≠ 0 := fun h => hseed (h ▸ ho)
    simp only [if_pos ho, hd, goeInput_read (j.isLt.trans hkK) hj₀]
    change a * hatCoeff t j * (a * _) = _
    rw [← ha]
    ring
  · simp only [if_neg ho, mul_zero]

/-- Summing coefficient matching against arbitrary hat values reconstructs the next power. -/
private lemma hatFunctional_step {K t : ℕ} (ht : 2 * (t + 1) < K) (H : ℕ → ℝ) :
    hatFunctional (t + 1) K (fun j => H j) = H (2 * t + 1) + H (2 * t + 2) +
      ∑ s : Fin t, semicircleMoment (t - (s.val + 1)) * hatFunctional s K (fun j => H j) := by
  have hone (i : ℕ) (hi : i < K) : (∑ j : Fin K,
      (if j.val = i then (1 : ℝ) else 0) * H j) = H i := by
    rw [Fin.sum_univ_eq_sum_range (fun j => (if j = i then (1 : ℝ) else 0) * H j)]
    simp [ite_mul, hi]
  simp only [hatFunctional_apply, hatCoeff_step, add_mul, Finset.sum_mul,
    Finset.sum_add_distrib, mul_assoc, hone _ (show 2 * t + 1 < K by omega),
    hone _ (show 2 * t + 2 < K by omega)]
  congr 1
  rw [Finset.sum_comm]
  simp only [Finset.mul_sum]

/-- The two dot terms add, while each new hat enters once [S:171–201]. -/
private lemma goeRow_expansion (K t : ℕ) (ht : 2 * t < K) (ξ : Fin K → ℝ) :
    powerRead t (goeRow K ξ) = hatFunctional t K (fun j => goeHat K j ξ) := by
  revert ht ξ
  induction t using Nat.strong_induction_on with
  | h n ih =>
    intro ht ξ
    cases n with
    | zero =>
      have hK : 0 < K := by omega
      rw [powerRead, if_pos rfl, goeRow_seed hK, hatFunctional_apply,
        Fin.sum_univ_eq_sum_range (fun i => hatCoeff 0 i * goeHat K i ξ)]
      simp [hatCoeff, semicircleMoment, ite_mul, hK]
    | succ t =>
      have h := ih t (Nat.lt_succ_self t) (by omega)
      have hx := goeRow_register (K := K) (t := t) (Or.inl rfl) (by omega) h ξ
      have hy := goeRow_register (K := K) (t := t) (Or.inr rfl) (by omega) h ξ
      rw [powerRead, if_neg (Nat.succ_ne_zero t),
        show 2 * (t + 1) - 1 = 2 * t + 1 by omega, show 2 * (t + 1) = 2 * t + 2 by omega,
        hx, hy, hatFunctional_step ht (fun i => goeHat K i ξ)]
      have hprev (s : Fin t) : powerRead s (goeRow K ξ) =
          hatFunctional s K (fun j => goeHat K j ξ) := by
        have hs := s.isLt
        exact ih s (by omega) (by omega) ξ
      simp_rw [hprev]
      ring

/-- The hat and dot expansion identifies the probe coefficient [S:166–201, eqn:Zzt]. -/
theorem goe_limit_coefficients :
    ∃ b, GoeRecurrence b ∧ ∀ t, goeLimit t = b t 0 := by
  refine ⟨fun t r => semicircleMoment (t - r), semicircleMoment_goeRecurrence, ?_⟩
  intro t
  let K := 2 * t + 1
  have htK : 2 * t < K := Nat.lt_succ_self _
  have hK : 0 < K := by omega
  change (∫ ξ, Programs.eg (Programs.zG goeMat goeTr goeScale goePhi K
    (Programs.thetaStarG goeMat goeTr goeScale goePhi K K) ξ) 0 *
    powerRead t (Programs.zG goeMat goeTr goeScale goePhi K
      (Programs.thetaStarG goeMat goeTr goeScale goePhi K K) ξ) ∂(Programs.stdPi K)) = _
  rw [Programs.zG_eq_genX goeMat goeTr goeScale goePhi K]
  change (∫ ξ, Programs.eg (goeRow K ξ) 0 * powerRead t (goeRow K ξ) ∂(Programs.stdPi K)) = _
  simp_rw [goeRow_seed hK, goeRow_expansion K t htK]
  have hcov (j : Fin K) : (∫ ξ, goeHat K 0 ξ * goeHat K j ξ ∂(Programs.stdPi K)) =
      if j.val = 0 then 1 else 0 := by
    rw [(Programs.GenX.zdot_identification goeMat goeTr goeScale Programs.psi0
      (Programs.jointPL_phiMF goePhi goePhi_pl) K).1 0 j hK j.isLt]
    by_cases hj : j.val = 0
    · simp [hj, Programs.GenX.gramG, Programs.GenX.inpM, goeGenPhi, Programs.phiMF, goePhi, goeScale]
    · have hne : Programs.cls goeMat goeTr 0 ≠ Programs.cls goeMat goeTr j := by
        intro he
        have hv := congrArg Fin.val he
        simp only [Programs.cls, goeMat, if_pos rfl, if_neg hj] at hv
        split_ifs at hv <;> norm_num at hv
      simp [hj, hne]
  have h := Programs.GenX.zHat_stein goeMat goeTr goeScale (φ := goeGenPhi) Programs.psi0
    (k := K) le_rfl hK (hatFunctional t K) (hatFunctional t K).differentiable
    (hatFunctional_pl _)
  rw [h]
  simp only [hcov, ContinuousLinearMap.fderiv, hatFunctional_single, integral_const,
    probReal_univ, one_smul]
  rw [Fin.sum_univ_eq_sum_range (fun j => (if j = 0 then (1 : ℝ) else 0) * hatCoeff t j)]
  simp [ite_mul, hatCoeff, hK]

/-- Catalan convolution solves the triangular coefficient system [S:198–208, eqn:Catalan]. -/
theorem goe_coefficients_catalan {b} (hb : GoeRecurrence b) (t r : ℕ) (hr : r ≤ t) :
    b t r = semicircleMoment (t - r) := by
  revert r
  induction t using Nat.strong_induction_on with
  | h n ih =>
    intro r hr
    rcases eq_or_lt_of_le hr with rfl | hlt
    · simp [hb.1, semicircleMoment]
    · cases n with
      | zero => omega
      | succ t =>
        have hrt : r ≤ t := by omega
        rw [hb.2 t r hrt, semicircleMoment_goeRecurrence.2 t r hrt]
        apply Finset.sum_congr rfl
        intro s _
        by_cases hrs : r ≤ s.val
        · simp only [if_pos hrs, ih s.val (s.isLt.trans (Nat.lt_succ_self t)) r hrs,
            ih t (Nat.lt_succ_self t) (s.val + 1) s.isLt]
        · simp only [if_neg hrs]

/-- GOE power traces converge almost surely to the parity-indexed Catalan sequence [S:28–40, S:208]. -/
theorem semicircle_trace_moments (X : SquareDraw P 1) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (goe (X.weight n ω 0) ^ k)) (semicircleMoment k) := by
  obtain ⟨b, hb, he⟩ := goe_limit_coefficients
  simpa only [he k, goe_coefficients_catalan hb k 0 (Nat.zero_le _), Nat.sub_zero] using
    goe_trace_to_program X k

/-- Unnormalized cosine moments on the upper half circle. -/
private def cosIntegral (k : ℕ) : ℝ := ∫ x in 0..Real.pi, Real.cos x ^ k

/-- The endpoint terms in the cosine integration by parts vanish on the half circle. -/
private lemma cosIntegral_step (k : ℕ) :
    ((k : ℝ) + 2) * cosIntegral (k + 2) = (k + 1) * cosIntegral k := by
  have h := integral_cos_pow_aux (a := 0) (b := Real.pi) k
  simp only [Real.sin_pi, Real.sin_zero, mul_zero, sub_zero, zero_add] at h
  push_cast at h
  unfold cosIntegral
  linarith

/-- The two parity classes of cosine integrals start at π and zero. -/
private lemma cosIntegral_parity (r : ℕ) :
    (4 : ℝ) ^ r * cosIntegral (2 * r) = Real.pi * r.centralBinom ∧
      cosIntegral (2 * r + 1) = 0 := by
  induction r with
  | zero => simp [cosIntegral]
  | succ r ih =>
    have he := cosIntegral_step (2 * r)
    have ho := cosIntegral_step (2 * r + 1)
    push_cast at he ho
    have hb : ((r : ℝ) + 1) * (r + 1).centralBinom =
        2 * (2 * r + 1) * r.centralBinom := by
      exact_mod_cast Nat.succ_mul_centralBinom_succ r
    constructor
    · rw [show 2 * (r + 1) = 2 * r + 2 by omega, pow_succ]
      apply mul_left_cancel₀ (show (r : ℝ) + 1 ≠ 0 by positivity)
      linear_combination 2 * (4 : ℝ) ^ r * he + 2 * (2 * (r : ℝ) + 1) * ih.1 -
        Real.pi * hb
    · rw [ih.2, mul_zero] at ho
      rw [show 2 * (r + 1) + 1 = 2 * r + 1 + 2 by omega]
      exact (mul_eq_zero.mp ho).resolve_left (by positivity)

/-- The density is a measurable weight for Lebesgue integration. -/
private lemma measurable_semicircleDensity :
    Measurable (fun x : ℝ => ENNReal.ofReal (Real.sqrt (4 - x ^ 2) / (2 * Real.pi))) := by
  fun_prop

/-- Substitution by −2 cos θ converts the density integral to a difference of cosine powers. -/
private lemma semicircleMoment_integral (k : ℕ) :
    Real.pi * ((k : ℝ) + 2) * moment semicircleLaw k =
      2 * (-2 : ℝ) ^ k * cosIntegral k := by
  let g (x : ℝ) := Real.sqrt (4 - x ^ 2) / (2 * Real.pi) * x ^ k
  have hcompact : moment semicircleLaw k = ∫ x in (-2 : ℝ)..2, g x := by
    change (∫ x : ℝ, x ^ k ∂volume.withDensity _) = _
    rw [integral_withDensity_eq_integral_toReal_smul measurable_semicircleDensity
      (ae_of_all _ fun _ => ENNReal.ofReal_lt_top) _]
    simp only [ENNReal.toReal_ofReal (div_nonneg (Real.sqrt_nonneg _) (by positivity :
      0 ≤ 2 * Real.pi)), smul_eq_mul]
    symm
    apply intervalIntegral.integral_eq_integral_of_support_subset
    intro x hx
    have hx' : 0 < 4 - x ^ 2 := by
      by_contra! h
      exact hx (by simp [g, Real.sqrt_eq_zero_of_nonpos h])
    constructor
    · by_contra! h
      nlinarith [sq_nonneg (x + 2)]
    · by_contra! h
      nlinarith [sq_nonneg (x - 2)]
  have hsub := intervalIntegral.integral_comp_mul_deriv (a := 0) (b := Real.pi)
    (f := fun x => -2 * Real.cos x) (f' := fun x => 2 * Real.sin x) (g := g)
    (fun x _ => by convert (Real.hasDerivAt_cos x).const_mul (-2) using 1 <;> ring)
    (by fun_prop) (by
      dsimp [g]
      fun_prop)
  simp only [Function.comp_apply, Real.cos_zero, Real.cos_pi, mul_neg_one, mul_one, neg_neg] at hsub
  have hval : moment semicircleLaw k =
      2 * (-2 : ℝ) ^ k / Real.pi * (cosIntegral k - cosIntegral (k + 2)) := by
    rw [hcompact, ← hsub]
    calc
      _ = ∫ x in 0..Real.pi, 2 * (-2 : ℝ) ^ k / Real.pi *
          (Real.cos x ^ k - Real.cos x ^ (k + 2)) := by
        apply intervalIntegral.integral_congr
        intro x hx
        rw [Set.uIcc_of_le Real.pi_pos.le] at hx
        have hs := Real.sin_nonneg_of_nonneg_of_le_pi hx.1 hx.2
        have hsq : 4 - (-2 * Real.cos x) ^ 2 = (2 * Real.sin x) ^ 2 := by
          nlinarith [Real.sin_sq_add_cos_sq x]
        dsimp only [g]
        rw [hsq, Real.sqrt_sq (by positivity), mul_pow, pow_add,
          show Real.cos x ^ k - Real.cos x ^ k * Real.cos x ^ 2 =
            Real.cos x ^ k * Real.sin x ^ 2 by
              rw [Real.sin_sq]
              ring]
        field_simp [Real.pi_ne_zero] <;> ring
      _ = _ := by
        simp only [cosIntegral, intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
          ((Real.continuous_cos.pow k).intervalIntegrable _ _)
          ((Real.continuous_cos.pow (k + 2)).intervalIntegrable _ _)]
  have hd : ((k : ℝ) + 2) * (cosIntegral k - cosIntegral (k + 2)) = cosIntegral k := by
    linear_combination -(cosIntegral_step k)
  calc
    _ = 2 * (-2 : ℝ) ^ k * (((k : ℝ) + 2) * (cosIntegral k - cosIntegral (k + 2))) := by
      rw [hval]
      field_simp [Real.pi_ne_zero] <;> ring
    _ = _ := by rw [hd]

/-- The normalized semicircle density realizes the Catalan moments [S:11–13, S:28–40]. -/
theorem semicircle_density_moments :
    CompactLaw semicircleLaw ∧ ∀ k, moment semicircleLaw k = semicircleMoment k := by
  have hm (k : ℕ) : moment semicircleLaw k = semicircleMoment k := by
    let r := k / 2
    have hc := semicircleMoment_integral k
    by_cases he : k % 2 = 0
    · have hk : k = 2 * r := by
        dsimp [r]
        omega
      have hpow : (-2 : ℝ) ^ k = 4 ^ r := by
        rw [hk, pow_mul]
        norm_num
      rw [hpow, hk, mul_assoc 2 ((4 : ℝ) ^ r), (cosIntegral_parity r).1] at hc
      push_cast at hc
      have hcat : ((r : ℝ) + 1) * catalan r = r.centralBinom := by
        exact_mod_cast succ_mul_catalan_eq_centralBinom r
      rw [← hcat] at hc
      simp only [semicircleMoment, if_pos he]
      change moment semicircleLaw k = (catalan r : ℝ)
      rw [hk]
      apply mul_left_cancel₀ (show Real.pi * (2 * (r : ℝ) + 2) ≠ 0 by positivity)
      linear_combination hc
    · have hk : k = 2 * r + 1 := by
        dsimp [r]
        omega
      have hz : cosIntegral k = 0 := by
        rw [hk]
        exact (cosIntegral_parity r).2
      rw [hz, mul_zero] at hc
      simp only [semicircleMoment, if_neg he]
      exact (mul_eq_zero.mp hc).resolve_left (by positivity)
  refine ⟨⟨⟨?mass⟩, 2, ?supp⟩, hm⟩
  case mass =>
    have h : (semicircleLaw Set.univ).toReal = 1 := by
      have h₀ := hm 0
      change (∫ x : ℝ, x ^ 0 ∂semicircleLaw) = semicircleMoment 0 at h₀
      simpa [semicircleMoment, integral_const, Measure.real, smul_eq_mul] using h₀
    exact (ENNReal.toReal_eq_one_iff _).mp h
  case supp =>
    apply (ae_withDensity_iff measurable_semicircleDensity).mpr
    apply ae_of_all
    intro x hx
    by_contra! h
    have hs : 4 - x ^ 2 ≤ 0 := by nlinarith [sq_abs x, sq_nonneg (|x| - 2)]
    exact hx (by simp [Real.sqrt_eq_zero_of_nonpos hs])

/-- TP3's GOE semicircle law [S:14–22, thm:semicircleLawGOE]. -/
theorem semicircle_esd (X : SquareDraw P 1) :
    WeakAS P (fun n ω => esd (goe_hermitian (X.weight n ω 0))) semicircleLaw := by
  apply weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n)
    (fun n ω => goe (X.weight n ω 0)) (fun n ω => goe_hermitian (X.weight n ω 0))
    semicircle_density_moments.1
  intro k
  rw [semicircle_density_moments.2 k]
  exact semicircle_trace_moments X k

end TensorEngine.TPCor.RMT
