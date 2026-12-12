import TensorEngine.Proofs.VardimRate.BetaStar.WitnessValidity
import TensorEngine.Proofs.VardimRate.BetaStar.SquareReadout
import TensorEngine.Proofs.VardimRate.StretchedWitness

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- An all-forward recursion has zero coefficients, even on padded or singular slots. -/
private theorem forward_coef_zero (S : Spec C) (ρ : C → ℝ) (htr : ∀ j, S.tr j = false)
    (k : ℕ) (i : Fin k) (j : ℕ) : (S.stage ρ k).coef i j = 0 := by
  rw [S.stage_coef_of_le ρ i.isLt (Nat.lt_succ_self i.val), S.stage_succ_coef]
  have hc : ∀ s : Fin i.val, (S.stage ρ i.val).cross S i.val s = 0 := by
    intro s
    simp [Stage.cross,Spec.reverse,htr]
  simp only [if_pos rfl,if_true]
  split
  · unfold Stage.coefVec
    rw [show (S.stage ρ i.val).cross S i.val = 0 from funext hc]
    simp
  · rfl

private theorem forward_row_value (S : Spec C) (ρ : C → ℝ) (htr : ∀ j, S.tr j = false)
    (k : ℕ) (i : Fin k) (z : EuclideanSpace ℝ (Fin k)) :
    S.realRow ρ k (S.outputClass i) z i = z.ofLp i := by
  have h₁ : S.row (fun _ _ => 0) (padHats z) k i = z.ofLp i := by
    have he : Fin.castLE (Nat.succ_le_of_lt i.isLt) (Fin.last i.val) = i := Fin.ext rfl
    conv_lhs => rw [← he, S.row_castLE, Spec.row, Fin.snoc_last]
    simp [padHats,i.isLt]
  unfold Spec.realRow
  rw [if_pos rfl, S.row_congr (a' := fun _ _ => 0) (h' := padHats z)
    (fun j hj => forward_coef_zero S ρ htr k ⟨j,hj⟩) (fun _ _ => rfl)]
  exact h₁

private theorem forward_realLimit_coord_zero (S : Spec C) (ρ : C → ℝ)
    (htr : ∀ j, S.tr j = false) (k : ℕ) (i : Fin k) :
    S.realLimit ρ (S.outputClass i) (fun u => u i) = 0 := by
  let μ := multivariateGaussian 0 ((S.stage ρ k).hatCov k)
  let p : EuclideanSpace ℝ (Fin k) →L[ℝ] ℝ := EuclideanSpace.proj i
  change (∫ z, S.realRow ρ k (S.outputClass i) z i ∂μ) = 0
  calc
    _ = ∫ z, p z ∂μ := integral_congr_ae (ae_of_all _ (forward_row_value S ρ htr k i))
    _ = p (∫ z, z ∂μ) := p.integral_comp_comm IsGaussian.integrable_id
    _ = 0 := by rw [show (∫ z, z ∂μ) = 0 from integral_id_multivariateGaussian, map_zero]

private theorem linear_center_zero (c : C) (D : ℕ) (hD : 1 ≤ D) (terminal : Bool) (ρ : C → ℝ) :
    (linear c D terminal).center ρ = 0 := by
  let P := linear c D terminal
  let S := P.spec
  let F := S.freeze (S.alpha ρ)
  have htr (i : ℕ) (μ : ℕ → ℝ) : (S.freeze μ).tr i = false := rfl
  have hout (i : ℕ) (μ : ℕ → ℝ) : (S.freeze μ).outputClass i = c := rfl
  have hj : D-1 < D := by omega
  have hj' : D-1 < D+1 := hj.trans (Nat.lt_succ_self _)
  let j : Fin D := ⟨D-1,hj⟩
  let j' : Fin (D+1) := ⟨D-1,hj'⟩
  have hP (b : Bool) (hb : terminal = b) : (linear c D b).center ρ = P.center ρ :=
    congrArg (fun a => (linear c D a).center ρ) hb.symm
  cases h : terminal
  · have he : P.center ρ = F.realLimit ρ c (fun u => u j') := by
      unfold Program.center Spec.classRowLimit
      congr 1
      funext u
      simp only [P,linear,square,h,Bool.false_eq_true,if_false,readAt,dif_pos hj',id_eq]
      exact Fin.append_right _ u (⟨D-1,hj'⟩ : Fin (D+1))
    rw [hP false h,he,← hout j' (S.alpha ρ)]
    exact forward_realLimit_coord_zero F ρ (fun i => htr i _) (D+1) j'
  · have he : P.center ρ = S.alpha ρ D := by
      unfold Program.center Spec.classRowLimit Spec.realLimit
      have hh (z : EuclideanSpace ℝ (Fin (D+1))) : P.test (Fin.append
          (fun b : Fin (D+1) => S.alpha ρ b) (F.realRow ρ (D+1) c z)) = S.alpha ρ D := by
        simp only [P,linear,square,h,if_true,Fin.append_left,Fin.val_last,id_eq]
      change (∫ z, P.test (Fin.append (fun b : Fin (D+1) => S.alpha ρ b)
        (F.realRow ρ (D+1) c z)) ∂multivariateGaussian 0 ((F.stage ρ (D+1)).hatCov (D+1))) = _
      simp only [hh,integral_const,probReal_univ,one_smul]
    have hg : S.alpha ρ D =
        (S.freeze fun j => if j < D then S.alpha ρ j else 0).realLimit ρ c (fun u => u j) := by
      rw [Spec.alpha.eq_1]
      congr 1
      funext u
      simp [S,P,linear,square,h,readAt,j,hj]
    rw [hP true h,he,hg]
    let G := S.freeze fun j => if j < D then S.alpha ρ j else 0
    change G.realLimit ρ c (fun u => u j) = 0
    rw [← hout j (fun j => if j < D then S.alpha ρ j else 0)]
    exact forward_realLimit_coord_zero G ρ (fun i => htr i _) D j

private theorem linear_average_eq (c : C) (D : ℕ) (hD : 1 ≤ D) (terminal : Bool)
    (n : C → ℕ) (hn : 0 < n c) (W : WIdx (linear c D terminal).spec n → ℝ) :
    (linear c D terminal).average n W =
      (∑ i : Fin (n c), Ops.linear (factor (linear c D terminal).spec n
        ⟨D-1,by
          change D-1 < D+1
          omega⟩)
        (matrix (linear c D terminal).spec W ⟨D-1,by
          change D-1 < D+1
          omega⟩)
        (fun _ => 1) i) / n c := by
  let P := linear c D terminal
  let S := P.spec
  have hj : D-1 < D := by omega
  let j : Fin S.M := ⟨D-1,by
    change D-1 < D+1
    omega⟩
  let f (i : Fin (n c)) := Ops.linear (factor S n j) (matrix S W j) (fun _ => 1) i
  have hrow (i : Fin (n c)) : execute S n W D ⟨D-1,hj⟩ i = f i := by
    rw [execute_at]
    have he : S.mat (D-1) = j := by simp [S,P,linear,square,j,show D-1 < D+1 by omega]
    have hinput (u : ℕ) : input S n (execute S n W (D-1)) u = 1 := by
      simp [input,S,P,linear,square,hj]
    let raw (k : Fin S.M) : Fin (n c) → Fin (n c) → ℝ := matrix S W k
    have hm := congrArg raw he
    have hf := congrArg (factor S n) he
    simp only [next,show S.tr (D-1) = false from rfl,Bool.false_eq_true,if_false]
    change Programs.eg (Ops.linear (factor S n (S.mat (D-1)))
      (raw (S.mat (D-1))) (fun k : Fin (n c) => input S n (execute S n W (D-1)) k)) i = f i
    erw [hf,hm]
    simp_rw [hinput]
    exact Programs.eg_of_lt _ i
  have h := square_average_readout c D id (fun _ => false) (fun _ => ∅) (fun _ _ => 1)
    (D-1) hj id terminal id n hn W
  change P.average n W = (∑ i, f i)/n c
  change P.average n W =
    (if terminal then id ((∑ i : Fin (n c), id (execute S n W D ⟨D-1,hj⟩ i))/n c)
      else ((∑ i : Fin (n c), id (execute S n W D ⟨D-1,hj⟩ i))/n c)) at h
  simpa only [id_eq,ite_self,hrow] using h

/-- The last query in the padded linear witness has the same deviation tail as onesSpec. -/
theorem linear_tail_eq (c : C) (D : ℕ) (hD : 1 ≤ D) (terminal : Bool)
    (n : C → ℕ) (hn : 0 < n c) (ε : ℝ) :
    (linear c D terminal).tail ε n =
      law (onesSpec c) n {W | ε ≤
        |empiricalAverage (onesSpec c) n (execute (onesSpec c) n W 1) c (fun u => u 0) -
          (onesSpec c).realLimit (T := 1) (fun _ => 1) c (fun u => u 0)|} := by
  let P := linear c D terminal
  let s : Fin (D+1) := ⟨D-1,by omega⟩
  let idx (i : WIdx (onesSpec c) n) : WIdx P.spec n := ⟨s,i.2⟩
  have hidx : Function.Injective idx := by
    rintro ⟨a,i⟩ ⟨b,j⟩ h
    have he : a = b := @Subsingleton.elim (Fin 1) inferInstance a b
    subst b
    exact congrArg (Sigma.mk a) (eq_of_heq (Sigma.mk.inj h).2)
  let f (W : WIdx P.spec n → ℝ) (i : WIdx (onesSpec c) n) := W (idx i)
  have hpres : MeasurePreserving f (law P.spec n) (law (onesSpec c) n) :=
    ⟨Measurable.of_eval fun i => measurable_pi_apply (idx i),Programs.stdG_map_comp hidx⟩
  let g (W : WIdx (onesSpec c) n → ℝ) :=
    empiricalAverage (onesSpec c) n (execute (onesSpec c) n W 1) c (fun u => u 0)
  have hg : Measurable g := (onesSpec_avg_law c n hn).measurable
  have hlim : (onesSpec c).realLimit (T := 1) (fun _ => 1) c (fun u => u 0) = 0 := by
    simpa only [Spec.outputClass,onesSpec,Bool.false_eq_true,ite_false] using
      VardimRate.first_output_realLimit_coord (onesSpec c) (fun _ : C => (1 : ℝ))
  have he (W : WIdx P.spec n → ℝ) : P.deviation n W = g (f W) := by
    unfold Program.deviation
    rw [linear_center_zero c D hD terminal,sub_zero,linear_average_eq c D hD terminal n hn]
    unfold g empiricalAverage
    congr 1
    refine sum_congr rfl fun i _ => ?_
    simp only [history,Spec.outputClass,onesSpec,Bool.false_eq_true,ite_false,if_pos rfl]
    change _ = execute (onesSpec c) n (f W) 1 (Fin.last 0) i
    rw [execute,Fin.snoc_last]
    have hz (k : ℕ) : input (onesSpec c) n (execute (onesSpec c) n (f W) 0) k = 1 := by
      simp only [input,onesSpec,one_mul]
    have htr : (onesSpec c).tr 0 = false := rfl
    let j₀ : Fin (onesSpec c).M := ⟨0,by
      change 0 < 1
      decide⟩
    have he : (onesSpec c).mat 0 = j₀ := rfl
    simp only [next,htr,Bool.false_eq_true,if_false,hz,he]
    let v : Fin (n c) → ℝ := Ops.linear (factor (onesSpec c) n j₀)
      (matrix (onesSpec c) (f W) j₀) (fun _ => 1)
    change v i = Programs.eg v i
    exact (Programs.eg_of_lt v i).symm
  rw [hlim]
  change law P.spec n {W | ε ≤ |P.deviation n W|} = _
  simp only [he,sub_zero]
  exact hpres.measure_preimage (measurableSet_le measurable_const hg.abs).nullMeasurableSet

/-- A fixed finite profile already prevents convergence for the linear witness. -/
theorem bounded_witness (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out) :
    let P := linear c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
    ∀ M : ℕ, ∃ δ > (0 : ℝ), ∀ n, 0 < n c → n c ≤ M → ENNReal.ofReal δ ≤ P.tail 1 n := by
  obtain ⟨hv, hd, ho⟩ := linear_valid c D p q out hD hout
  refine ⟨hv, hd, ho, fun M => ?_⟩
  obtain ⟨δ, hδ, h⟩ := onesSpec_bounded_lower c M
  refine ⟨δ, hδ, fun n hn hnc => ?_⟩
  rw [linear_tail_eq c D hD (out != q) n hn]
  exact h n hn hnc

/-- Linear Gaussian readout, with tolerance truncated to one. -/
theorem linear_lower (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out)
    {a : ℝ} (ha : 0 < a) :
    let P := linear c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧ LocalLower P 1 a ε := by
  obtain ⟨hv, hd, ho⟩ := linear_valid c D p q out hD hout
  obtain ⟨ε, hε, N, h⟩ := onesSpec_linear_lower c ha
  refine ⟨hv, hd, ho, min ε 1, lt_min hε zero_lt_one, min_le_right _ _,
    1, zero_lt_one, N, fun n hn hnc => ?_⟩
  change N ≤ n c at hnc
  rw [linear_tail_eq c D hD (out != q) n (hn c)]
  rw [one_mul, Real.rpow_one]
  change ENNReal.ofReal (Real.exp (-(a * n c))) ≤ _
  refine (h n hn hnc).trans (measure_mono ?_)
  intro W hW
  exact (min_le_left ε 1).trans hW

end TensorEngine.VardimReal.BetaStar
