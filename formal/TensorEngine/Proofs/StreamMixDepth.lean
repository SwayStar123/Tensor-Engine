import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Generated.StreamMix
import TensorEngine.Proofs.Common
import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Generated.SinkhornSensitivity

open MeasureTheory Filter
open scoped BigOperators

namespace TensorEngine

/-- Integrate the uniform derivative bound along the segment of bounded logits. -/
theorem hyper_column_segment_bound
    (hsens : sinkhorn_column_sensitivity_column_sum_sensitivity) {n T : ℕ} (ε H v : ℝ) (Z Z' : Fin n → Fin n → ℝ)
    (hn : 1 ≤ n) (hT : 1 ≤ T) (hε : 0 < ε) (hε' : ε ≤ 1 / 2)
    (hZ : ∀ i j, |Z i j| ≤ H) (hZ' : ∀ i j, |Z' i j| ≤ H)
    (hv : ∀ i j, |Z' i j - Z i j| ≤ v) (k : Fin n) :
    |(∑ j, Ops.sinkhorn T ε Z' j k) - ∑ j, Ops.sinkhorn T ε Z j k| ≤
      ε * SinkhornSensitivity.sinkC1Bar H *
        (1 - 1 / (SinkhornSensitivity.sinkR (H + 1) + 1) ^ 5) ^ (T - 1) * v := by
  have hnv : 0 ≤ v := (abs_nonneg _).trans (hv k k)
  obtain hv0 | hv0 := hnv.eq_or_lt
  · have heq : Z' = Z := by
      funext i j
      exact sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm (hv i j |>.trans_eq hv0.symm) (abs_nonneg _)))
    rw [← hv0, heq, sub_self, abs_zero, mul_zero]
  let P (t : ℝ) (i j : Fin n) := (1 - t) * Z i j + t * Z' i j
  let E (i j : Fin n) := (Z' i j - Z i j) / v
  let f (t : ℝ) := ∑ j, Ops.sinkhorn T ε (P t) j k
  let C := ε * SinkhornSensitivity.sinkC1Bar H *
    (1 - 1 / (SinkhornSensitivity.sinkR (H + 1) + 1) ^ 5) ^ (T - 1)
  have he (i j : Fin n) : |E i j| ≤ 1 := by
    change |(Z' i j - Z i j) / v| ≤ 1
    rw [abs_div, abs_of_pos hv0, div_le_one hv0]
    exact hv i j
  have hd (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      ∃ d, HasDerivAt f d t ∧ |d| ≤ C * v := by
    have hp (i j : Fin n) : |P t i j| ≤ H := by
      have ht' : 0 ≤ 1 - t := sub_nonneg.mpr ht.2
      calc |P t i j| ≤ |(1 - t) * Z i j| + |t * Z' i j| := abs_add_le _ _
        _ ≤ (1 - t) * H + t * H := by
          rw [abs_mul, abs_mul, abs_of_nonneg ht', abs_of_nonneg ht.1]
          exact add_le_add (mul_le_mul_of_nonneg_left (hZ i j) ht')
            (mul_le_mul_of_nonneg_left (hZ' i j) ht.1)
        _ = H := by ring
    obtain ⟨d, hderiv, hbound⟩ :=
      hsens n ε H T (P t) E k hn hε hε' hT hp he
    have hline (x : ℝ) : (fun i j => P t i j + ((x - t) * v) * E i j) = P x := by
      funext i j
      dsimp [E, P]
      field_simp
      ring
    have hs : HasDerivAt (fun x : ℝ => (x - t) * v) v t := by
      simpa using (((hasDerivAt_id t).sub_const t).mul_const v)
    have harg : (t - t) * v = 0 := by simp
    have hcomp := (harg.symm ▸ hderiv).comp t hs
    refine ⟨d * v, ?_, ?_⟩
    · simpa only [Function.comp_def, hline] using hcomp
    · rw [abs_mul, abs_of_pos hv0]
      exact mul_le_mul_of_nonneg_right hbound hv0.le
  classical
  let g (t : ℝ) := if ht : t ∈ Set.Icc (0 : ℝ) 1 then (hd t ht).choose else 0
  have hg (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      HasDerivWithinAt f (g t) (Set.Icc (0 : ℝ) 1) t ∧ ‖g t‖ ≤ C * v := by
    simpa only [g, dite_eq_left ht, Real.norm_eq_abs] using
      And.intro (hd t ht).choose_spec.1.hasDerivWithinAt (hd t ht).choose_spec.2
  have h := norm_image_sub_le_of_norm_deriv_le_segment_01' (fun t ht => (hg t ht).1)
    (fun t ht => (hg t (Set.Ico_subset_Icc_self ht)).2)
  simpa [f, P, C, Real.norm_eq_abs] using h

/-- The expected square of a finite sum of pairwise orthogonal L² terms. -/
private lemma integral_sq_orthogonal_sum {Ω ι : Type*} [MeasureSpace Ω]
    (I : Finset ι) (F : ι → Ω → ℝ) (hF : ∀ i ∈ I, MemLp (F i) 2)
    (horth : ∀ i ∈ I, ∀ j ∈ I, i ≠ j → ∫ ω, F i ω * F j ω = 0) :
    (∫ ω, (∑ i ∈ I, F i ω) ^ 2) = ∑ i ∈ I, ∫ ω, F i ω ^ 2 := by
  classical
  simp_rw [sq, Finset.sum_mul_sum]
  have hprod i (hi : i ∈ I) j (hj : j ∈ I) :
      Integrable (fun ω => F i ω * F j ω) := (hF i hi).integrable_mul (hF j hj)
  rw [integral_finsetSum _ fun i hi => integrable_finsetSum _ fun j hj => hprod i hi j hj]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [integral_finsetSum _ fun j hj => hprod i hi j hj, Finset.sum_eq_single_of_mem i hi]
  exact fun j hj hji => horth i hi j hj hji.symm

/-- Coefficients transporting write i through blocks i+1, ..., l-1. -/
private noncomputable def writeTransport {n : ℕ} (M : ℕ → Fin n → Fin n → ℝ) :
    ℕ → ℕ → Fin n → Fin n → ℝ
  | 0, _, _, _ => 0
  | l + 1, i, j, k =>
    if i = l then (if j = k then 1 else 0) else
      ∑ a, writeTransport M l i j a * M l a k

private lemma writeTransport_substochastic {n : ℕ} (M : ℕ → Fin n → Fin n → ℝ)
    (h0 : ∀ l j k, 0 ≤ M l j k) (hcol : ∀ l k, ∑ j, M l j k ≤ 1) (l i : ℕ) :
    (∀ j k, 0 ≤ writeTransport M l i j k) ∧ (∀ k, ∑ j, writeTransport M l i j k ≤ 1) := by
  induction l with
  | zero => simp [writeTransport]
  | succ l ih =>
    by_cases h : i = l
    · refine ⟨fun j k => ?_, fun k => ?_⟩
      · simp only [writeTransport, ite_eq_left h]
        split <;> norm_num
      · simp [writeTransport, h, Finset.sum_ite_eq']
    simp only [writeTransport, ite_eq_right h]
    refine ⟨fun j k => Finset.sum_nonneg fun a _ => mul_nonneg (ih.1 j a) (h0 l a k), fun k => ?_⟩
    rw [Finset.sum_comm]
    calc ∑ a, ∑ j, writeTransport M l i j a * M l a k
        = ∑ a, (∑ j, writeTransport M l i j a) * M l a k := by simp_rw [Finset.sum_mul]
      _ ≤ ∑ a, M l a k := Finset.sum_le_sum fun a _ =>
        mul_le_of_le_one_left (h0 l a k) (ih.2 a)
      _ ≤ 1 := hcol l k

private lemma writeTransport_unroll {Ω : Type*} {n d L : ℕ} (s : ℝ)
    (M : ℕ → Fin n → Fin n → ℝ) (w : ℕ → Ω → Fin n → ℝ) (b : ℕ → Ω → Fin d → ℝ)
    (X Y : ℕ → Ω → Fin n → Fin d → ℝ) (hY0 : Y 0 = X 0)
    (hX : ∀ l < L, ∀ ω, X (l + 1) ω = Ops.hyperUpdate s (X l ω) (M l) (w l ω) (b l ω))
    (hY : ∀ l < L, ∀ ω, Y (l + 1) ω = Ops.hyperUpdate 0 (Y l ω) (M l) (w l ω) (b l ω)) :
    ∀ l ≤ L, ∀ ω k r, X l ω k r - Y l ω k r =
      ∑ i ∈ Finset.range l, ∑ j, writeTransport M l i j k * (s * (w i ω j * b i ω r)) := by
  intro l
  induction l with
  | zero => simp [hY0]
  | succ l ih =>
    intro hL ω k r
    have hl : l < L := by omega
    rw [hX l hl, hY l hl]
    simp only [Ops.hyperUpdate_apply, zero_mul, add_zero]
    rw [add_sub_right_comm, ← Finset.sum_sub_distrib]
    simp_rw [← mul_sub, ih (Nat.le_of_lt hl) ω, Finset.mul_sum]
    rw [Finset.sum_range_succ, Finset.sum_comm]
    congr 1
    · refine Finset.sum_congr rfl fun i hi => ?_
      have hil : i ≠ l := Nat.ne_of_lt (Finset.mem_range.mp hi)
      simp only [writeTransport, ite_eq_right hil]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun a _ => by ring
    · simp [writeTransport, Finset.sum_ite_eq']

/-- The depth bound for the executed stack, using the singleton exact Sinkhorn mixer. -/
theorem hyper_depth_bound_of_singleton
    (hone : Ops.sinkhorn (n := 1) 1 (0 : ℝ) (fun _ _ => 0) 0 0 = 1) :
    hyper_depth_bound_identity := by
  intro Ω _ _
  constructor
  · intro L n d c α s₀ M w b X Y hL h0 hcol hLp _ hOrth hVar hY0 s hX hY D
    let P := writeTransport M L
    let U (i : ℕ) (j : Fin n) (r : Fin d) (ω : Ω) := w i ω j * b i ω r
    let F (i : ℕ) (k : Fin n) (r : Fin d) (ω : Ω) :=
      ∑ j, P i j k * (s * U i j r ω)
    have hF (i : ℕ) (hi : i < L) (k : Fin n) (r : Fin d) : MemLp (F i k r) 2 :=
      memLp_finsetSum _ fun j _ => ((hLp i hi j r).const_mul s).const_mul (P i j k)
    have horth (i : ℕ) (hi : i < L) (l : ℕ) (hl : l < L) (hil : i ≠ l) (k : Fin n) (r : Fin d) :
        ∫ ω, F i k r ω * F l k r ω = 0 := by
      simp only [F, Finset.sum_mul_sum]
      have hprod (j a : Fin n) :
          Integrable (fun ω => (P i j k * (s * U i j r ω)) * (P l a k * (s * U l a r ω))) :=
        (((hLp i hi j r).const_mul s).const_mul _).integrable_mul
          (((hLp l hl a r).const_mul s).const_mul _)
      rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun a _ => hprod j a]
      simp_rw [integral_finsetSum _ fun a _ => hprod _ a, show
        ∀ j a ω, P i j k * (s * U i j r ω) * (P l a k * (s * U l a r ω)) =
          (P i j k * P l a k * s ^ 2) * (U i j r ω * U l a r ω) from fun _ _ _ => by ring,
        integral_const_mul]
      simp [U, hOrth i hi l hl hil]
    have hD : D = fun ω => ∑ k, ∑ r, (∑ i ∈ Finset.range L, F i k r ω) ^ 2 := by
      funext ω
      dsimp [D]
      simp_rw [writeTransport_unroll s M w b X Y hY0 hX hY L le_rfl ω]
      rfl
    have hint (k : Fin n) (r : Fin d) :
        Integrable (fun ω => (∑ i ∈ Finset.range L, F i k r ω) ^ 2) :=
      (memLp_finsetSum _ fun i hi => hF i (Finset.mem_range.mp hi) k r).integrable_sq
    have hmoment (i : ℕ) (hi : i < L) (k : Fin n) (r : Fin d) :
        (∫ ω, F i k r ω ^ 2) ≤ s ^ 2 * ∫ ω, ∑ j, U i j r ω ^ 2 := by
      obtain ⟨hp0, hpcol⟩ := writeTransport_substochastic M h0 hcol L i
      have hpt (ω : Ω) : F i k r ω ^ 2 ≤ s ^ 2 * ∑ j, U i j r ω ^ 2 := by
        let R := √(∑ j, U i j r ω ^ 2)
        have hR : 0 ≤ R := Real.sqrt_nonneg _
        have hsq : R ^ 2 = ∑ j, U i j r ω ^ 2 :=
          Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
        have habs : |F i k r ω| ≤ |s| * R := by
          calc |F i k r ω| ≤ ∑ j, |P i j k * (s * U i j r ω)| :=
                  Finset.abs_sum_le_sum_abs _ _
            _ ≤ ∑ j, P i j k * (|s| * R) := Finset.sum_le_sum fun j _ => by
                rw [abs_mul, abs_mul, abs_of_nonneg (hp0 j k)]
                exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
                  (Real.abs_le_sqrt (Finset.single_le_sum (f := fun a => U i a r ω ^ 2)
                    (fun _ _ => sq_nonneg _) (Finset.mem_univ j))) (abs_nonneg s)) (hp0 j k)
            _ ≤ |s| * R := by
                rw [← Finset.sum_mul]
                exact mul_le_of_le_one_left (mul_nonneg (abs_nonneg _) hR) (hpcol k)
        simpa [mul_pow, sq_abs, hsq] using pow_le_pow_left₀ (abs_nonneg _) habs 2
      rw [← integral_const_mul]
      exact integral_mono (hF i hi k r).integrable_sq
        ((integrable_finsetSum _ fun j _ => (hLp i hi j r).integrable_sq).const_mul _) hpt
    have htotal (i : ℕ) (hi : i < L) :
        (∑ k, ∑ r, ∫ ω, F i k r ω ^ 2) ≤ (n : ℝ) * s ^ 2 * s₀ ^ 2 := by
      have hu (j : Fin n) (r : Fin d) : Integrable (fun ω => U i j r ω ^ 2) :=
        (hLp i hi j r).integrable_sq
      have hswap : (∑ r, ∫ ω, ∑ j, U i j r ω ^ 2) = ∫ ω, ∑ j, ∑ r, U i j r ω ^ 2 := by
        rw [← integral_finsetSum _ (fun r _ => integrable_finsetSum _ fun j _ => hu j r)]
        simp_rw [Finset.sum_comm (f := fun r j => U i j r _ ^ 2)]
      calc (∑ k, ∑ r, ∫ ω, F i k r ω ^ 2)
          ≤ ∑ _k : Fin n, ∑ r, s ^ 2 * ∫ ω, ∑ j, U i j r ω ^ 2 :=
            Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun r _ => hmoment i hi k r
        _ = (n : ℝ) * s ^ 2 * (∫ ω, ∑ j, ∑ r, U i j r ω ^ 2) := by
          simp [← Finset.mul_sum, hswap, mul_assoc]
        _ ≤ _ := mul_le_mul_of_nonneg_left (hVar i hi) (by positivity)
    have hupper : (∫ ω, D ω) ≤ (n : ℝ) * L * s ^ 2 * s₀ ^ 2 := by
      rw [hD, integral_finsetSum _ fun k _ => integrable_finsetSum _ fun r _ => hint k r]
      simp_rw [integral_finsetSum _ fun r _ => hint _ r, integral_sq_orthogonal_sum _
        (fun i => F i _ _) (fun i hi => hF i (Finset.mem_range.mp hi) _ _)
        (fun i hi j hj hij => horth i (Finset.mem_range.mp hi) j (Finset.mem_range.mp hj) hij _ _)]
      calc (∑ k, ∑ r, ∑ i ∈ Finset.range L, ∫ ω, F i k r ω ^ 2)
          = ∑ i ∈ Finset.range L, ∑ k, ∑ r, ∫ ω, F i k r ω ^ 2 := by
            simp_rw [Finset.sum_comm (t := Finset.range L)]
        _ ≤ ∑ _i ∈ Finset.range L, (n : ℝ) * s ^ 2 * s₀ ^ 2 :=
            Finset.sum_le_sum fun i hi => htotal i (Finset.mem_range.mp hi)
        _ = _ := by simp; ring
    refine ⟨hD ▸ integrable_finsetSum _ (fun k _ => integrable_finsetSum _ fun r _ => hint k r),
      hupper, fun hα => hupper.trans ?_⟩
    have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr hL
    have heq : (L : ℝ) * s ^ 2 = (L : ℝ) ^ (1 - 2 * α) * c ^ 2 := by
      dsimp [s]
      rw [mul_pow, rpow_sq_eq hLpos, show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring,
        Real.rpow_add hLpos, Real.rpow_one]
      ring
    have hr : (L : ℝ) ^ (1 - 2 * α) ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hL) (by linarith)
    calc (n : ℝ) * L * s ^ 2 * s₀ ^ 2 = ((L : ℝ) * s ^ 2) * ((n : ℝ) * s₀ ^ 2) := by ring
      _ = (L : ℝ) ^ (1 - 2 * α) * ((n : ℝ) * c ^ 2 * s₀ ^ 2) := by rw [heq]; ring
      _ ≤ _ := mul_le_of_le_one_left (by positivity) hr
  · intro c α s₀ B u hα hcs hLp _ horth hvar M X
    have hX (s : ℝ) (L : ℕ) (ω : Ω) : X s L ω 0 0 = ∑ i ∈ Finset.range L, s * u i ω := by
      induction L with
      | zero => simp [X]
      | succ L ih =>
        rw [Finset.sum_range_succ, ← ih]
        change Ops.hyperUpdate s (X s L ω) M (fun _ => 1) (fun _ => u L ω) 0 0 = _
        simp [Ops.hyperUpdate_apply, M, hone]
    have hm (s : ℝ) (L : ℕ) : (∫ ω, (X s L ω 0 0) ^ 2) = (L : ℝ) * (s ^ 2 * s₀ ^ 2) := by
      simp_rw [hX]
      rw [integral_sq_orthogonal_sum _ (fun i ω => s * u i ω) (fun i _ => (hLp i).const_mul s)]
      · simp_rw [mul_pow, integral_const_mul, hvar]
        simp
      · intro i _ j _ hij
        simp_rw [show ∀ ω, s * u i ω * (s * u j ω) = s ^ 2 * (u i ω * u j ω) from fun _ => by ring]
        rw [integral_const_mul, horth i j hij, mul_zero]
    have hpos : 0 < c ^ 2 * s₀ ^ 2 := by rw [← mul_pow]; exact sq_pos_of_ne_zero hcs
    have ht : Tendsto (fun L : ℕ => (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * s₀ ^ 2)) atTop atTop :=
      by
        have hpow : Tendsto (fun L : ℕ => (L : ℝ) ^ (1 - 2 * α)) atTop atTop :=
          (tendsto_rpow_atTop (by linarith)).comp tendsto_natCast_atTop_atTop
        simpa only [mul_comm] using hpow.const_mul_atTop hpos
    obtain ⟨L₀, hL₀⟩ := eventually_atTop.mp (ht.eventually_gt_atTop B)
    refine ⟨max 1 L₀, fun L hL => ?_⟩
    have hLpos : (0 : ℝ) < L := Nat.cast_pos.mpr ((le_max_left 1 L₀).trans hL)
    rw [hm, mul_pow, rpow_sq_eq hLpos]
    have heq : (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * s₀ ^ 2) =
        (L : ℝ) * (c ^ 2 * (L : ℝ) ^ (2 * (-α)) * s₀ ^ 2) := by
      rw [show (1 : ℝ) - 2 * α = 1 + 2 * (-α) by ring, Real.rpow_add hLpos, Real.rpow_one]
      ring
    exact heq ▸ hL₀ L ((le_max_right 1 L₀).trans hL)

end TensorEngine
