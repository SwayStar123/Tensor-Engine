import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Topology.Algebra.Order.LiminfLimsup
import Mathlib.Analysis.ODE.DiscreteGronwall
import TensorEngine.Proofs.Readouts.Composition

/-!
# Width transfer of the expected loss and of near-optimal hyperparameters

Bounded-Lipschitz closeness of two loss laws plus a uniform `p`-th moment bound gives closeness of the
means (clip at `±M`); a uniformly close objective transfers approximate minimisers; and a causal chain
of readout maps (`causalRun`, the scalar instance of `causalExecution`) propagates per-stage errors with
the explicit product of `(1 + Lipschitz)` factors.
-/

namespace TensorEngine.Readouts

/-- Uniform objective error transfers an approximate minimizer with twice the error. -/
theorem approximate_minimizer_transfer {H : Type*} [Nonempty H]
    (md m : H → ℝ) (eps eps' : ℝ) (hstar hd : H)
    (hunif : ∀ h, |md h - m h| ≤ eps)
    (hmin : ∀ h, m hstar ≤ m h)
    (happrox : md hd ≤ sInf (Set.range md) + eps') :
    m hd - m hstar ≤ 2 * eps + eps' := by
  have hinf : sInf (Set.range md) ≤ md hstar := by
    apply csInf_le
    · refine ⟨m hstar - eps, ?_⟩
      rintro y ⟨h, rfl⟩
      have herr := (abs_le.mp (hunif h)).1
      have hm := hmin h
      linarith
    · exact Set.mem_range_self hstar
  have hd_err : m hd ≤ md hd + eps := by
    have := (abs_le.mp (hunif hd)).1
    linarith
  have hs_err : md hstar ≤ m hstar + eps := by
    have := (abs_le.mp (hunif hstar)).2
    linarith
  linarith

private theorem integral_tail_bound {S : Type*} [MeasurableSpace S]
    (ρ : MeasureTheory.Measure S) (Z clip : S → ℝ) (p C M : ℝ) (hM0 : 0 < M)
    (hZi : MeasureTheory.Integrable Z ρ) (hcZi : MeasureTheory.Integrable clip ρ)
    (hZp : MeasureTheory.Integrable (fun ω => |Z ω| ^ p) ρ)
    (hZC : ∫ ω, |Z ω| ^ p ∂ρ ≤ C)
    (htail : ∀ ω, |Z ω - clip ω| ≤ |Z ω| ^ p * M ^ (1 - p)) :
    |∫ ω, Z ω ∂ρ - ∫ ω, clip ω ∂ρ| ≤ C * M ^ (1 - p) := by
  rw [← MeasureTheory.integral_sub hZi hcZi]
  have hi := MeasureTheory.norm_integral_le_of_norm_le
    (f := fun ω => Z ω - clip ω) (hZp.const_mul (M ^ (1 - p)))
    (Filter.Eventually.of_forall fun ω => by
      simpa [Real.norm_eq_abs, abs_mul, abs_of_nonneg (Real.rpow_nonneg hM0.le (1 - p)), mul_comm]
        using htail ω)
  calc
    |∫ ω, Z ω - clip ω ∂ρ| ≤ ∫ ω, M ^ (1 - p) * |Z ω| ^ p ∂ρ := by
      simpa [Real.norm_eq_abs] using hi
    _ = M ^ (1 - p) * ∫ ω, |Z ω| ^ p ∂ρ := MeasureTheory.integral_const_mul _ _
    _ ≤ M ^ (1 - p) * C := mul_le_mul_of_nonneg_left hZC (Real.rpow_nonneg hM0.le _)
    _ = C * M ^ (1 - p) := mul_comm _ _

/-- If every `1`-bounded `1`-Lipschitz test separates the laws of `X` and `Y` by at most `δ` and
both have `p`-th absolute moment at most `C` (`p > 1`), their means differ by at most
`M δ + 2 C M^{1-p}` for every `M ≥ 1`. -/
theorem mean_diff_le_of_bl {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω']
    (μ : MeasureTheory.Measure Ω) (ν : MeasureTheory.Measure Ω')
    [MeasureTheory.IsProbabilityMeasure μ] [MeasureTheory.IsProbabilityMeasure ν]
    (X : Ω → ℝ) (Y : Ω' → ℝ) (hX : Measurable X) (hY : Measurable Y) (p C δ M : ℝ) (hp : 1 < p)
    (hM : 1 ≤ M)
    (hXp : MeasureTheory.Integrable (fun ω => |X ω| ^ p) μ) (hYp : MeasureTheory.Integrable (fun ω => |Y ω| ^ p) ν)
    (hXC : ∫ ω, |X ω| ^ p ∂μ ≤ C) (hYC : ∫ ω, |Y ω| ^ p ∂ν ≤ C)
    (hbl : ∀ f : ℝ → ℝ, (∀ x, |f x| ≤ 1) → LipschitzWith 1 f →
      |∫ ω, f (X ω) ∂μ - ∫ ω, f (Y ω) ∂ν| ≤ δ) :
    |∫ ω, X ω ∂μ - ∫ ω, Y ω ∂ν| ≤ M * δ + 2 * C * M ^ (1 - p) := by
  let clip : ℝ → ℝ := fun x => max (-M) (min x M)
  have hM0 : 0 < M := lt_of_lt_of_le zero_lt_one hM
  have hp0 : 0 < p - 1 := sub_pos.mpr hp
  have clip_bound (x : ℝ) : |clip x| ≤ M := by
    dsimp [clip]
    rw [abs_le]
    constructor <;> simp [hM0.le]
  have clip_lip : LipschitzWith 1 clip := by
    simpa [clip, Function.comp_def] using
      (LipschitzWith.id.min_const M).const_max (-M)
  have tail_bound (x : ℝ) : |x - clip x| ≤ |x| ^ p * M ^ (1 - p) := by
    by_cases hx : |x| ≤ M
    · have hxmin : -M ≤ x := by
        rw [abs_le] at hx
        exact hx.1
      have hxmax : x ≤ M := by
        rw [abs_le] at hx
        exact hx.2
      simp [clip, min_eq_left hxmax, max_eq_right hxmin,
        mul_nonneg (Real.rpow_nonneg (abs_nonneg x) p) (Real.rpow_nonneg hM0.le (1 - p))]
    · have hMx : M ≤ |x| := le_of_not_ge hx
      have hx0 : 0 < |x| := lt_of_lt_of_le hM0 hMx
      have hpow : M ^ (p - 1) ≤ |x| ^ (p - 1) :=
        Real.rpow_le_rpow hM0.le hMx hp0.le
      have hMp : 0 < M ^ (p - 1) := Real.rpow_pos_of_pos hM0 _
      have hrewrite : |x| ^ p * M ^ (1 - p) = |x| * (|x| ^ (p - 1) / M ^ (p - 1)) := by
        have hxp : |x| ^ p = |x| * |x| ^ (p - 1) := by
          calc
            |x| ^ p = |x| ^ (1 + (p - 1)) := by
              congr 1
              ring
            _ = |x| ^ 1 * |x| ^ (p - 1) := Real.rpow_add hx0 1 (p - 1)
            _ = |x| * |x| ^ (p - 1) := by rw [Real.rpow_one]
        have hmn : M ^ (1 - p) = (M ^ (p - 1))⁻¹ := by
          rw [show 1 - p = -(p - 1) by ring, Real.rpow_neg hM0.le]
        rw [hxp, hmn, div_eq_mul_inv]
        ring
      have hratio : 1 ≤ |x| ^ (p - 1) / M ^ (p - 1) :=
        (le_div_iff₀ hMp).2 (by simpa using hpow)
      rw [hrewrite]
      calc
        |x - clip x| ≤ |x| := by
          dsimp [clip]
          rcases le_total x (-M) with hleft | hleft
          · rw [min_eq_left (hleft.trans (neg_le_self hM0.le)), max_eq_left hleft]
            rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
            linarith
          · rcases le_total x M with hright | hright
            · rw [min_eq_left hright, max_eq_right hleft]
              simp
            · rw [min_eq_right hright, max_eq_right (by linarith)]
              rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]
              linarith
        _ ≤ |x| * (|x| ^ (p - 1) / M ^ (p - 1)) :=
          le_mul_of_one_le_right (abs_nonneg x) hratio
  have moment_controls (x : ℝ) : |x| ≤ 1 + |x| ^ p := by
    by_cases hx : |x| ≤ 1
    · exact hx.trans (le_add_of_nonneg_right (Real.rpow_nonneg (abs_nonneg x) p))
    · have hx1 : 1 ≤ |x| := le_of_not_ge hx
      have := Real.rpow_le_rpow_of_exponent_le hx1 (le_of_lt hp)
      simpa using this.trans (le_add_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 1))
  have hXi : MeasureTheory.Integrable X μ := by
    apply ((MeasureTheory.integrable_const 1).add hXp).mono' hX.aestronglyMeasurable
    exact Filter.Eventually.of_forall fun ω => by
      simpa [Real.norm_eq_abs] using moment_controls (X ω)
  have hYi : MeasureTheory.Integrable Y ν := by
    apply ((MeasureTheory.integrable_const 1).add hYp).mono' hY.aestronglyMeasurable
    exact Filter.Eventually.of_forall fun ω => by
      simpa [Real.norm_eq_abs] using moment_controls (Y ω)
  have hcX : MeasureTheory.Integrable (fun ω => clip (X ω)) μ := by
    apply (MeasureTheory.integrable_const M).mono'
      (clip_lip.continuous.measurable.comp hX).aestronglyMeasurable
    exact Filter.Eventually.of_forall fun ω => by
      simpa [Real.norm_eq_abs] using clip_bound (X ω)
  have hcY : MeasureTheory.Integrable (fun ω => clip (Y ω)) ν := by
    apply (MeasureTheory.integrable_const M).mono'
      (clip_lip.continuous.measurable.comp hY).aestronglyMeasurable
    exact Filter.Eventually.of_forall fun ω => by
      simpa [Real.norm_eq_abs] using clip_bound (Y ω)
  have htest := hbl (fun x => clip x / M) (fun x => by
    rw [abs_div, abs_of_pos hM0]
    exact (div_le_one hM0).2 (clip_bound x)) (by
      refine LipschitzWith.of_dist_le_mul fun x y => ?_
      rw [Real.dist_eq, Real.dist_eq, div_sub_div_same, abs_div, abs_of_pos hM0]
      have hl := clip_lip.dist_le_mul x y
      rw [Real.dist_eq, Real.dist_eq] at hl
      calc
        |clip x - clip y| / M ≤ |x - y| / M := (div_le_div_iff_of_pos_right hM0).2 (by simpa using hl)
        _ ≤ 1 * |x - y| := by
          rw [one_mul]
          exact (div_le_iff₀ hM0).2 (by nlinarith [abs_nonneg (x - y)]))
  have hclip : |∫ ω, clip (X ω) ∂μ - ∫ ω, clip (Y ω) ∂ν| ≤ M * δ := by
    rw [MeasureTheory.integral_div, MeasureTheory.integral_div] at htest
    have hm := mul_le_mul_of_nonneg_left htest hM0.le
    calc
      |∫ ω, clip (X ω) ∂μ - ∫ ω, clip (Y ω) ∂ν| =
          M * |(∫ ω, clip (X ω) ∂μ) / M - (∫ ω, clip (Y ω) ∂ν) / M| := by
            rw [← sub_div, abs_div, abs_of_pos hM0]
            field_simp
      _ ≤ M * δ := hm
  have htailX := integral_tail_bound μ X (fun ω => clip (X ω)) p C M hM0 hXi hcX hXp hXC
    (fun ω => tail_bound (X ω))
  have htailY := integral_tail_bound ν Y (fun ω => clip (Y ω)) p C M hM0 hYi hcY hYp hYC
    (fun ω => tail_bound (Y ω))
  calc
    |∫ ω, X ω ∂μ - ∫ ω, Y ω ∂ν| ≤
        |∫ ω, X ω ∂μ - ∫ ω, clip (X ω) ∂μ| +
        |∫ ω, clip (X ω) ∂μ - ∫ ω, clip (Y ω) ∂ν| +
        |∫ ω, clip (Y ω) ∂ν - ∫ ω, Y ω ∂ν| := by
          rw [show (∫ ω, X ω ∂μ) - ∫ ω, Y ω ∂ν =
            ((∫ ω, X ω ∂μ) - ∫ ω, clip (X ω) ∂μ) +
            ((∫ ω, clip (X ω) ∂μ) - ∫ ω, clip (Y ω) ∂ν) +
            ((∫ ω, clip (Y ω) ∂ν) - ∫ ω, Y ω ∂ν) by ring]
          exact abs_add_three (∫ ω, X ω ∂μ - ∫ ω, clip (X ω) ∂μ)
            (∫ ω, clip (X ω) ∂μ - ∫ ω, clip (Y ω) ∂ν)
            (∫ ω, clip (Y ω) ∂ν - ∫ ω, Y ω ∂ν)
    _ ≤ C * M ^ (1 - p) + M * δ + C * M ^ (1 - p) := by
      gcongr
      simpa [abs_sub_comm] using htailY
    _ = M * δ + 2 * C * M ^ (1 - p) := by ring

/-- The causal execution of readout maps `T r : (Fin R → ℝ) → ℝ`: stage `r` reads the readouts
already produced (coordinates `< r`; later coordinates are `0` when it runs). -/
noncomputable def causalRun {R : ℕ} (T : Fin R → (Fin R → ℝ) → ℝ) : Fin R → ℝ :=
  (List.finRange R).foldl (fun z r => Function.update z r (T r z)) 0

private noncomputable def causalPrefix {R : ℕ} (T : Fin R → (Fin R → ℝ) → ℝ) (n : ℕ) :
    Fin R → ℝ :=
  ((List.finRange R).take n).foldl (fun z r => Function.update z r (T r z)) 0

private lemma causalPrefix_succ {R : ℕ} (T : Fin R → (Fin R → ℝ) → ℝ) (n : ℕ)
    (hn : n < R) :
    causalPrefix T (n + 1) = Function.update (causalPrefix T n) ⟨n, hn⟩ (T ⟨n, hn⟩ (causalPrefix T n)) := by
  simp [causalPrefix, List.take_add_one, List.getElem_finRange, hn, List.foldl_append]

/-- If each limit stage is `L r`-Lipschitz in the earlier readouts (sum norm) and each
finite stage is within `α r` of its limit everywhere, the executed readouts differ in sum norm by at
most `Σ_k α_k Π_{j > k} (1 + L_j)`. -/
theorem causalRun_sum_dist_le {R : ℕ} (T T' : Fin R → (Fin R → ℝ) → ℝ) (L α : Fin R → ℝ)
    (hL : ∀ r, 0 ≤ L r)
    (hlip : ∀ r (z w : Fin R → ℝ), |T r z - T r w| ≤ L r * ∑ j ∈ Finset.univ.filter (· < r), |z j - w j|)
    (happrox : ∀ r z, |T' r z - T r z| ≤ α r) :
    ∑ r, |causalRun T' r - causalRun T r| ≤
      ∑ k, α k * ∏ j ∈ Finset.univ.filter (k < ·), (1 + L j) := by
  let u : ℕ → ℝ := fun n =>
    ∑ r ∈ Finset.univ.filter (fun r : Fin R => r.val < min n R),
      |causalPrefix T' (min n R) r - causalPrefix T (min n R) r|
  let b : ℕ → ℝ := fun n => if hn : n < R then α ⟨n, hn⟩ else 0
  let c : ℕ → ℝ := fun n => if hn : n < R then L ⟨n, hn⟩ else 0
  have hu0 : u 0 = 0 := by
    simp [u]
  have hu : ∀ n < R, u (n + 1) ≤ (1 + c n) * u n + b n := by
    intro n hn
    let r : Fin R := ⟨n, hn⟩
    let s := Finset.univ.filter (fun j : Fin R => j.val < n)
    have hrs : r ∉ s := by
      simp [r, s]
    have hset : Finset.univ.filter (fun j : Fin R => j.val < n + 1) = insert r s := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, s]
      constructor
      · intro hj
        by_cases heq : j = r
        · exact Or.inl heq
        · right
          have hne : j.val ≠ n := by
            intro hval
            apply heq
            exact Fin.ext hval
          omega
      · rintro (rfl | hj)
        · simp [r]
        · omega
    have hprev (j : Fin R) (hj : j ∈ s) :
        causalPrefix T' (n + 1) j = causalPrefix T' n j ∧
          causalPrefix T (n + 1) j = causalPrefix T n j := by
      have hjr : j ≠ r := by
        intro h
        subst j
        exact hrs hj
      have hjr' : j ≠ (⟨n, hn⟩ : Fin R) := by simpa [r] using hjr
      simp [causalPrefix_succ T' n hn, causalPrefix_succ T n hn, Function.update, hjr']
    have hnew :
        |causalPrefix T' (n + 1) r - causalPrefix T (n + 1) r| ≤
          α r + L r * u n := by
      unfold r
      rw [causalPrefix_succ T' n hn, causalPrefix_succ T n hn]
      simp only [Function.update_self]
      calc
        |T' r (causalPrefix T' n) - T r (causalPrefix T n)| ≤
            |T' r (causalPrefix T' n) - T r (causalPrefix T' n)| +
              |T r (causalPrefix T' n) - T r (causalPrefix T n)| := by
                exact abs_sub_le _ _ _
        _ ≤ α r + L r * ∑ j ∈ Finset.univ.filter (· < r),
              |causalPrefix T' n j - causalPrefix T n j| := by
                gcongr
                · exact happrox r _
                · exact hlip r _ _
        _ = α r + L r * u n := by
          congr 2
          apply Finset.sum_congr
          · ext j
            simp [r, Fin.lt_def]
          · intro j hj
            simp [min_eq_left (Nat.le_of_lt hn)]
    rw [show u (n + 1) =
        |causalPrefix T' (n + 1) r - causalPrefix T (n + 1) r| + u n by
      simp only [u, min_eq_left (Nat.le_of_lt hn), min_eq_left (by omega : n + 1 ≤ R), hset,
        Finset.sum_insert hrs]
      congr 1
      apply Finset.sum_congr rfl
      intro j hj
      rw [(hprev j hj).1, (hprev j hj).2]]
    simp only [c, b, dif_pos hn]
    nlinarith [hnew, hL r]
  have hgr := discrete_gronwall_prod_general (n₀ := 0) (u := u) (c := fun n => 1 + c n)
    (b := b) (fun n _ => by
      by_cases hn : n < R
      · exact hu n hn
      · have hmin : min n R = R := min_eq_right (Nat.not_lt.mp hn)
        have hmin' : min (n + 1) R = R := min_eq_right (by omega)
        have heq : u (n + 1) = u n := by simp only [u, hmin, hmin']
        simp only [b, c, dif_neg hn, add_zero, one_mul]
        exact heq.le)
    (fun n _ => by
      simp only [c]
      split
      · rename_i hn
        have := hL (⟨n, hn⟩ : Fin R)
        linarith
      · norm_num) (by omega : 0 ≤ R)
  rw [hu0, zero_mul, zero_add] at hgr
  have hleft : u R = ∑ r, |causalRun T' r - causalRun T r| := by
    simp [u, causalPrefix, causalRun, List.take_of_length_le]
  rw [hleft] at hgr
  calc
    ∑ r, |causalRun T' r - causalRun T r| ≤
        ∑ k ∈ Finset.Ico 0 R, b k * ∏ i ∈ Finset.Ico (k + 1) R, (1 + c i) := hgr
    _ = ∑ k, α k * ∏ j ∈ Finset.univ.filter (k < ·), (1 + L j) := by
      rw [Finset.sum_fin_eq_sum_range]
      apply Finset.sum_congr
      · ext k
        simp
      · intro k hk
        have hkR : k < R := by simpa using hk
        rw [show b k = α (⟨k, hkR⟩ : Fin R) by simp [b, hkR]]
        simp only [dif_pos hkR]
        congr 1
        apply Finset.prod_bij (fun i (hi : i ∈ Finset.Ico (k + 1) R) =>
          (⟨i, (Finset.mem_Ico.mp hi).2⟩ : Fin R))
        · intro i hi
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def]
          exact (Finset.mem_Ico.mp hi).1
        · intro i hi j hj h
          exact congrArg Fin.val h
        · intro j hj
          refine ⟨j.val, ?_, ?_⟩
          · simp only [Finset.mem_Ico]
            simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def] at hj
            exact ⟨hj, j.isLt⟩
          · exact Fin.ext rfl
        · intro i hi
          have hiR := (Finset.mem_Ico.mp hi).2
          simp [c, hiR]

/-- Scalar stage `n < R` as a state field over a one-point hyperparameter space: it writes coordinate `n`. -/
noncomputable def scalarStage {R : ℕ} (T : Fin R → C(Fin R → ℝ, ℝ)) (n : ℕ) :
    C(Unit × (Fin R → ℝ), Fin R → ℝ) :=
  if hn : n < R then
    ⟨fun p => Function.update p.2 ⟨n, hn⟩ (T ⟨n, hn⟩ p.2),
      continuous_snd.update _ ((T ⟨n, hn⟩).continuous.comp continuous_snd)⟩
  else ContinuousMap.snd

/-- `causalRun` of continuous scalar stages is `causalExecution` of their state fields from the zero state. -/
theorem causalRun_eq_causalExecution {R : ℕ} (T : Fin R → C(Fin R → ℝ, ℝ)) :
    causalRun (fun r => T r) = causalExecution (scalarStage T) (ContinuousMap.const Unit 0) R () := by
  have h : ∀ n ≤ R, causalExecution (scalarStage T) (ContinuousMap.const Unit 0) n () =
      causalPrefix (fun r => T r) n := by
    intro n
    induction n with
    | zero => intro _; simp [causalExecution, causalPrefix]
    | succ n ih =>
        intro hn
        have hlt : n < R := by omega
        rw [causalPrefix_succ _ n hlt, ← ih hlt.le]
        simp [causalExecution, evaluateAlong, scalarStage, hlt]
  rw [h R le_rfl]
  simp [causalPrefix, causalRun, List.take_of_length_le]

end TensorEngine.Readouts
