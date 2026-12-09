import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimRate.Support
import TensorEngine.Proofs.VardimRate.Witnesses

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
variable {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

namespace Forward

/-- The product of two prefix inputs, whose class average is a within-matrix Gram entry. -/
def gramTest (T k a b : ℕ) (u : Fin k → ℝ) : ℝ :=
  inp (fun _ => 1) (rowGate S T) k a u * inp (fun _ => 1) (rowGate S T) k b u

omit [Fintype C] [Nonempty C] in
/-- A moment-free program's Gram tests ignore frozen moments. -/
theorem gramTest_freeze (hmf : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) (α : ℕ → ℝ) :
    gramTest (S.freeze α) T = gramTest S T := by
  unfold gramTest
  rw [rowGate_freeze S hmf]

omit [Fintype C] [Nonempty C] in
/-- A Gram test is a product of two inputs of degree `p`, so it has degree `2p + 1`. -/
theorem gramTest_pl (P : PLProgram S T L p) (k a b : ℕ) :
    ∃ Lf : ℝ, Limits.PseudoLipschitz (gramTest S T k a b) Lf (2 * p + 1) := by
  -- Each prefix input is either a restricted gate of degree p or identically zero.
  have hinp (j : ℕ) : Limits.PseudoLipschitz (inp (fun _ => 1) (rowGate S T) k j) |L| p := by
    intro u u'
    by_cases hjk : j ≤ k
    · by_cases hjT : j < T
      · simp only [inp, dif_pos hjk, one_mul, rowGate, if_pos hjT]
        let r (w : Fin k → ℝ) : Fin j → ℝ := fun i => w (Fin.castLE hjk i)
        have hb := (S.rowInput_pseudoLipschitz P hjT j).abs_const (r u) (r u')
        have hd : ‖r u - r u'‖ ≤ ‖u - u'‖ := norm_comp_castLE_le hjk (u - u')
        calc
          |S.rowInput (r u) j - S.rowInput (r u') j|
              ≤ |L| * (1 + ‖r u‖ + ‖r u'‖) ^ p * ‖r u - r u'‖ := hb
          _ ≤ |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by
            gcongr
            · exact norm_comp_castLE_le hjk u
            · exact norm_comp_castLE_le hjk u'
      · simp only [inp, dif_pos hjk, rowGate, if_neg hjT, mul_zero, sub_self, abs_zero]
        positivity
    · simp only [inp, dif_neg hjk, sub_self, abs_zero]
      positivity
  refine ⟨_, ?_⟩
  rw [two_mul]
  exact Programs.PseudoLipschitz.mul' (hinp a) (hinp b)

omit [Nonempty C] in
/-- Each within-matrix Gram entry is a class average at its original source width, of the Gram test with the
    moments of the cropped history frozen. -/
theorem sampleGram_eq_linearAverage (hf : S.Forward T) {k : ℕ} (hk : k < T) {a b : ℕ} (ha : a ≤ k)
    (hb : b ≤ k) (hm : S.mat a = S.mat b) (n : C → ℕ) (hn : ∀ c, 0 < n c) (E : Seeds n T) :
    sampleGram S n T k E a b = linearAverage n (S.inputClass a)
      (gramTest (S.freeze fun t => moments S n (cropHistory S n (resampled S (fun _ => false) n T k E)) t) T k a b)
      (sampleFactor S n T k E) E := by
  -- Both forward uses read the source class of their common matrix.
  let c := S.inputClass a
  have hbc : S.inputClass b = c := by
    simp [c, Spec.inputClass, hf a (ha.trans_lt hk), hf b (hb.trans_lt hk), hm]
  let G := resampled S (fun _ => false) n T k E
  let β : ℕ → ℝ := fun t => moments S n (cropHistory S n G) t
  let x := inp (fun _ => 1) (rowGate (S.freeze β) T) k
  have hwidth : n c ≤ outerWidth n := Finset.le_sup (Finset.mem_univ c)
  have hq : (outerWidth n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr ((hn c).trans_le hwidth).ne'
  let r := Real.sqrt (outerWidth n) / Real.sqrt (n c)
  have hr : r ^ 2 = (outerWidth n : ℝ) / n c := by
    simp only [r, div_pow, Real.sq_sqrt (Nat.cast_nonneg (outerWidth n)),
      Real.sq_sqrt (Nat.cast_nonneg (n c))]
  -- Each padded input carries one width factor on the active rows.
  have hx (j : ℕ) (hj : j ≤ k) (hc : S.inputClass j = c) (i : Fin (outerWidth n)) :
      GenX.xin (paddedInput S T n) G j i = if i.val < n c then r * x j (G i) else 0 := by
    have hs : S.source (S.mat j) = c := by
      rw [← hc]
      simp [Spec.inputClass, hf j (hj.trans_lt hk)]
    -- The prefix's moments below j are those of the whole history.
    have hβ : rowGate (S.freeze fun t => moments S n (natRows fun i (s : Fin j) => G i (Fin.castLE hj s)) t) T j =
        rowGate (S.freeze β) T j := rowGate_freeze_congr S T fun t ht => by
      rw [moments_natRows]
      exact moments_congr S n _ _ t ht.le (ht.le.trans hj) fun _ => rfl
    simp only [GenX.xin, dif_pos hj, paddedInput, hc, hs, r, x, inp, one_mul, hβ]
  have hprod (i : Fin (outerWidth n)) :
      GenX.xin (paddedInput S T n) G a i * GenX.xin (paddedInput S T n) G b i =
        if i.val < n c then r ^ 2 * gramTest (S.freeze β) T k a b (G i) else 0 := by
    rw [hx a ha rfl, hx b hb hbc]
    by_cases hi : i.val < n c
    · simp only [if_pos hi, gramTest]
      ring
    · simp only [if_neg hi, zero_mul]
  calc
    sampleGram S n T k E a b = (∑ i : Fin (outerWidth n),
        if i.val < n c then r ^ 2 * gramTest (S.freeze β) T k a b (G i) else 0) / outerWidth n := by
      change (∑ i, GenX.xin (paddedInput S T n) G a i * GenX.xin (paddedInput S T n) G b i) /
        (outerWidth n : ℝ) = _
      simp only [hprod]
    -- Drop the zero padding and cancel its squared scale against the outer width.
    _ = (r ^ 2 * ∑ i : Fin (n c), gramTest (S.freeze β) T k a b (G (rowIndex n c i))) / outerWidth n := by
      simp only [sum_pad hwidth (fun i => r ^ 2 * gramTest (S.freeze β) T k a b (G i)), rowIndex, Finset.mul_sum]
    _ = (∑ i : Fin (n c), gramTest (S.freeze β) T k a b (G (rowIndex n c i))) / n c := by
      rw [hr, div_mul_comm, mul_div_cancel_right₀ _ hq]
    -- On each retained row the resampled history is the sample factor applied to its innovations.
    _ = _ := by
      simp only [linearAverage, G, resampled_row S n hk.le E]
      rfl

omit [Nonempty C] in
/-- Appending an instruction leaves the earlier Gram entries unchanged. -/
theorem sampleGram_succ (n : C → ℕ) {k : ℕ} (E : Seeds n T) {a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) :
    sampleGram S n T (k + 1) E a b = sampleGram S n T k E a b := by
  -- Dropping the last innovation column recovers the same prefix of E.
  have hx (c : ℕ) (hc : c ≤ k) :
      GenX.xin (paddedInput S T n) (resampled S (fun _ => false) n T (k + 1) E) c =
        GenX.xin (paddedInput S T n) (resampled S (fun _ => false) n T k E) c :=
    StableDeg.xin_resGen_succ S.mat (fun _ => false) (X := paddedInput S T n) hc (prefixRows (n := n) (k + 1) E)
  exact congrArg₂ (ip (n := outerWidth n)) (hx a ha) (hx b hb)

omit [Nonempty C] in
private theorem sampleFactor_succ_entry (n : C → ℕ) {k : ℕ} (E : Seeds n T) (a t : Fin (k + 1)) :
    sampleFactor S n T (k + 1) E a t = cholRec S.mat (sampleGram S n T k E) a t := by
  -- Row a reads only inner products of inputs through a, including the case a = k.
  have ha : (a : ℕ) ≤ k := Nat.le_of_lt_succ a.isLt
  exact cholRec_congr S.mat a (fun c d hc hd => sampleGram_succ S n E (hc.trans ha) (hd.trans ha)) t

/-- Assemble an appended coefficient row and the previous block along any filter. -/
theorem sampleFactor_succ_tendsto {ι : Type*} {l : Filter ι} {k : ℕ} (n : ι → C → ℕ)
    (E : (z : ι) → Seeds (n z) T)
    (hA : Tendsto (fun z => sampleFactor S (n z) T k (E z)) l (𝓝 (refFactor S T k)))
    (hrow : ∀ t : Fin (k + 1), Tendsto (fun z => cholRec S.mat (sampleGram S (n z) T k (E z)) k t) l
      (𝓝 (cholRec S.mat (refGram S T k) k t))) :
    Tendsto (fun z => sampleFactor S (n z) T (k + 1) (E z)) l (𝓝 (refFactor S T (k + 1))) := by
  refine tendsto_pi_nhds.2 fun a => tendsto_pi_nhds.2 fun t => ?_
  simp only [sampleFactor_succ_entry S (n _) (E _) a t]
  refine Fin.lastCases ?_ (fun i => ?_) a
  · -- The last reference row is the Cholesky row of the previous Gram matrix.
    simpa only [refFactor, limStage, Fin.lastCases_last, Fin.val_last] using hrow t
  · by_cases ht : (t : ℕ) < k
    · -- An earlier row agrees with an entry of the previous block.
      simpa only [sampleFactor, refFactor, limStage, Fin.lastCases_castSucc, Fin.coe_castSucc, dif_pos ht]
        using (tendsto_pi_nhds.1 (tendsto_pi_nhds.1 hA i) ⟨t, ht⟩)
    · -- The extra column of every earlier row is zero in both factors.
      have hit : (i : ℕ) < (t : ℕ) := i.isLt.trans_le (le_of_not_gt ht)
      simpa only [refFactor, limStage, Fin.lastCases_castSucc, Fin.coe_castSucc, dif_neg ht,
        fun z => cholRec_gt S.mat (sampleGram S (n z) T k (E z)) hit] using tendsto_const_nhds

section Generic

variable {ι : Type*} {l : Filter ι} (n : ι → C → ℕ) (E : (z : ι) → Seeds (n z) T)

omit [Nonempty C] [DecidableEq C] in
/-- A class average with converging linear row coefficients, along any filter with fixed PL averages of degree at most
`d` (any degree at `k = 0`, where tests are constants). -/
theorem linearAverage_tendsto_of {d : ℕ}
    (hfix : ∀ k ≤ T, ∀ (c : C) (g : (Fin k → ℝ) → ℝ) (L : ℝ) (q : ℕ), Limits.PseudoLipschitz g L q →
      k = 0 ∨ q ≤ d → Tendsto (fun z => rowAverage (n z) c g (E z)) l (𝓝 (∫ ξ, g ξ ∂stdPi k)))
    {k : ℕ} (hk : k ≤ T) (c : C) {f : (Fin k → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf)
    (hd : k = 0 ∨ pf ≤ d) {Λ : ι → Fin k → Fin k → ℝ} {A₀ : Fin k → Fin k → ℝ} (hΛ : Tendsto Λ l (𝓝 A₀)) :
    Tendsto (fun z => linearAverage (n z) c f (Λ z) (E z)) l (𝓝 (∫ ξ, f (mv A₀ ξ) ∂stdPi k)) := by
  obtain ⟨w, Lw, hw, hrow⟩ := linear_test_envelope A₀ hf
  exact linearAverage_tendsto (Λ := Λ) c n E hrow hΛ (hfix k hk c w Lw pf hw hd)
    (hfix k hk c _ _ _ (Programs.PseudoLipschitz.comp_mv hf A₀) hd)

/-- The coefficient factors converge stage by stage along any filter with fixed PL averages of degree at most `d`
(Gram tests have degree `2p + 1` and arise from stage 1 only with two MatMuls), eventual positivity and exact zero
pivots. -/
theorem sampleFactor_tendsto_of (P : PLProgram S T L p) (hf : S.Forward T) {d : ℕ} (hd : 2 ≤ T → 2 * p + 1 ≤ d)
    (hfix : ∀ k ≤ T, ∀ (c : C) (g : (Fin k → ℝ) → ℝ) (L : ℝ) (q : ℕ), Limits.PseudoLipschitz g L q →
      k = 0 ∨ q ≤ d → Tendsto (fun z => rowAverage (n z) c g (E z)) l (𝓝 (∫ ξ, g ξ ∂stdPi k)))
    (hpos : ∀ᶠ z in l, ∀ c, 0 < n z c)
    (hzero : ∀ k ≤ T, ∀ u < k, cholRec S.mat (refGram S T k) u u = 0 →
      ∀ᶠ z in l, cholRec S.mat (sampleGram S (n z) T k (E z)) u u = 0) :
    ∀ k ≤ T, Tendsto (fun z => sampleFactor S (n z) T k (E z)) l (𝓝 (refFactor S T k)) := by
  intro k
  induction k with
  | zero => exact fun _ => tendsto_const_nhds.congr fun _ => Subsingleton.elim _ _
  | succ k ih =>
    intro hk
    have hlt : k < T := hk
    have hA := ih hlt.le
    refine sampleFactor_succ_tendsto S n E hA fun t => ?_
    refine cholRec_tendsto S.mat k (fun z => sampleGram S (n z) T k (E z)) (refGram S T k)
      (fun a ha b hb hm => ?_) (fun u hu _ h0 => hzero k hlt.le u hu h0) t
    -- Each Gram entry is a class average along the converging factors; from two MatMuls on it has degree 2p + 1.
    obtain ⟨Lf, hpl⟩ := gramTest_pl S P k a b
    have hdeg : k = 0 ∨ 2 * p + 1 ≤ d := by
      rcases Nat.eq_zero_or_pos k with h | h
      · exact Or.inl h
      · exact Or.inr (hd (by omega))
    refine (linearAverage_tendsto_of n E hfix hlt.le (S.inputClass a) hpl hdeg hA).congr' ?_
    filter_upwards [hpos] with z hz
    rw [sampleGram_eq_linearAverage S hf hlt ha hb hm (n z) hz, gramTest_freeze S P.momentFree]

end Generic

/-- The finite forward recursion tracks its reference factors, with no rank-failure term. -/
theorem factor_tracks (P : PLProgram S T L p) (hf : S.Forward T) :
    ∀ k ≤ T, Tracks T (fun n E => sampleFactor S n T k E) (refFactor S T k) := by
  refine fun k hk => tracks_of_tendsto fun s l hl => sampleFactor_tendsto_of S (ι := Σ n : C → ℕ, Seeds n T)
    (fun z => z.1) (fun z => z.2) P hf (d := 2 * p + 1) (fun _ => le_rfl)
    (fun k hk c g L p hg _ => (fixed_class_average_tracks hk c g hg).tendsto hl)
    ((hl _).2 ⟨0, fun n hn => ?_⟩) (fun k hk u hu h0 => (hl _).2 ⟨0, fun n hn => ?_⟩) k hk
  · exact (measure_mono_null (fun E hE => (hE hn).elim) measure_empty).le.trans zero_le
  -- The exact zero-pivot event has full measure at every positive profile.
  · simpa only [ENNReal.coe_zero, zero_mul] using (ae_iff.mp (ae_sample_zero_pivot S P hf hu hk h0 n hn)).le

theorem classTest_pl (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    Limits.PseudoLipschitz (classTest S c ψ) |Lψ| pψ := by
  let m (u : Fin T → ℝ) (j : Fin T) := if S.outputClass j = c then u j else 0
  have hm (u : Fin T → ℝ) : ‖m u‖ ≤ ‖u‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => ?_
    by_cases hj : S.outputClass j = c
    · simpa only [m, if_pos hj] using norm_le_pi_norm u j
    · simp [m, hj]
  have sub (u v : Fin T → ℝ) : m u - m v = m (u - v) := by
    funext j
    by_cases hj : S.outputClass j = c <;> simp [m, hj]
  intro u v
  refine (hψ.abs_const (m u) (m v)).trans ?_
  rw [sub]
  gcongr
  exacts [hm u, hm v, hm _]

theorem measurable_cropped_resampled {n : C → ℕ} (hX : GenX.Meas (paddedInput S T n)) (tr : ℕ → Bool) :
    Measurable (fun E : Seeds n T => cropHistory S n (resampled S tr n T T E)) := by
  -- Restrict the innovations to the prefix expected by the resampling map.
  have hpref : Measurable (prefixRows (T := T) (n := n) T) :=
    measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun t =>
      (continuous_eg (k := T) t).measurable.comp (measurable_pi_apply i)
  have hres : Measurable (resampled S tr n T T) :=
    (GenX.measurable_resGen S.mat tr (paddedInput S T n) hX T).comp hpref
  refine measurable_pi_iff.mpr fun t => measurable_pi_iff.mpr fun i => ?_
  -- On an active output row the width bound supplies the index for the projection.
  by_cases hi : i < n (S.outputClass t)
  · simp only [cropHistory, dite_eq_left hi]
    exact (measurable_pi_apply t).comp
      ((measurable_pi_apply (rowIndex n (S.outputClass t) ⟨i, hi⟩)).comp hres)
  · simp only [cropHistory, dite_eq_right hi]
    exact measurable_const

omit [Nonempty C] in
/-- On each class row, cropping keeps exactly the coordinates selected by the test. -/
theorem empiricalAverage_crop_resampled (n : C → ℕ) {k : ℕ} (hk : k ≤ T) (E : Seeds n T) (c : C)
    (ψ : (Fin k → ℝ) → ℝ) :
    empiricalAverage S n (cropHistory S n (resampled S (fun _ => false) n T k E)) c ψ =
      linearAverage n c (classTest S c ψ) (sampleFactor S n T k E) E := by
  unfold empiricalAverage linearAverage
  apply congrArg (fun x : ℝ => x / n c)
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← resampled_row S n hk E (rowIndex n c i)]
  unfold classTest
  apply congrArg ψ
  funext t
  by_cases ht : S.outputClass t = c
  · have hi : (i : ℕ) < n (S.outputClass t) := by simpa only [ht] using i.isLt
    -- Both embeddings select the same natural coordinate in the padded array.
    have hrow : rowIndex n (S.outputClass t) ⟨i, hi⟩ = rowIndex n c i := Fin.ext rfl
    simpa only [history, if_pos ht, cropHistory, dif_pos hi] using
      congrArg (fun j : Fin (outerWidth n) => resampled S (fun _ => false) n T k E j t) hrow
  · simp only [history, if_neg ht]

omit [Fintype C] [Nonempty C] in
/-- The class average of a Borel test is measurable in the history. -/
theorem measurable_empiricalAverage_history (n : C → ℕ) (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : Measurable ψ) :
    Measurable fun H : Fin T → ℕ → ℝ => empiricalAverage S n H c ψ := by
  unfold empiricalAverage
  refine (Finset.measurable_sum _ fun i _ => hψ.comp (measurable_pi_iff.2 fun t => ?_)).div_const _
  unfold history
  split_ifs
  · exact (measurable_pi_apply (i : ℕ)).comp (measurable_pi_apply t)
  · exact measurable_const

omit [Fintype C] [Nonempty C] in
/-- The class average is continuous in the history because its mask is fixed. -/
theorem continuous_empiricalAverage_history (n : C → ℕ) (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : Continuous ψ) :
    Continuous fun H : Fin T → ℕ → ℝ => empiricalAverage S n H c ψ := by
  unfold empiricalAverage
  refine (continuous_finsetSum _ fun i _ => hψ.comp (continuous_pi fun t => ?_)).div_const _
  unfold history
  split_ifs
  · exact (continuous_apply (i : ℕ)).comp (continuous_apply t)
  · exact continuous_const

/-- P72 (21)–(22) give the deviation event of the executed row test at every profile. -/
theorem executed_deviation_eq (P : MeasProgram S T) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Measurable ψ) (n : C → ℕ) (hn : ∀ b, 0 < n b) (ε a : ℝ) :
    law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - a|} =
      Limits.weightLaw (outerWidth n) T {E |
        ε ≤ ‖linearAverage n c (classTest S c ψ) (sampleFactor S n T T E) E - a‖} := by
  let B : Set (Fin T → ℕ → ℝ) := {H | ε ≤ |empiricalAverage S n H c ψ - a|}
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((measurable_empiricalAverage_history S n c hψ).sub_const a).abs
  -- Evaluate the common history law on the deviation set and identify its seed preimage.
  change law S n ((fun W => execute S n W T) ⁻¹' B) = _
  have hX := P.measurable_paddedInput n
  rw [← Measure.map_apply (measurable_execute S hX hn le_rfl) hB,
    resampled_law S hX (tr := fun _ => false) (fun k hk => (hf k hk).symm) le_rfl hn,
    Measure.map_apply (measurable_cropped_resampled S hX _) hB]
  simp only [B, Set.preimage_ofPred_eq, empiricalAverage_crop_resampled S n le_rfl, Real.norm_eq_abs]

/-- P72 (26) for the executed test against the triangular Gaussian reference. -/
theorem executed_reference_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W |
      ε ≤ |empiricalAverage S n (execute S n W T) c ψ - referenceMean S c ψ|} := by
  obtain ⟨K, hK⟩ := class_average_tracks (T := T) le_rfl c
    (fun n E => sampleFactor S n T T E) (refFactor S T T) (factor_tracks S P hf T le_rfl)
    (classTest S c ψ) (classTest_pl S c ψ hψ) ε hε s
  refine ⟨K, fun n hn => ?_⟩
  -- Apply the resampling identity at the fixed profile before using its rate.
  calc
    law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - referenceMean S c ψ|} =
        Limits.weightLaw (outerWidth n) T {E |
          ε ≤ ‖linearAverage n c (classTest S c ψ) (sampleFactor S n T T E) E - referenceMean S c ψ‖} :=
      executed_deviation_eq S P.toMeas hf c ψ hψ.continuous.measurable n hn ε (referenceMean S c ψ)
    _ ≤ (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := hK n hn

/-- Identify the unit-ratio limit on the diagonal sequence of widths. -/
theorem unit_realLimit_eq_of_profile_rate (P : PLProgram S T L p) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (a : ℝ)
    (ha : ∀ ε > 0, ProfileBound 1 fun n => law S n {W |
      ε ≤ |empiricalAverage S n (execute S n W T) c ψ - a|}) : S.realLimit (fun _ => 1) c ψ = a := by
  let n (m : ℕ) (_ : C) := m
  -- Every positive diagonal width has ratio exactly one.
  have hn (b : C) : Tendsto (fun m : ℕ => (n m b : ℝ) / m) atTop (𝓝 1) :=
    tendsto_const_nhds.congr' ((eventually_ne_atTop 0).mono fun m hm =>
      (div_self (Nat.cast_ne_zero.mpr hm)).symm)
  have hreal := (netsor_master_vardim_real_pl S P c ψ hψ (fun _ => 1)
    (fun _ => zero_lt_one) n hn).1
  apply CvP.unique hreal
  intro ε hε
  obtain ⟨K, hK⟩ := ha ε hε
  -- The profile bound on this diagonal is the inverse-width rate for the same observable.
  apply Rate.rateIdeal_invRate.null
  refine ⟨(K : ℝ≥0∞), ENNReal.coe_ne_top, fun m hm => ?_⟩
  have hmin : minDim (n m) = m := by simp only [minDim, n, Finset.inf'_const]
  simpa only [hmin, pow_one, div_eq_mul_inv] using hK (n m) (fun _ => hm)

/-- P72 (25), forward hats have unit scale and the reverse-history vector vanishes at every stage. -/
theorem stage_eq_one (hf : S.Forward T) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) :
    S.stage ρ T = S.stage (fun _ => 1) T := by
  induction T with
  | zero => rfl
  | succ k ih =>
    let st := S.stage (fun _ => 1) k
    have hold : S.stage ρ k = st := ih (fun t ht => hf t (ht.trans (Nat.lt_succ_self k)))
    change (S.stage ρ k).step S ρ k = st.step S (fun _ => 1) k
    rw [hold]
    have hcross : st.cross S k = 0 := by
      funext t
      have hr : ¬ S.reverse k t := fun h => h.2
        ((hf t (t.isLt.trans (Nat.lt_succ_self k))).trans (hf k (Nat.lt_succ_self k)).symm)
      simp [Stage.cross, hr]
    have hcoef : st.coefVec S ρ k = st.coefVec S (fun _ => 1) k := by
      simp [Stage.coefVec, hcross]
    have hscale (i : ℕ) (hi : i ≤ k) : S.hatScale ρ i = S.hatScale (fun _ => 1) i := by
      simp [Spec.hatScale, Spec.inputClass, hf i (Nat.lt_succ_of_le hi), (hρ (S.source (S.mat i))).ne']
    unfold Stage.step
    apply congrArg₂ Stage.mk
    · funext i j
      by_cases hij : (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k)
      · have hi : i ≤ k := by rcases hij with ⟨rfl, _⟩ | ⟨_, hi⟩ <;> omega
        simp only [if_pos hij, hscale i hi]
      · simp only [if_neg hij]
    · rw [hcoef]

/-- A forward program's limit does not depend on the ratios, whatever its nonlinearities. -/
theorem realLimit_eq_one (hf : S.Forward T) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (c : C) (ψ : (Fin T → ℝ) → ℝ) :
    S.realLimit ρ c ψ = S.realLimit (fun _ => 1) c ψ := by
  -- Expose the stage in both the integrand and the Gaussian covariance.
  unfold Spec.realLimit Spec.realRow
  rw [stage_eq_one S hf ρ hρ]

end Forward

/-- P72 Theorem 1(2), the forward Gaussian reference at every ratio (TP1 [L:3774], [L:3806]). -/
theorem forward_realLimit_eq (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) :
    S.realLimit ρ c ψ = Forward.referenceMean S c ψ := by
  rw [Forward.realLimit_eq_one S hf hρ]
  exact Forward.unit_realLimit_eq_of_profile_rate S P c ψ hψ _ (fun ε hε =>
    Forward.executed_reference_rate S P hf c ψ hψ ε hε 1)

/-- P72 Theorem 1(2), the PL rate for TP1 `thm:netsorMasterTheoremVarDim` [L:3771], [L:3774]. -/
theorem vardim_forward_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ b, 0 < n b) →
      law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - S.realLimit (fun _ => 1) c ψ|} ≤
        (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := by
  rw [forward_realLimit_eq S P hf c ψ hψ (fun _ => 1) (fun _ => zero_lt_one)]
  exact Forward.executed_reference_rate S P hf c ψ hψ ε hε s

#print axioms Forward.stage_eq_one
#print axioms forward_realLimit_eq
#print axioms vardim_forward_rate

end TensorEngine.VardimReal
