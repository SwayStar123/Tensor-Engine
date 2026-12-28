import TensorEngine.Proofs.Programs.BPLikePlus.ClassExecution
import TensorEngine.Proofs.Programs.BPLikePlus.Widths

open MeasureTheory ProbabilityTheory Filter Topology
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- Probability and positive integral mean-power convergence on width-dependent sample spaces. -/
def CvPAndLr {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] (P : ∀ m, Measure (Ω m))
    (A : ∀ m, Ω m → ℝ) (a : ℝ) : Prop :=
  CvP P A a ∧ ∀ r : ℕ, 1 ≤ r →
    (∀ᶠ m in atTop, Integrable (fun x => |A m x - a| ^ r) (P m)) ∧
    Tendsto (fun m => ∫ x, |A m x - a| ^ r ∂P m) atTop (𝓝 0)

theorem CvPAndLr.congr {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)}
    {X Y : ∀ m, Ω m → ℝ} {a b : ℝ} (h : CvPAndLr μ X a)
    (hXY : ∀ m x, X m x = Y m x) (hab : a = b) : CvPAndLr μ Y b := by
  have he : X = Y := funext fun m => funext (hXY m)
  cases he
  cases hab
  exact h

/-- PL on the concatenation of the computed registers and one CDC row. -/
def JointRowPL {T : ℕ} (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) : Prop :=
  ∃ L p, Limits.PseudoLipschitz (fun w : Fin (T + T) → ℝ =>
    f (fun i => w (Fin.castAdd T i)) (fun j => w (Fin.natAdd T j))) L p

theorem JointRowPL.continuous {T : ℕ} {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ} (hf : JointRowPL f) :
    Continuous (fun w : (Fin T → ℝ) × (Fin T → ℝ) => f w.1 w.2) := by
  obtain ⟨L, p, hp⟩ := hf
  exact (hp.continuous.comp (Fin.continuous_append T T)).congr fun w => by
    simp only [Function.comp_apply, Fin.append_left, Fin.append_right]

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T) (ρ : C → ℝ)
  {L : ℝ} {p : ℕ}

open Finset in
private theorem feedbackAverage_pow_le_budget {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ}
    {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz (fun v : Fin (T + T) → ℝ =>
      f (fun b => v (Fin.castAdd T b)) (fun j => v (Fin.natAdd T j))) Lf pf)
    (a : ℝ) {N : C → ℕ} {c : C} (hn : 0 < N c) (W : WIdx S N → ℝ) {q : ℕ} (hq : 1 ≤ q) :
    |S.feedbackAverage N W T c f - a| ^ q ≤
      (|f 0 0 - a| + |Lf|) ^ q * defectBudget S N W T c ((pf + 1) * q) := by
  obtain ⟨k, rfl⟩ : ∃ k, q = k + 1 := ⟨q - 1, (Nat.sub_add_cancel hq).symm⟩
  have hn' : (0 : ℝ) < N c := Nat.cast_pos.mpr hn
  let μ := fun b : Fin T => outMoment S N W b
  let u := fun i : Fin (N c) => history S c (execute S N W T) i
  let z := fun i : Fin (N c) => f μ (u i) - a
  let w := fun i : Fin (N c) => 1 + ((∑ b, |μ b|) + ∑ j, |u i j|)
  let K := |f 0 0 - a| + |Lf|
  have hK : 0 ≤ K := add_nonneg (abs_nonneg _) (abs_nonneg _)
  -- Center the test before applying its PL growth bound to the concatenated row.
  have hg : Limits.PseudoLipschitz (fun v : Fin (T + T) → ℝ =>
      f (fun b => v (Fin.castAdd T b)) (fun j => v (Fin.natAdd T j)) - a) Lf pf :=
    fun x y => by simpa using hf x y
  have hrow (i : Fin (N c)) : |z i| ≤ K * w i ^ (pf + 1) := by
    have hgrowth := hg.growth (Fin.append μ (u i))
    simp only [Fin.append_left, Fin.append_right] at hgrowth
    have hnorm := (Limits.pi_norm_le_sum_abs (Fin.append μ (u i))).trans_eq (sum_abs_append μ (u i))
    -- Add one on the left to match the base in the PL growth bound.
    have hbase : 1 + ‖Fin.append μ (u i)‖ ≤ w i := add_le_add_right hnorm 1
    exact hgrowth.trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (add_nonneg zero_le_one (norm_nonneg _)) hbase (pf + 1)) hK)
  -- Positive class width lets us distribute the centering constant over the average.
  have havg : S.feedbackAverage N W T c f - a = (∑ i, z i) / N c := by
    change (∑ i, f μ (u i)) / N c - a = (∑ i, (f μ (u i) - a)) / N c
    rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sub_div,
      mul_div_cancel_left₀ _ hn'.ne']
  have hJ := pow_sum_div_card_le_sum_pow (s := univ) (f := fun i => |z i|) (fun i _ => abs_nonneg _) k
  rw [card_univ, Fintype.card_fin] at hJ
  -- Jensen bounds the error power by the average row power, which the joint moment budget controls.
  calc
    |S.feedbackAverage N W T c f - a| ^ (k + 1) ≤ ((∑ i, |z i|) / N c) ^ (k + 1) := by
      rw [havg, abs_div, abs_of_pos hn']
      exact pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) hn'.le) _
    _ = (∑ i, |z i|) ^ (k + 1) / (N c : ℝ) ^ k / N c := by rw [div_pow, div_div, ← pow_succ]
    _ ≤ (∑ i, |z i| ^ (k + 1)) / N c := div_le_div_of_nonneg_right hJ hn'.le
    _ ≤ (∑ i, K ^ (k + 1) * w i ^ ((pf + 1) * (k + 1))) / N c := by
      refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) hn'.le
      rw [pow_mul, ← mul_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) (hrow i) _
    _ = K ^ (k + 1) * ((∑ i, w i ^ ((pf + 1) * (k + 1))) / N c) := by rw [← mul_sum, mul_div_assoc]
    _ ≤ _ := mul_le_mul_of_nonneg_left (avg_one_add_pow_le N W hn (Nat.mul_pos (Nat.succ_pos pf)
      (Nat.succ_pos k))) (pow_nonneg hK _)

/-- Uniform moments on balanced profiles upgrade the joint register-and-row test to every integral Lʳ. -/
theorem feedback_average_lr [Fintype C] (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c)))
    (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) {a : ℝ}
    (hc : CvP (fun m => law S (n m)) (fun m W => S.feedbackAverage (n m) W T c f) a) :
    CvPAndLr (fun m => law S (n m)) (fun m W => S.feedbackAverage (n m) W T c f) a := by
  have hφ := fun k (hk : k < T) => P.continuous_input hk
  have hψ := fun b (hb : b < T) => P.continuous_moment hb
  -- Each register and masked row coordinate is continuous in the same weight sample.
  have hm (N : C → ℕ) : Measurable (fun W => S.feedbackAverage N W T c f) := by
    have hμ : Continuous (fun W : WIdx S N → ℝ => fun b : Fin T => outMoment S N W b) :=
      continuous_pi fun b => continuous_outMoment_of N hφ hψ b.isLt
    have hu (i : Fin (N c)) : Continuous (fun W : WIdx S N → ℝ => history S c (execute S N W T) i) := by
      refine continuous_pi fun j => ?_
      unfold history
      split_ifs
      · exact continuous_execute_feedback S N hφ hψ T le_rfl j i
      · exact continuous_const
    exact ((continuous_finsetSum Finset.univ fun (i : Fin (N c)) _ =>
      hf.continuous.comp (hμ.prodMk (hu i))).div_const (N c : ℝ)).measurable
  obtain ⟨Lf, pf, hpl⟩ := hf
  obtain ⟨R, hR⟩ := eventually_balanced hρ hn
  obtain ⟨Mv, hv⟩ := uniform_moments_feedback (R := R) S P
  obtain ⟨Ms, hs⟩ := uniform_scalar_moments_feedback (R := R) S P
  refine ⟨hc, fun r hr => ?_⟩
  let e := (pf + 1) * (2 * r)
  let K := (|f 0 0 - a| + |Lf|) ^ (2 * r)
  have hK : 0 ≤ K := pow_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) _
  refine tendsto_integral_pow_of_cvp hc (fun m => hm (n m)) hr (Mb := K * budgetBound Mv Ms T e) ?_
  filter_upwards [hR] with m ⟨ν, hB⟩
  -- The scalar and column moment tables (`moment_tables`) bound the expected joint budget uniformly over balanced
  -- widths.
  have hbudget : ∫⁻ W, ENNReal.ofReal (defectBudget S (n m) W T c e) ∂law S (n m) ≤
      ENNReal.ofReal (budgetBound Mv Ms T e) := by
    refine P.lintegral_defectBudget_le (n m) le_rfl ?_ ?_ c e
    · intro j hj t
      obtain ⟨hi, hle⟩ := hv (n m) ν hB j hj t
      rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun W => empMoment_nonneg (n m) W j t)]
      exact ENNReal.ofReal_le_ofReal hle
    · intro b hb t
      obtain ⟨hi, hle⟩ := hs (n m) ν hB b hb t
      rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun W => pow_nonneg (abs_nonneg _) t)]
      exact ENNReal.ofReal_le_ofReal hle
  -- The same bound supplies integrability and the uniform centered 2r-th moment.
  refine integrable_integral_le (((hm (n m)).sub_const a).abs.pow_const (2 * r))
    (fun W => by positivity) (mul_nonneg hK ?_) ?_
  · unfold budgetBound
    positivity
  · exact (lintegral_mono fun W => ENNReal.ofReal_le_ofReal
      (feedbackAverage_pow_le_budget (S := S) (f := f) hpl a (hB.pos c) W (q := 2 * r) (by omega))).trans
        (lintegral_ofReal_mul_le hK hbudget)

/-- Passing to the joint Gaussian sample preserves bad-event probabilities and all error moments. -/
theorem ClassSeeds.transfer_limit [Fintype C] (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (A : ∀ N, E.Sample N → ℝ) (hm : ∀ N, Measurable (A N)) (a : ℝ)
    (hs : ∀ u : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      CvPAndLr (fun m => law S (u m)) (fun m W => A (u m) (E.sample (u m) W)) a) :
    CvPAndLr (fun m => E.sampleLaw (n m)) (fun m => A (n m)) a := by
  have hpos (u : ℕ → C → ℕ) (hu : ∀ c, Tendsto (fun m => (u m c : ℝ) / m) atTop (𝓝 (ρ c))) :
      ∀ᶠ m in atTop, ∀ c, 0 < u m c := by
    obtain ⟨R, hR⟩ := eventually_balanced hρ hu
    exact hR.mono fun m ⟨_, hB⟩ => hB.pos
  have hpow (N : C → ℕ) (r : ℕ) : Measurable (fun x => |A N x - a| ^ r) :=
    ((hm N).sub_const a).abs.pow_const r
  refine ⟨cvp_along_relative_widths hρ hw hn E.sampleLaw A a ?_, fun r hr => ⟨?_, ?_⟩⟩
  · intro u hu ε hε
    apply ((hs u hu).1 ε hε).congr'
    filter_upwards [hpos u hu] with m hN
    exact (gaussian_class_inputs E (u m) hN).hasLaw.measure_eq
      (measurableSet_le measurable_const ((hm (u m)).sub_const a).abs)
  · apply eventually_along_relative_widths hρ hw hn (fun N => Integrable (fun x => |A N x - a| ^ r) (E.sampleLaw N))
    intro u hu
    filter_upwards [hpos u hu, ((hs u hu).2 r hr).1] with m hN hI
    exact ((gaussian_class_inputs E (u m) hN).integrable_comp (hpow (u m) r).aestronglyMeasurable).mp hI
  · apply tendsto_along_relative_widths hρ hw hn (𝓝 0) (fun N => ∫ x, |A N x - a| ^ r ∂(E.sampleLaw N))
    intro u hu
    apply (((hs u hu).2 r hr).2).congr'
    filter_upwards [hpos u hu] with m hN
    exact (gaussian_class_inputs E (u m) hN).hasLaw.integral_comp (hpow (u m) r).aestronglyMeasurable

/-- A joint test stays PL when its row argument is decoded. -/
theorem ClassSeeds.decode_test (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) (hf : JointRowPL f) :
    JointRowPL (fun m u => f m (E.decode c u)) := by
  obtain ⟨Lf, pf, hpl⟩ := hf
  -- Feed the original registers and the decoded row to the joint test.
  have h := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0)
    (F := fun r _ (w : Fin (T + T) → ℝ) => Fin.append (fun i : Fin T => w (Fin.castAdd T i))
      (E.decode c (fun j : Fin T => w (Fin.natAdd T j))) r) fun r => by
    induction r using Fin.addCases with
    | left i =>
      simp only [Fin.append_left]
      exact GenX.plx_coord _
    | right i =>
      simp only [Fin.append_right, ClassSeeds.decode]
      by_cases hi : i.val < D
      · simp only [dif_pos hi]
        -- A seed in this class is an affine sum of raw row coordinates.
        by_cases hc : (E.slot.symm ⟨i, hi⟩).1 = c
        · simp only [if_pos hc]
          let s := E.slot.symm ⟨i, hi⟩
          exact (GenX.plx_const (E.mean s.1 s.2)).add (LocPL.finset_sum _ fun j _ =>
            (GenX.plx_const (CFC.sqrt (E.cov s.1) s.2 j)).mul (GenX.plx_eg_right (E.slot ⟨s.1, j⟩)))
        · simp only [if_neg hc]
          exact GenX.plx_const 0
      · simp only [dif_neg hi]
        exact GenX.plx_coord _
  simpa only [JointRowPL, Fin.append_left, Fin.append_right] using GenX.Plx.pl h

/-- A PL test on an affine projection of the actual G-vars has the corresponding Gaussian target. -/
theorem affine_class_test {d : ℕ} (μ : Fin T → ℝ) (K : Matrix (Fin T) (Fin T) ℝ) (hK : K.PosSemidef)
    (v : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ) (f : (Fin d → ℝ) → ℝ)
    {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf) :
    JointRowPL (fun _ u => f (v + B *ᵥ u)) ∧
    (∫ u, f (v + B *ᵥ u) ∂(IV.ivRow μ K)) = ∫ z, f z ∂(IV.ivRow (v + B *ᵥ μ) (B * K * Bᵀ)) := by
  constructor
  · -- Each affine coordinate reads only the row half of the joint argument.
    have hcoord (i : Fin d) : GenX.Plx (fun w : Fin (T + T) → ℝ =>
        (v + B *ᵥ (fun j => w (Fin.natAdd T j))) i) := by
      change GenX.Plx (fun w : Fin (T + T) → ℝ => v i + ∑ j, B i j * w (Fin.natAdd T j))
      exact (GenX.plx_const (v i)).add (LocPL.finset_sum _ fun j _ =>
        (GenX.plx_const (B i j)).mul (GenX.plx_coord (Fin.natAdd T j)))
    exact GenX.Plx.pl (LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0)
      (F := fun i _ (w : Fin (T + T) → ℝ) => (v + B *ᵥ (fun j => w (Fin.natAdd T j))) i) hcoord)
  · let A := B * CFC.sqrt K
    let Q := B * K * Bᵀ
    -- The projected noise has Gram matrix Q for every rank of B and K.
    have hgram : A * Aᵀ = Q := by
      dsimp only [A, Q]
      rw [Matrix.transpose_mul, ← Matrix.mul_assoc, Matrix.mul_assoc B (CFC.sqrt K) _,
        CLT.sqrt_mul_transpose hK]
    have hQ : Q.PosSemidef := hgram ▸ Blocks.posSemidef_mul_transpose A
    have hmap : (stdPi T).map (fun z => A *ᵥ z) = (stdPi d).map (fun z => CFC.sqrt Q *ᵥ z) :=
      Blocks.map_rows_eq A (CFC.sqrt Q) (hgram.trans (CLT.sqrt_mul_transpose hQ).symm)
    -- Integrate the same translated test against the two equal centered laws.
    let g : (Fin d → ℝ) → ℝ := fun z => f ((v + B *ᵥ μ) + z)
    have hg : Measurable g := hf.continuous.measurable.comp (measurable_const.add measurable_id)
    have htest : (∫ x, g (A *ᵥ x) ∂(stdPi T)) = ∫ x, g (CFC.sqrt Q *ᵥ x) ∂(stdPi d) := by
      rw [← integral_map (Blocks.measurable_mulVec A).aemeasurable hg.aestronglyMeasurable,
        hmap, integral_map (Blocks.measurable_mulVec (CFC.sqrt Q)).aemeasurable hg.aestronglyMeasurable]
    have hproj : Measurable (fun u => f (v + B *ᵥ u)) :=
      hf.continuous.measurable.comp (measurable_const.add (Blocks.measurable_mulVec B))
    rw [IV.ivRow_eq μ K, IV.ivRow_eq (v + B *ᵥ μ) Q,
      integral_map (IV.measurable_mulVec_add μ (CFC.sqrt K)).aemeasurable hproj.aestronglyMeasurable,
      integral_map (IV.measurable_mulVec_add (v + B *ᵥ μ) (CFC.sqrt Q)).aemeasurable
        hf.continuous.measurable.aestronglyMeasurable]
    simpa only [g, A, Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc] using htest

namespace ClassSeeds

/-- Read register b as a test at the full horizon, including b = T. -/
def momentTest (b : ℕ) (hb : b ≤ T) (m u : Fin T → ℝ) : ℝ :=
  E.body.ψ b (fun i => m (Fin.castLE hb i)) (fun i => u (Fin.castLE hb i))

theorem momentTest_spec (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (b : ℕ) (hb : b ≤ T) :
    JointRowPL (E.momentTest b hb) ∧
    (∀ N q, E.average N q (S.momentClass b) (E.momentTest b hb) = E.moment N q b) ∧
    ∀ m u, E.momentTest b hb m (E.decode (S.momentClass b) u) =
      E.encoded.ψ b (fun i => m (Fin.castLE hb i)) (fun i => u (Fin.castLE hb i)) := by
  refine ⟨?_, ?_, ?_⟩
  · obtain ⟨Lb, pb, hpl⟩ := FeedbackPLProgram.momentPL_le E.body P hT hb
    let idx : Fin (b + b) → Fin (T + T) := Fin.append (fun i : Fin b => Fin.castAdd T (Fin.castLE hb i))
      (fun i : Fin b => Fin.natAdd T (Fin.castLE hb i))
    have h := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0)
      (F := fun i _ (w : Fin (T + T) → ℝ) => w (idx i)) (fun i => GenX.plx_coord (idx i))
    simpa only [JointRowPL, momentTest, idx, Fin.append_left, Fin.append_right] using GenX.Plx.pl h
  · intro N q
    -- Each earlier register reads only the prefix ending at its own index.
    have hm : (fun i : Fin b => moments E.body N (E.run N q b) i.val) =
        (fun i : Fin b => E.moment N q i.val) := by
      funext i
      exact moments_congr E.body N (E.run N q b) (E.run N q i.val) i.val i.isLt.le le_rfl
        (fun j => E.run_cast N q i.isLt.le j)
    conv_rhs => rw [moment, moments, dite_eq_left le_rfl]
    unfold average empiricalAverage momentTest
    apply congrArg (fun x : ℝ => x / N (S.momentClass b))
    apply Finset.sum_congr rfl
    intro j _
    change E.body.ψ b (fun i : Fin b => E.moment N q i) _ = E.body.ψ b _ _
    rw [hm]
    apply congrArg (E.body.ψ b (fun i => E.moment N q i))
    funext i
    change (if S.outputClass i = S.momentClass b then E.run N q T (Fin.castLE hb i) j else 0) =
      (if S.outputClass i = S.momentClass b then E.run N q b i j else 0)
    rw [E.run_cast N q hb i]
  · intro m u
    by_cases h : b < D
    · simp [momentTest, body, encoded, h]
    · have hD : D ≤ b := Nat.le_of_not_gt h
      have hs (s : Fin D) : eg (fun i => u (Fin.castLE hb i)) s = eg u s := by
        simp [eg, s.isLt.trans_le hD, (s.isLt.trans_le hD).trans_le hb]
      simp only [momentTest, body, encoded, if_neg h]
      apply congrArg (S.ψ b (fun i => m (Fin.castLE hb i)))
      funext i
      simp only [decode, Fin.val_castLE, hs]

end ClassSeeds
end TensorEngine.VardimReal
