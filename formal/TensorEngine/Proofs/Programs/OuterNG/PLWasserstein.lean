/- Rem 2.6.11's Wasserstein rate for Setup 2.6.3's PL programs [TP4b:1241-1246, 4413-4423], with the initial scalars
   Õ(n^-1/2) in every Lᵖ [TP4b:4421]: the scalars of PL Def 2.6.1 programs, and the vector half against iid ket rows
   in TP4b's tensor distance. Tails O(n^-s) for every s (`nexort_scalar_rate`, `nexort_vector_rate` in the tail ideal
   `TailIdeal.poly s`) and polynomially growing moments (`polyMoments_rows`) give the Lᵖ rate (`lpRate_of_tail`). -/
import TensorEngine.Proofs.Programs.OuterNG.RowGrowth
import TensorEngine.Proofs.Programs.OuterNG.Wasserstein
import TensorEngine.Proofs.Programs.OuterNG.OTilde

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

/-- Rows flattened into one vector scaled by 1/√n: its Euclidean distance is TP4b's tensor distance. -/
def scaledFlat {n k : ℕ} (A : Rows n k) : Fin (n * k) → ℝ := fun j =>
  A (finProdFinEquiv.symm j).1 (finProdFinEquiv.symm j).2 / Real.sqrt n

/-- W_q between laws of n × k row arrays for the metric √⟨‖x_α − y_α‖²⟩_α of [TP4b:4416] (`traceDistance`). -/
def tensorWasserstein {n k : ℕ} (q : ℝ) (μ ν : Measure (Rows n k)) : ℝ≥0∞ :=
  wasserstein q (μ.map scaledFlat) (ν.map scaledFlat)

/-- `traceDistance` of two measurable row maps is measurable. -/
lemma measurable_traceDistance_comp {Ω : Type*} [MeasurableSpace Ω] {n k : ℕ} {f g : Ω → Rows n k}
    (hf : Measurable f) (hg : Measurable g) : Measurable fun ω => traceDistance (f ω) (g ω) := by
  -- elaborated before unifying with the goal: `?g ∘ ?f =?= fun ω => …` would unfold `traceDistance`
  have h := measurable_traceDistance.comp (hf.prodMk hg)
  exact h

theorem rowDistance_scaledFlat {n k : ℕ} (A B : Rows n k) :
    rowDistance (scaledFlat A) (scaledFlat B) = ENNReal.ofReal (traceDistance A B) := by
  rw [rowDistance, edist_dist, EuclideanSpace.dist_eq]
  congr 2
  simp only [Real.dist_eq, sq_abs, scaledFlat, Stab.ms]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [Equiv.symm_apply_apply, ← sub_div, div_pow, Real.sq_sqrt (Nat.cast_nonneg n), Finset.sum_div]

/-- Any coupling of the two laws bounds the tensor W_q by its Lq transport cost. -/
theorem tensorWasserstein_le {n k : ℕ} {q : ℝ} (hq : 0 < q) {μ ν : Measure (Rows n k)}
    {π : Measure (Rows n k × Rows n k)} (h₁ : π.map Prod.fst = μ) (h₂ : π.map Prod.snd = ν) :
    tensorWasserstein q μ ν ≤ eLpNorm (fun v => traceDistance v.1 v.2) (ENNReal.ofReal q) π := by
  have hf : Measurable (scaledFlat (n := n) (k := k)) :=
    measurable_pi_iff.2 fun j => ((measurable_pi_apply _).comp (measurable_pi_apply _)).div_const _
  have hF : Measurable (Prod.map (scaledFlat (n := n) (k := k)) scaledFlat) := hf.prodMap hf
  have hfst : (π.map (Prod.map scaledFlat scaledFlat)).fst = μ.map scaledFlat := by
    rw [Measure.fst, Measure.map_map measurable_fst hF, ← h₁, Measure.map_map hf measurable_fst]
    rfl
  have hsnd : (π.map (Prod.map scaledFlat scaledFlat)).snd = ν.map scaledFlat := by
    rw [Measure.snd, Measure.map_map measurable_snd hF, ← h₂, Measure.map_map hf measurable_snd]
    rfl
  unfold tensorWasserstein wasserstein
  refine (iInf_le_of_le (π.map (Prod.map scaledFlat scaledFlat)) <| iInf_le_of_le hfst <|
    iInf_le_of_le hsnd le_rfl).trans_eq ?_
  rw [lintegral_map (measurable_rowDistance.pow_const q) hF, eLpNorm_eq_lintegral_rpow_enorm_toReal
    (by simp [hq]) ENNReal.ofReal_ne_top measurable_traceDistance.aestronglyMeasurable,
    ENNReal.toReal_ofReal hq.le]
  congr 1
  refine lintegral_congr fun v => ?_
  rw [Prod.map_fst, Prod.map_snd, rowDistance_scaledFlat, Real.enorm_eq_ofReal_abs,
    abs_of_nonneg (show 0 ≤ traceDistance v.1 v.2 from Real.sqrt_nonneg _)]

/-- The tensor distance is at most √k times the sum of the sup norms. -/
private theorem traceDistance_le {n k : ℕ} (A B : Rows n k) : traceDistance A B ≤ Real.sqrt k * (‖A‖ + ‖B‖) := by
  have hM : 0 ≤ ‖A‖ + ‖B‖ := by positivity
  have hms (c : Fin k) : Stab.ms (fun i => A i c - B i c) ≤ (‖A‖ + ‖B‖) ^ 2 := by
    unfold Stab.ms
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_div]
      positivity
    rw [div_le_iff₀ (by exact_mod_cast hn)]
    calc
      _ ≤ ∑ _i : Fin n, (‖A‖ + ‖B‖) ^ 2 := Finset.sum_le_sum fun i _ => by
        have hA : |A i c| ≤ ‖A‖ := by
          rw [← Real.norm_eq_abs]
          exact (norm_le_pi_norm (A i) c).trans (norm_le_pi_norm A i)
        have hB : |B i c| ≤ ‖B‖ := by
          rw [← Real.norm_eq_abs]
          exact (norm_le_pi_norm (B i) c).trans (norm_le_pi_norm B i)
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans (add_le_add hA hB)) 2
      _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
  unfold traceDistance
  rw [← Real.sqrt_sq hM, ← Real.sqrt_mul (Nat.cast_nonneg k)]
  refine Real.sqrt_le_sqrt ((Finset.sum_le_sum fun c _ => hms c).trans_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- The tensor distance vanishes on the diagonal. -/
theorem traceDistance_self {n k : ℕ} (A : Rows n k) : traceDistance A A = 0 := by
  simp only [traceDistance, sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    Finset.sum_const_zero, zero_div, Real.sqrt_zero]

/-- The tensor distance is symmetric. -/
theorem traceDistance_symm {n k : ℕ} (A B : Rows n k) : traceDistance A B = traceDistance B A := by
  unfold traceDistance Stab.ms
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun α _ => ?_
  ring

/-- The tensor distance satisfies the triangle inequality (it is a scaled Euclidean distance). -/
theorem traceDistance_triangle {n k : ℕ} (A B C : Rows n k) :
    traceDistance A C ≤ traceDistance A B + traceDistance B C := by
  have hAB : 0 ≤ traceDistance A B := Real.sqrt_nonneg _
  have hBC : 0 ≤ traceDistance B C := Real.sqrt_nonneg _
  rw [← ENNReal.ofReal_le_ofReal_iff (add_nonneg hAB hBC), ENNReal.ofReal_add hAB hBC,
    ← rowDistance_scaledFlat A C, ← rowDistance_scaledFlat A B, ← rowDistance_scaledFlat B C]
  exact edist_triangle _ _ _

/-- Selecting m columns, repeats allowed, stretches the tensor distance by at most √m. -/
theorem traceDistance_cols_le {n k m : ℕ} (σ : Fin m → Fin k) (A B : Rows n k) :
    traceDistance (fun i j => A i (σ j)) (fun i j => B i (σ j)) ≤ Real.sqrt m * traceDistance A B := by
  have h0 (c : Fin k) : 0 ≤ Stab.ms fun i => A i c - B i c :=
    div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)
  unfold traceDistance
  rw [← Real.sqrt_mul (Nat.cast_nonneg m)]
  refine Real.sqrt_le_sqrt ((Finset.sum_le_sum fun j _ =>
    Finset.single_le_sum (fun c _ => h0 c) (Finset.mem_univ (σ j))).trans_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- Rows on one space at tensor distance Õ(n^-1/2) in every Lᵖ: any columns of their laws are Õ(n^-1/2) apart in the
    tensor W_q, q ≥ 1. -/
theorem OTilde.tensorWasserstein {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ν : ∀ n, Measure (Ω n)}
    {k m : ℕ} {A B : ∀ n, Ω n → Rows n k} (hA : ∀ n, AEMeasurable (A n) (ν n))
    (hB : ∀ n, AEMeasurable (B n) (ν n)) (h : OTilde ν (-(1 / 2)) fun n ω => traceDistance (A n ω) (B n ω))
    (σ : Fin m → Fin k) {q : ℝ} (hq : 1 ≤ q) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      ((ν n).map fun ω α j => A n ω α (σ j)) ((ν n).map fun ω α j => B n ω α (σ j))) atTop (𝓝 0) := by
  have hlim := ENNReal.Tendsto.const_mul (h.tendsto hq hε) (Or.inr (ENNReal.ofReal_ne_top (r := Real.sqrt m)))
  rw [mul_zero] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le) fun n => ?_
  refine (mul_le_mul_right ?_ _).trans_eq (mul_left_comm _ _ _)
  let sel (R : Rows n k) : Rows n m := fun α j => R α (σ j)
  have hsel : Measurable sel := measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
    (measurable_pi_apply (σ j)).comp (measurable_pi_apply α)
  have hπ : AEMeasurable (fun ω => (sel (A n ω), sel (B n ω))) (ν n) :=
    (hsel.comp_aemeasurable (hA n)).prodMk (hsel.comp_aemeasurable (hB n))
  have h₁ : ((ν n).map fun ω => (sel (A n ω), sel (B n ω))).map Prod.fst = (ν n).map fun ω => sel (A n ω) := by
    rw [AEMeasurable.map_map_of_aemeasurable measurable_fst.aemeasurable hπ]
    rfl
  have h₂ : ((ν n).map fun ω => (sel (A n ω), sel (B n ω))).map Prod.snd = (ν n).map fun ω => sel (B n ω) := by
    rw [AEMeasurable.map_map_of_aemeasurable measurable_snd.aemeasurable hπ]
    rfl
  refine (tensorWasserstein_le (by linarith) h₁ h₂).trans ?_
  rw [eLpNorm_map_measure measurable_traceDistance.aestronglyMeasurable hπ]
  calc
    _ ≤ eLpNorm (Real.sqrt m • fun ω => traceDistance (A n ω) (B n ω)) (ENNReal.ofReal q) (ν n) :=
      eLpNorm_mono_real (measurable_traceDistance.comp_aemeasurable hπ).aestronglyMeasurable fun ω => by
        rw [Pi.smul_apply, smul_eq_mul, Function.comp_apply,
          Real.norm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
        exact traceDistance_cols_le σ (A n ω) (B n ω)
    _ = _ := by rw [eLpNorm_const_smul, Real.enorm_of_nonneg (Real.sqrt_nonneg _)]

variable {M V d r : ℕ} {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin r → ℝ} {c₀ : Fin r → ℝ}

/-- The draw with the scalars centred at their limit. -/
private def centred (X : ∀ n, S → PrimitiveDraw M V n) (θ : ℕ → S → Fin r → ℝ) (c₀ : Fin r → ℝ) (n : ℕ) (ω : S) :
    VectorInput M V r n :=
  (X n ω, θ n ω - c₀)

/-- The width laws of the centred inputs: Setup 2.6.3's draw, scalar tails in every ideal, bounded scalar moments. -/
private lemma centred_laws (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    (∀ n, AEMeasurable (centred X θ c₀ n) μ) ∧
      (∀ n, (μ.map (centred X θ c₀ n)).map Prod.fst = primitiveLaw M V n) ∧
      (∀ I, RootRate I (fun n => μ.map (centred X θ c₀ n)) fun _ x => ‖x.2‖) ∧
      PolyMoments (fun n => μ.map (centred X θ c₀ n)) fun _ x => ‖x.2‖ := by
  have hZ (n : ℕ) : AEMeasurable (centred X θ c₀ n) μ :=
    (hX n).measurable.aemeasurable.prodMk ((hm n).sub_const c₀)
  have he (n : ℕ) (p : ℝ≥0∞) : eLpNorm (fun x : VectorInput M V r n => ‖x.2‖) p (μ.map (centred X θ c₀ n)) =
      eLpNorm (fun ω => ‖θ n ω - c₀‖) p μ :=
    eLpNorm_map_measure measurable_snd.norm.aestronglyMeasurable (hZ n)
  refine ⟨hZ, fun n => ?_, fun I ε hε δ hδ => ?_, fun p hp => ⟨1, ENNReal.one_ne_top, 0, ?_⟩⟩
  · rw [AEMeasurable.map_map_of_aemeasurable measurable_fst.aemeasurable (hZ n)]
    exact (hX n).map_eq
  · refine I.ideal.mono (fun m => le_of_eq ?_) (hθ.rootRate I ε hε δ hδ)
    have hs : MeasurableSet {x : VectorInput M V r (m + 1) | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |‖x.2‖|} :=
      measurableSet_le measurable_const (continuous_abs.measurable.comp measurable_snd.norm)
    dsimp only
    rw [Measure.map_apply_of_aemeasurable (hZ _) hs]
    rfl
  · filter_upwards [hθ.eventually_le_one hp] with n hn
    rw [he, pow_zero, mul_one]
    exact hn

/-- An average of PL readouts is polynomially bounded by the rows. -/
private lemma abs_avg_le {n K : ℕ} {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p)
    (R : Fin n → Fin (K + K) → ℝ) : |(∑ i, f (R i)) / n| ≤ (|f 0| + |L|) * (1 + ‖R‖) ^ (p + 1) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_div, abs_zero]
    positivity
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [abs_div, abs_of_pos hn', div_le_iff₀ hn']
  calc
    _ ≤ ∑ _i : Fin n, (|f 0| + |L|) * (1 + ‖R‖) ^ (p + 1) :=
      (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => (hf.growth (R i)).trans (by
        gcongr
        exact norm_le_pi_norm R i))
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

/-- One PL Avg of Setup 2.6.3 keeps the Lᵖ root rate of its scalar inputs under any coupling with the draw: tails in
    every O(n^-s) from `nexort_scalar_rate`, moments from `polyMoments_rows`. -/
private theorem readout_lp_rate_pl (P : PrimitiveProgram M V r) {K : ℕ} {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    LpRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) := by
  obtain ⟨hZ, hfst, htail, hmom⟩ := centred_laws hX hm hθ
  let Q := shiftPrefix P c₀
  have : ∀ n, IsProbabilityMeasure (μ.map (centred X θ c₀ n)) := fun n =>
    (Measure.isProbabilityMeasure_map_iff (hZ n)).2 inferInstance
  let e (n : ℕ) (x : VectorInput M V r n) := Q.avg f x.2 x.1 - Q.encoded.ketAvg f 0
  have he (n : ℕ) : Measurable (e n) := (measurable_readout Q hf.continuous n).sub_const _
  have hg : Limits.PLn (fun z : (Fin r → ℝ) × (Fin (K + K) → ℝ) => f z.2) |L| p :=
    Limits.PLn.comp_hom (E := Fin (K + K) → ℝ) hf (AddMonoidHom.snd (Fin r → ℝ) (Fin (K + K) → ℝ))
      (fun q => norm_snd_le q)
  -- |e| ≤ |ket| + G (1 + ‖rows‖)^(p+1).
  have hM : PolyMoments (fun n => μ.map (centred X θ c₀ n)) e := by
    have hR := polyMoments_rows Q K hfst hmom
    refine ((PolyMoments.const |Q.encoded.ketAvg f 0|).add ((((PolyMoments.const 1).add hR).pow
      (fun n => (measurable_const.add (measurable_primitive_rows Q K n).norm).aestronglyMeasurable) (p + 1)).width_mul
      (|f 0| + |L|) 0)).mono (fun n => (he n).aestronglyMeasurable) fun n x => (?_ : _ ≤ _).trans (le_abs_self _)
    have hb : |1 + ‖Q.rows K x.2 x.1‖| = 1 + ‖Q.rows K x.2 x.1‖ := abs_of_nonneg (by positivity)
    calc
      |e n x| ≤ |Q.avg f x.2 x.1| + |Q.encoded.ketAvg f 0| := abs_sub _ _
      _ ≤ (|f 0| + |L|) * (1 + ‖Q.rows K x.2 x.1‖) ^ (p + 1) + |Q.encoded.ketAvg f 0| :=
        add_le_add (abs_avg_le hf (Q.rows K x.2 x.1)) le_rfl
      _ = _ := by
        rw [pow_zero, one_mul, hb]
        ring
  intro q hq ε hε
  obtain ⟨C, hC, s₀, hs₀⟩ := hM (2 * q) (by linarith)
  obtain ⟨s, hs⟩ := exists_nat_ge (2 * q * ((s₀ : ℝ) + 1))
  have hspos : s ≠ 0 := by
    rintro rfl
    have : (0 : ℝ) ≤ s₀ := Nat.cast_nonneg _
    push_cast at hs
    nlinarith
  have ht := nexort_scalar_rate Q hfst (htail (.poly s hspos)) K hg
  refine (lpRate_of_tail he hq hC hs₀ hs hspos ht hε).congr fun n => ?_
  rw [eLpNorm_map_measure (he n).aestronglyMeasurable (hZ n)]
  congr 2
  funext ω
  simp only [Function.comp, e, centred, Q, PrimitiveProgram.avg, ScalarProgram.ketAvg, shiftPrefix_rows,
    shiftPrefix_ketRow, sub_add_cancel, zero_add]

/-- Lᵖ root rates propagate through every Avg of a PL Setup 2.6.3 history, fed-back scalars included. -/
theorem gaussian_history_lp_rate {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ} (H : ScalarHistory M V d r)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    LpRootRate μ (fun n ω => ‖H.eval (X n ω) (θ n ω) - H.limit c₀‖) := by
  induction H with
  | inputs => exact hθ
  | @avg r k H P i ih =>
    have hmv := aemeasurable_history H (fun n => (hX n).measurable) hm
    have hy (n : ℕ) : AEMeasurable (fun ω => P.avg (fun u => u i) (H.eval (X n ω) (θ n ω)) (X n ω)) μ :=
      (measurable_readout (K := k) P (continuous_apply i) n).comp_aemeasurable
        (f := fun ω => ((X n ω, H.eval (X n ω) (θ n ω)) : VectorInput M V r n)) ((hX n).aemeasurable.prodMk (hmv n))
    exact lpRootRate_cons hmv hy ih (readout_lp_rate_pl P (pseudoLipschitz_coord i) hX hmv ih)

/-- Rem 2.6.11 [TP4b:1241-1246] for the scalars of PL Def 2.6.1 programs on Setup 2.6.3 draws, with the initial
    scalars Õ(n^-1/2) in every Lᵖ [TP4b:4420-4421]: every scalar is Õ(n^-1/2) around c̊ in every Lᵖ and its law is
    within Õ(n^-1/2) of δ at c̊ in W_q. (+) every finite real q ≥ 1, not only W₂; Avg feedback, any coupling of
    scalars and draw. (=) Õ is n^(-1/2+ε) for every ε > 0; c̊ by Def 2.6.5's clauses (`KetLimit`); Setup 2.6.4 is
    `nexort_scalar_wasserstein`. (−) the initial Õ is read in Lᵖ, not in Def 1.2.5's a.s. sense: the paper's own fix,
    needed by `nexort_wasserstein_witness`. -/
theorem nexort_pl_wasserstein {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ} {a b : ℕ} (N : Nexort M V d a b)
    (hN : N.PL) (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) {v : Fin b → ℝ} (hv : (N.hist hN).KetLimit c₀ v) :
    LpRootRate μ (fun n ω => ‖(N.exec (X n ω) (θ n ω)).2 - v‖) ∧
      ∀ q : ℝ, 1 ≤ q → ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) *
        wasserstein q (μ.map fun ω => (N.exec (X n ω) (θ n ω)).2) (Measure.dirac v)) atTop (𝓝 0) := by
  obtain rfl := (ScalarHistory.ketLimit_iff c₀ _ v).1 hv
  have hscal (n : ℕ) (ω : S) : (N.exec (X n ω) (θ n ω)).2 = (N.hist hN).eval (X n ω) (θ n ω) :=
    (Nexort.compile_exec N hN _ _).1
  simp only [hscal]
  have hrate := gaussian_history_lp_rate (N.hist hN) hX hm hθ
  exact ⟨hrate, hrate.wasserstein_dirac (aemeasurable_history _ (fun n => (hX n).measurable) hm)⟩

/-- The executed rows of a PL primitive program, any columns selected, are within Õ(n^-1/2) of n iid joint ket rows
    in the tensor W_q for every finite real q ≥ 1, under any coupling of scalars and draw with Lᵖ-rate scalars. -/
theorem rows_wasserstein (P : PrimitiveProgram M V r) (K : ℕ) {m : ℕ} (σ : Fin m → Fin (K + K))
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) (q : ℝ) (hq : 1 ≤ q) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      (μ.map fun ω α j => P.rows K (θ n ω) (X n ω) α (σ j))
      (Measure.pi fun _ : Fin n => (ketLaw P.encoded c₀ K).map fun u j => u (σ j))) atTop (𝓝 0) := by
  obtain ⟨hZ, hfst, htail, hmom⟩ := centred_laws hX hm hθ
  let Q := shiftPrefix P c₀
  have : ∀ n, IsProbabilityMeasure (μ.map (centred X θ c₀ n)) := fun n =>
    (Measure.isProbabilityMeasure_map_iff (hZ n)).2 inferInstance
  let R (n : ℕ) (x : VectorInput M V r n) := Q.rows K x.2 x.1
  have hR (n : ℕ) : Measurable (R n) := measurable_primitive_rows Q K n
  let Sel (n : ℕ) (B : Rows n (K + K)) : Rows n m := fun α j => B α (σ j)
  have hS (n : ℕ) : Measurable (Sel n) :=
    measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (σ j)).comp (measurable_pi_apply α)
  have hrows (n : ℕ) : ((μ.map (centred X θ c₀ n)).map (R n)).map (Sel n) =
      μ.map fun ω α j => P.rows K (θ n ω) (X n ω) α (σ j) := by
    rw [Measure.map_map (hS n) (hR n),
      AEMeasurable.map_map_of_aemeasurable ((hS n).comp (hR n)).aemeasurable (hZ n)]
    congr 1
    funext ω
    simp only [Function.comp, Sel, R, centred, Q, shiftPrefix_rows, sub_add_cancel]
  have hket (n : ℕ) : (Measure.pi fun _ : Fin n => ketLaw Q.encoded 0 K).map (Sel n) =
      Measure.pi fun _ : Fin n => (ketLaw P.encoded c₀ K).map fun u j => u (σ j) := by
    have hk : ketLaw Q.encoded 0 K = ketLaw P.encoded c₀ K := by
      rw [ketLaw, ketLaw, shiftPrefix_ketRow, zero_add]
    have hΦ : Outer.CoordPL (P.encoded.ketRow c₀ K K) := (Outer.frRows_good (kernPL_at P.encoded c₀) le_rfl).1
    have : IsProbabilityMeasure (ketLaw P.encoded c₀ K) :=
      (Measure.isProbabilityMeasure_map_iff hΦ.continuous.aemeasurable).2 inferInstance
    rw [hk]
    exact Measure.pi_map_pi fun _ => (measurable_pi_iff.2 fun j => measurable_pi_apply (σ j)).aemeasurable
  -- Moments of the two marginals, then of the trace distance under every coupling of them.
  have hA : PolyMoments (fun n => (μ.map (centred X θ c₀ n)).map (R n)) fun _ A => ‖A‖ :=
    (PolyMoments.comp_iff (fun n => (hR n).aemeasurable) (fun _ => rfl)
      fun _ => continuous_norm.aestronglyMeasurable).2 (polyMoments_rows Q K hfst hmom)
  obtain ⟨C₁, hC₁, r₁, h₁⟩ := hA (2 * q) (by linarith)
  obtain ⟨C₂, hC₂, r₂, h₂⟩ := polyMoments_ket Q.encoded K (2 * q) (by linarith)
  let w : ℝ≥0∞ := ENNReal.ofReal (Real.sqrt ((K + K : ℕ) : ℝ))
  obtain ⟨s, hs⟩ := exists_nat_ge (2 * q * (((r₁ + r₂ : ℕ) : ℝ) + 1))
  have hspos : s ≠ 0 := by
    rintro rfl
    have : (0 : ℝ) ≤ ((r₁ + r₂ : ℕ) : ℝ) := Nat.cast_nonneg _
    push_cast at hs this
    nlinarith
  obtain ⟨π, hπ₁, hπ₂, hπ⟩ := nexort_vector_rate Q hfst (htail (.poly s hspos)) K
  have : ∀ n, IsProbabilityMeasure (π n) := fun n =>
    (Measure.isProbabilityMeasure_map_iff measurable_fst.aemeasurable).1 (by rw [hπ₁ n]; infer_instance)
  have hmom' : ∀ᶠ n in atTop, eLpNorm (fun v : Rows n (K + K) × Rows n (K + K) => traceDistance v.1 v.2)
      (ENNReal.ofReal (2 * q)) (π n) ≤ w * (C₁ + C₂) * ((n : ℝ≥0∞) + 1) ^ (r₁ + r₂) := by
    filter_upwards [h₁, h₂] with n hn₁ hn₂
    have hw : 1 ≤ (n : ℝ≥0∞) + 1 := le_add_self
    calc
      _ ≤ eLpNorm (Real.sqrt ((K + K : ℕ) : ℝ) • fun v : Rows n (K + K) × Rows n (K + K) => ‖v.1‖ + ‖v.2‖)
          (ENNReal.ofReal (2 * q)) (π n) :=
        eLpNorm_mono_real measurable_traceDistance.aestronglyMeasurable fun v => by
          rw [Real.norm_of_nonneg (show 0 ≤ traceDistance v.1 v.2 from Real.sqrt_nonneg _), Pi.smul_apply,
            smul_eq_mul]
          exact traceDistance_le v.1 v.2
      _ ≤ w * (eLpNorm (fun v : Rows n (K + K) × Rows n (K + K) => ‖v.1‖) (ENNReal.ofReal (2 * q)) (π n) +
          eLpNorm (fun v : Rows n (K + K) × Rows n (K + K) => ‖v.2‖) (ENNReal.ofReal (2 * q)) (π n)) := by
        rw [eLpNorm_const_smul, Real.enorm_of_nonneg (Real.sqrt_nonneg _)]
        exact mul_le_mul_right (eLpNorm_add_le (ENNReal.one_le_ofReal.2 (by linarith))) _
      _ ≤ w * (C₁ * ((n : ℝ≥0∞) + 1) ^ (r₁ + r₂) + C₂ * ((n : ℝ≥0∞) + 1) ^ (r₁ + r₂)) := by
        have e₁ : eLpNorm (fun v : Rows n (K + K) × Rows n (K + K) => ‖v.1‖) (ENNReal.ofReal (2 * q)) (π n) =
            eLpNorm (fun A : Rows n (K + K) => ‖A‖) (ENNReal.ofReal (2 * q))
              ((μ.map (centred X θ c₀ n)).map (R n)) := by
          rw [← hπ₁ n, eLpNorm_map_measure continuous_norm.aestronglyMeasurable measurable_fst.aemeasurable]
          rfl
        have e₂ : eLpNorm (fun v : Rows n (K + K) × Rows n (K + K) => ‖v.2‖) (ENNReal.ofReal (2 * q)) (π n) =
            eLpNorm (fun B : Rows n (K + K) => ‖B‖) (ENNReal.ofReal (2 * q))
              (Measure.pi fun _ : Fin n => ketLaw Q.encoded 0 K) := by
          rw [← hπ₂ n, eLpNorm_map_measure continuous_norm.aestronglyMeasurable measurable_snd.aemeasurable]
          rfl
        rw [e₁, e₂]
        gcongr
        · exact hn₁.trans (mul_le_mul_right (pow_le_pow_right₀ hw (Nat.le_add_right r₁ r₂)) C₁)
        · exact hn₂.trans (mul_le_mul_right (pow_le_pow_right₀ hw (Nat.le_add_left r₂ r₁)) C₂)
      _ = _ := by ring
  have hlim := lpRate_of_tail (ν := π) (fun n => measurable_traceDistance) hq
    (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.add_ne_top.2 ⟨hC₁, hC₂⟩)) hmom' hs hspos hπ hε
  have hlim' := ENNReal.Tendsto.const_mul hlim (Or.inr (ENNReal.ofReal_ne_top (r := Real.sqrt m)))
  rw [mul_zero] at hlim'
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim' (fun _ => zero_le) fun n => ?_
  refine (mul_le_mul_right ?_ _).trans_eq (mul_left_comm _ _ _)
  have hSS : Measurable (Prod.map (Sel n) (Sel n)) := (hS n).prodMap (hS n)
  have h₁ : ((π n).map (Prod.map (Sel n) (Sel n))).map Prod.fst =
      μ.map fun ω α j => P.rows K (θ n ω) (X n ω) α (σ j) := by
    rw [Measure.map_map measurable_fst hSS, show Prod.fst ∘ Prod.map (Sel n) (Sel n) = Sel n ∘ Prod.fst from rfl,
      ← Measure.map_map (hS n) measurable_fst, hπ₁ n, hrows n]
  have h₂ : ((π n).map (Prod.map (Sel n) (Sel n))).map Prod.snd =
      Measure.pi fun _ : Fin n => (ketLaw P.encoded c₀ K).map fun u j => u (σ j) := by
    rw [Measure.map_map measurable_snd hSS, show Prod.snd ∘ Prod.map (Sel n) (Sel n) = Sel n ∘ Prod.snd from rfl,
      ← Measure.map_map (hS n) measurable_snd, hπ₂ n, hket n]
  refine (tensorWasserstein_le (by linarith) h₁ h₂).trans ?_
  rw [eLpNorm_map_measure measurable_traceDistance.aestronglyMeasurable hSS.aemeasurable]
  calc
    _ ≤ eLpNorm (Real.sqrt m • fun v : Rows n (K + K) × Rows n (K + K) => traceDistance v.1 v.2)
        (ENNReal.ofReal q) (π n) :=
      eLpNorm_mono_real (measurable_traceDistance.comp hSS).aestronglyMeasurable fun v => by
        rw [Pi.smul_apply, smul_eq_mul, Function.comp_apply,
          Real.norm_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _)]
        exact traceDistance_cols_le σ v.1 v.2
    _ = _ := by rw [eLpNorm_const_smul, Real.enorm_of_nonneg (Real.sqrt_nonneg _)]

/-- Any hats and kets satisfying Def 2.6.5's clauses of a compiled program give its vectors Lean's joint ket law. -/
theorem Nexort.map_col_ket {a b : ℕ} {N : Nexort M V d a b} (hN : N.PL) {c : Fin b → ℝ} {Ω : Type*}
    [MeasurableSpace Ω] {ρ : Measure Ω} [IsProbabilityMeasure ρ] {zh Z H : Ω → Fin a → ℝ}
    (hk : (N.prog hN).KetClauses c ρ zh Z H) :
    ρ.map (fun ω j => Fin.append (Z ω) (H ω) (N.col j)) =
      (ketLaw (N.prog hN).encoded c a).map fun u j => u (N.col j) := by
  obtain ⟨zHat, -, huniq⟩ := (nexort_ket_law.{_, 0} (N.prog hN) c a).1
  obtain ⟨hlaw, hmeas, -⟩ := huniq ρ zh Z H hk
  have hΦ : Outer.CoordPL ((N.prog hN).encoded.ketRow c a a) :=
    (Outer.frRows_good (kernPL_at (N.prog hN).encoded _) le_rfl).1
  let g : (Fin a → ℝ) × (Fin (a + a) → ℝ) → Fin a → ℝ := fun x j => x.2 (N.col j)
  have hg : Measurable g := measurable_pi_iff.2 fun j => (measurable_pi_apply (N.col j)).comp measurable_snd
  rw [show (fun ω j => Fin.append (Z ω) (H ω) (N.col j)) = g ∘ fun ω => (zh ω, Fin.append (Z ω) (H ω)) from rfl,
    ← AEMeasurable.map_map_of_aemeasurable hg.aemeasurable hmeas, hlaw,
    Measure.map_map hg (zHat.continuous.measurable.prodMk hΦ.continuous.measurable), ketLaw,
    Measure.map_map (measurable_pi_iff.2 fun j => measurable_pi_apply (N.col j)) hΦ.continuous.measurable]
  rfl

/-- Rem 2.6.11's vector half [TP4b:1244-1246, 4413-4423] with the initial scalars Õ(n^-1/2) in every Lᵖ
    [TP4b:4420-4421]: the law of the executed vectors of a PL Def 2.6.1 program on Setup 2.6.3 draws is within
    Õ(n^-1/2) of n iid copies of the joint law of any Def 2.6.5 kets, in W_q for the distance √⟨‖x_α − y_α‖²⟩_α.
    (+) every finite real q ≥ 1, not only W₂; Avg feedback, any coupling of scalars and draw. (=) Õ is n^(-1/2+ε)
    for every ε > 0; the kets are any solution of the clauses at c̊, on any probability space. (−) the initial Õ is
    read in Lᵖ (as for the scalars). For Setup 2.6.4 and polynomially smooth programs, see
    `nexort_vector_wasserstein_nongaussian_general`. -/
theorem nexort_vector_wasserstein {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ} {a b : ℕ} (N : Nexort M V d a b)
    (hN : N.PL) (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) {v : Fin b → ℝ} (hv : (N.hist hN).KetLimit c₀ v)
    {Ω : Type*} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ] {zh Z H : Ω → Fin a → ℝ}
    (hk : (N.prog hN).KetClauses v ρ zh Z H) (q : ℝ) (hq : 1 ≤ q) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      (μ.map fun ω => (N.exec (X n ω) (θ n ω)).1)
      (Measure.pi fun _ : Fin n => ρ.map fun ω j => Fin.append (Z ω) (H ω) (N.col j))) atTop (𝓝 0) := by
  obtain rfl := (ScalarHistory.ketLimit_iff c₀ _ v).1 hv
  have hvec (n : ℕ) (ω : S) : (N.exec (X n ω) (θ n ω)).1 =
      fun α j => (N.prog hN).rows a ((N.hist hN).eval (X n ω) (θ n ω)) (X n ω) α (N.col j) :=
    (Nexort.compile_exec N hN _ _).2
  simp only [hvec, Nexort.map_col_ket hN hk]
  exact rows_wasserstein (N.prog hN) a N.col hX (aemeasurable_history _ (fun n => (hX n).measurable) hm)
    (gaussian_history_lp_rate (N.hist hN) hX hm hθ) q hq ε hε

end TensorEngine.Programs.OuterNG
