/- The probability layer of the ε = 0 counterexamples (`Programs/Muon/Eps0Limit.lean`, `Programs/Adam/Eps0.lean`): the
   iid network law `netLawD` is invariant under v ↦ −v, so an observable that is odd under it has no nonzero limit in
   probability; limits in probability are unique; the output at init has no atom at 0; the empirical second moments
   of U's first column and of v tend to 1; and convergence in probability of an observable of the program's network
   is the same statement under `matsLaw` and under `netLawD`.

   * `netLawD_flipV` (P1): the flip is measure preserving;
   * `CvP.unique` (P2), `CvP.eq_zero_of_odd` (P3): uniqueness of limits; odd observables have limit 0;
   * `netLawD_out0_null` (P4): P(f_0 = 0) = 0 when act vanishes only at 0;
   * `cvp_V`, `cvp_H` (P5): (Σ v_i²)/n → 1 and (Σ U_i0²)/n → 1;
   * `cvP_matsLaw_iff_netLawD` (P6): the transfer between the program's array law and `netLawD 2`. -/
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.Programs.OddGauss
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Programs.General.Example

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs

/-! ### Limits in probability are unique; odd observables have limit 0 -/

section Cvp

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
  {X : ∀ n, Ω n → ℝ}

/-- Two families of events that cover everything and whose probabilities tend to 0 are impossible. -/
lemma CvP.false_of_cover {A B : ∀ n, Set (Ω n)} (hA : Tendsto (fun n => μ n (A n)) atTop (𝓝 0))
    (hB : Tendsto (fun n => μ n (B n)) atTop (𝓝 0)) (hcov : ∀ n ω, ω ∈ A n ∨ ω ∈ B n) : False := by
  have hone : ∀ n, 1 ≤ μ n (A n) + μ n (B n) := fun n =>
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ μ n (A n ∪ B n) := measure_mono fun ω _ => hcov n ω
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto (hA.add hB) (Eventually.of_forall hone)
  simp at this

/-- **P2.** Limits in probability are unique. -/
lemma CvP.unique {c d : ℝ} (hc : CvP μ X c) (hd : CvP μ X d) : c = d := by
  by_contra hne
  have hε : 0 < |c - d| / 2 := half_pos (abs_pos.2 (sub_ne_zero.2 hne))
  refine CvP.false_of_cover (hc _ hε) (hd _ hε) fun n ω => ?_
  by_contra hω
  simp only [Set.mem_ofPred_eq, not_or, not_le] at hω
  have := abs_sub_le c (X n ω) d
  linarith [abs_lt.1 hω.1, abs_lt.1 hω.2, abs_sub_comm c (X n ω)]

/-- A limit 0 in probability excludes |X_n| ≥ δ with probability tending to 1. -/
lemma CvP.false_of_ge {δ : ℝ} (hδ : 0 < δ) (h : CvP μ X 0)
    (hlow : Tendsto (fun n => μ n {ω | ¬ δ ≤ |X n ω|}) atTop (𝓝 0)) : False :=
  CvP.false_of_cover (h δ hδ) hlow fun n ω => by
    by_cases hω : δ ≤ |X n ω|
    · exact Or.inl (by simpa using hω)
    · exact Or.inr hω

/-- **P3.** A measure-preserving involution-type symmetry under which X is odd forces the limit to be 0. -/
lemma CvP.eq_zero_of_odd {c : ℝ} (hX : ∀ n, Measurable (X n)) (ρ : ∀ n, Ω n → Ω n)
    (hρ : ∀ n, MeasurePreserving (ρ n) (μ n) (μ n)) (hodd : ∀ n ω, X n (ρ n ω) = -X n ω) (h : CvP μ X c) :
    c = 0 := by
  have h1 : CvP μ (fun n ω => X n (ρ n ω)) c := fun ε hε =>
    (h ε hε).congr fun n => ((hρ n).measure_preimage
      (measurableSet_le measurable_const (((hX n).sub_const c).abs)).nullMeasurableSet).symm
  have h2 : CvP μ (fun n ω => -X n ω) c := h1.congr hodd
  have h3 : CvP μ (fun n ω => -X n ω) (-c) := h.comp (fun x => -x) continuous_neg.continuousAt
  linarith [h2.unique h3]

end Cvp

/-! ### The network law -/

end TensorEngine.Programs

namespace TensorEngine.Programs.GenX

section Law

variable {d n : ℕ}

instance (m k : ℕ) : IsProbabilityMeasure (Limits.weightLaw m k) := by
  unfold Limits.weightLaw
  infer_instance

instance (d n : ℕ) : IsProbabilityMeasure (netLawD d n) := by
  unfold netLawD
  infer_instance

/-- **P1.** Flipping the sign of the readout v preserves the iid network law. -/
lemma netLawD_flipV (d n : ℕ) :
    MeasurePreserving (fun θ : (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => (θ.1, θ.2.1, -θ.2.2))
      (netLawD d n) (netLawD d n) := by
  have hneg : MeasurePreserving (fun v : Fin n → ℝ => -v) (stdPi n) (stdPi n) := by
    have h := flipA_measurePreserving (Finset.univ : Finset (Fin n))
    have e : flipA Finset.univ = fun v : Fin n → ℝ => -v := by
      funext v i
      simp [flipA]
    rwa [e] at h
  exact (MeasurePreserving.id _).prod ((MeasurePreserving.id _).prod hneg)

/-! #### No atom at 0 (P4) -/

lemma sum_update_mul {m : ℕ} (ξ c : Fin m → ℝ) (j : Fin m) (x : ℝ) :
    ∑ l, Function.update ξ j x l * c l = x * c j + ∑ l, Function.update ξ j 0 l * c l := by
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
  have : ∀ l ∈ Finset.univ.erase j, Function.update ξ j x l * c l = Function.update ξ j 0 l * c l :=
    fun l hl => by simp [Function.update_of_ne (Finset.ne_of_mem_erase hl)]
  rw [Finset.sum_congr rfl this]
  simp

/-- A linear form with a nonzero coefficient at coordinate j is affine with nonzero slope along j. -/
lemma affine_along {m : ℕ} (c : Fin m → ℝ) (s : ℝ) (j : Fin m) (hcj : c j ≠ 0) (hs : s ≠ 0) (ξ : Fin m → ℝ) :
    ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, (∑ l, Function.update ξ j x l * c l) * s = a * x + b :=
  ⟨c j * s, (∑ l, Function.update ξ j 0 l * c l) * s, mul_ne_zero hcj hs, fun x => by
    rw [sum_update_mul]
    ring⟩

/-- Row i of an iid Gaussian matrix is standard Gaussian: a measurable function of the row that is affine with
    nonzero slope along a coordinate has no atom at 0. -/
lemma weightLaw_row_null {m k : ℕ} (i : Fin m) {κ : (Fin k → ℝ) → ℝ} (hκ : Measurable κ) (j : Fin k)
    (h : ∀ ξ, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, κ (Function.update ξ j x) = a * x + b) :
    Limits.weightLaw m k {E | κ (E i) = 0} = 0 := by
  have hmp := measurePreserving_eval (fun _ : Fin m => stdPi k) i
  rw [weightLaw_eq_pi]
  exact (hmp.measure_preimage (hκ (measurableSet_singleton 0)).nullMeasurableSet).trans
    (NonSmooth.stdPi_zero_null_of_affine j hκ h)

variable {act : ℝ → ℝ}

lemma netOut_neg_v (act : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)
    (x : Fin 2 → ℝ) : netOut act W U (-v) x = -netOut act W U v x := by
  simp [netOut_apply, Finset.sum_neg_distrib]

lemma measurable_netOut (hact : Measurable act) (n : ℕ) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      netOut act θ.2.1 θ.1 θ.2.2 ![1, 0] := by
  simp only [netOut_apply, netH2_apply, netH1_apply]
  fun_prop

/-- **P4.** The output at init has no atom at 0 when act vanishes only at 0. -/
theorem netLawD_out0_null (hact : Measurable act) (h0 : ∀ x, act x = 0 → x = 0) (hn : 0 < n) :
    netLawD 2 n {θ | netOut act θ.2.1 θ.1 θ.2.2 ![1, 0] = 0} = 0 := by
  set i0 : Fin n := ⟨0, hn⟩
  have hsq : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hS : MeasurableSet {θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) |
      netOut act θ.2.1 θ.1 θ.2.2 ![1, 0] = 0} := measurable_netOut hact n (measurableSet_singleton 0)
  unfold netLawD
  rw [Measure.measure_prod_null hS]
  have hU : ∀ᵐ U ∂(Limits.weightLaw n 2), U i0 0 ≠ 0 := by
    have hnull : Limits.weightLaw n 2 {U | (fun r : Fin 2 → ℝ => r 0) (U i0) = 0} = 0 :=
      weightLaw_row_null (κ := fun r : Fin 2 → ℝ => r 0) i0 (by fun_prop) 0 fun ξ => ⟨1, 0, one_ne_zero, fun x => by simp⟩
    exact measure_eq_zero_iff_ae_notMem.1 hnull
  filter_upwards [hU] with U hU0
  simp only [Pi.zero_apply]
  rw [Measure.measure_prod_null (measurable_prodMk_left hS)]
  have hx : act (U i0 0) ≠ 0 := fun h => hU0 (h0 _ h)
  have hh1 : ∀ l, netH1 U ![1, 0] l = U l 0 := fun l => by simp [netH1_apply, Fin.sum_univ_two]
  have hh2 : ∀ W, netH2 act W U ![1, 0] i0 = (∑ l, W i0 l * act (U l 0)) * (1 / Real.sqrt n) := fun W => by
    rw [netH2_apply]
    simp only [hh1]
  have hbad : Limits.weightLaw n n {W | (fun r : Fin n → ℝ => (∑ l, r l * act (U l 0)) * (1 / Real.sqrt n)) (W i0) = 0}
      = 0 :=
    weightLaw_row_null (κ := fun r : Fin n → ℝ => (∑ l, r l * act (U l 0)) * (1 / Real.sqrt n)) i0 (by fun_prop) i0
      (affine_along _ _ i0 hx (one_div_ne_zero hsq))
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 hbad] with W hW
  simp only [Pi.zero_apply]
  have hc : act (netH2 act W U ![1, 0] i0) ≠ 0 := fun h => hW (by
    have := h0 _ h
    rwa [hh2] at this)
  have hκ : Measurable fun v : Fin n → ℝ => netOut act W U v ![1, 0] := by
    simp only [netOut_apply]
    fun_prop
  refine NonSmooth.stdPi_zero_null_of_affine i0 hκ fun ξ => ?_
  simp only [netOut_apply]
  exact affine_along (fun l => act (netH2 act W U ![1, 0] l)) (1 / (n : ℝ)) i0 hc (one_div_ne_zero hn') ξ

/-! #### The second moments (P5) -/

lemma memLp_sq_gaussian : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 1) := by
  have h := (memLp_id_gaussianReal (μ := 0) (v := 1) 4).integrable_norm_pow (by norm_num)
  rw [memLp_two_iff_integrable_sq (by fun_prop)]
  refine h.congr (Filter.Eventually.of_forall fun x => ?_)
  show ‖x‖ ^ 4 = (x ^ 2) ^ 2
  rw [Real.norm_eq_abs, ← pow_mul, Even.pow_abs (by decide)]

lemma integral_sq_gaussian : ∫ x, x ^ 2 ∂(gaussianReal 0 1) = 1 := by
  simpa using integral_sq_gaussianReal_zero 1

lemma cvp_sq_stdPi : CvP (fun n => stdPi n) (fun n v => (∑ i, v i ^ 2) / n) 1 := by
  refine CvP.of_le (fun ε n => ENNReal.ofReal (Var[fun x : ℝ => x ^ 2; gaussianReal 0 1] / (n * ε ^ 2)))
    (fun ε hε => ?_) (fun ε hε => ?_)
  · rw [← ENNReal.ofReal_zero]
    refine ENNReal.tendsto_ofReal ?_
    have : Tendsto (fun n : ℕ => Var[fun x : ℝ => x ^ 2; gaussianReal 0 1] / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_div_atTop_nhds_zero_nat _
    refine this.congr fun n => ?_
    rw [div_div, mul_comm (ε ^ 2)]
  · filter_upwards [eventually_gt_atTop 0] with n hn
    have h := lln_pi_gen (gaussianReal 0 1) memLp_sq_gaussian hn hε
    rw [integral_sq_gaussian] at h
    exact h

lemma pl_sq_coord {k : ℕ} (j : Fin k) : Limits.PseudoLipschitz (fun u : Fin k → ℝ => u j ^ 2) 1 1 := by
  intro u u'
  have h1 : |u j| ≤ ‖u‖ := by simpa using norm_le_pi_norm u j
  have h2 : |u' j| ≤ ‖u'‖ := by simpa using norm_le_pi_norm u' j
  have h3 : |u j - u' j| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') j
  have h4 : |u j + u' j| ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [abs_add_le (u j) (u' j)]
  calc |u j ^ 2 - u' j ^ 2| = |u j + u' j| * |u j - u' j| := by
        rw [← abs_mul]
        ring_nf
    _ ≤ (1 + ‖u‖ + ‖u'‖) * ‖u - u'‖ := mul_le_mul h4 h3 (abs_nonneg _) (by positivity)
    _ = 1 * (1 + ‖u‖ + ‖u'‖) ^ 1 * ‖u - u'‖ := by ring

lemma netLawD_map_v (d n : ℕ) : (netLawD d n).map (fun θ => θ.2.2) = stdPi n :=
  ((measurePreserving_snd (μ := Limits.weightLaw n n) (ν := stdPi n)).comp
    (measurePreserving_snd (μ := Limits.weightLaw n d) (ν := (Limits.weightLaw n n).prod (stdPi n)))).map_eq

lemma netLawD_map_U (d n : ℕ) : (netLawD d n).map (fun θ => θ.1) = Limits.weightLaw n d :=
  measurePreserving_fst.map_eq

/-- **P5.** (Σ v_i²)/n → 1 under the iid network law. -/
theorem cvp_V (d : ℕ) : CvP (fun n => netLawD d n) (fun n θ => (∑ i, θ.2.2 i ^ 2) / n) 1 := by
  have h := CvP.transport (μ' := fun n => netLawD d n) (f := fun n (θ : (Fin n → Fin d → ℝ) ×
    (Fin n → Fin n → ℝ) × (Fin n → ℝ)) => θ.2.2) (fun n => measurable_snd.comp measurable_snd)
    (netLawD_map_v d) cvp_sq_stdPi
  exact h

/-- **P5.** (Σ U_i0²)/n → 1 under the iid network law. -/
theorem cvp_H : CvP (fun n => netLawD 2 n) (fun n θ => (∑ i, θ.1 i 0 ^ 2) / n) 1 := by
  have h := CvP.transport (μ' := fun n => netLawD 2 n) (f := fun n (θ : (Fin n → Fin 2 → ℝ) ×
    (Fin n → Fin n → ℝ) × (Fin n → ℝ)) => θ.1) (fun n => measurable_fst) (netLawD_map_U 2)
    ((lln_rows (pl_sq_coord (0 : Fin 2))).congr_lim (by simpa using integral_sq_coord (1 : ℝ) (0 : Fin 2)))
  exact h

/-! #### The program's array law and `netLawD` (P6) -/

/-- **P6.** Convergence in probability of an observable of the network read from the program's first two G-vars
    (U = [g_0, 0], W = block 0, v = g_1, the G-vars being the Gaussian columns of blocks 1 and 2) under the
    array law `matsLaw` is the same statement as under `netLawD 2`, for an observable that ignores U's second
    column. -/
theorem cvP_matsLaw_iff_netLawD {M : ℕ} (hM : 3 < M)
    (G : ∀ n, (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) → ℝ) (hG : ∀ n, Measurable (G n))
    (hinv : ∀ n θ z, G n (replaceSecond θ.1 z, θ.2) = G n θ) (g : ∀ n, (Idx M n → ℝ) → Fin n → ℕ → ℝ)
    (hg0 : ∀ n Ws, (fun i => g n Ws i 0) = gaussianColumn Ws (blkI hM 1))
    (hg1 : ∀ n Ws, (fun i => g n Ws i 1) = gaussianColumn Ws (blkI hM 2)) (L : ℝ) :
    CvP (fun n => matsLaw M n) (fun n Ws => G n ((fun i => ![g n Ws i 0, 0]), blk Ws (blkI hM 0), fun i => g n Ws i 1)) L
      ↔ CvP (fun n => netLawD 2 n) G L := by
  have key : ∀ n (S : Set ℝ), MeasurableSet S →
      matsLaw M n {Ws | G n ((fun i => ![g n Ws i 0, 0]), blk Ws (blkI hM 0), fun i => g n Ws i 1) ∈ S}
        = netLawD 2 n {θ | G n θ ∈ S} := by
    intro n S hS
    have e : ∀ Ws : Idx M n → ℝ, ((fun i => ![g n Ws i 0, 0]), blk Ws (blkI hM 0), fun i => g n Ws i 1) =
        ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]), blk Ws (blkI hM 0), gaussianColumn Ws (blkI hM 2)) := by
      intro Ws
      rw [← hg0 n Ws, ← hg1 n Ws]
    have hB : ∀ Ws : Idx M n → ℝ, G n (blockNetworkD Ws (blkI hM 0) (blkI hM 2) ![blkI hM 1, blkI hM 3]) =
        G n ((fun i => ![g n Ws i 0, 0]), blk Ws (blkI hM 0), fun i => g n Ws i 1) := by
      intro Ws
      rw [e Ws, ← hinv n ((fun i => ![gaussianColumn Ws (blkI hM 1) i, 0]), blk Ws (blkI hM 0),
        gaussianColumn Ws (blkI hM 2)) (gaussianColumn Ws (blkI hM 3))]
      refine congrArg (G n) (Prod.ext (funext fun i => funext fun j => ?_) rfl)
      fin_cases j <;> simp [blockNetworkD, replaceSecond]
    have hinj : Function.Injective ![blkI hM 1, blkI hM 3] := fun a b h => by
      fin_cases a <;> fin_cases b <;> simp [blkI, Fin.ext_iff] at h ⊢
    have hmap := matsLaw_map_blockNetworkD (M := M) (n := n) (w₀ := blkI hM 0) (wv := blkI hM 2)
      (wU := ![blkI hM 1, blkI hM 3]) hinj (fun j => by fin_cases j <;> simp [blkI, Fin.ext_iff])
      (fun j => by fin_cases j <;> simp [blkI, Fin.ext_iff]) (by simp [blkI, Fin.ext_iff])
    have hset : {Ws : Idx M n → ℝ | G n ((fun i => ![g n Ws i 0, 0]), blk Ws (blkI hM 0), fun i => g n Ws i 1) ∈ S}
        = (fun Ws => blockNetworkD Ws (blkI hM 0) (blkI hM 2) ![blkI hM 1, blkI hM 3]) ⁻¹' (G n ⁻¹' S) := by
      ext Ws
      simp only [Set.mem_ofPred_eq, Set.mem_preimage, hB]
    rw [hset, ← Measure.map_apply (measurable_blockNetworkD _ _ _) (hG n hS), hmap]
    rfl
  constructor
  · intro h ε hε
    exact (h ε hε).congr fun n => key n {y | ε ≤ |y - L|} (measurableSet_le measurable_const
      (measurable_id.sub_const _).abs)
  · intro h ε hε
    exact (h ε hε).congr fun n => (key n {y | ε ≤ |y - L|} (measurableSet_le measurable_const
      (measurable_id.sub_const _).abs)).symm

end Law

end TensorEngine.Programs.GenX
