/- (BF0) of the normalised-stream transport (`Sphere.lean`, S4a) at a Gaussian init (task 45).

   `ngpt_mlp_transport` needs the init branch W_b relu(W_a x_l) to have RMS ≥ 2β at every init stream state x_l. For
   iid N(0, 1) weights (factors 1/√n, 1/√m, the engine's init) this holds with β = β₀ = 1/64 except with probability
   ≤ 2L e^(−min(n, m)/8) (C₀ = 8): given an input of ms ≥ 1/4, the pre-activation W_a x/√n has iid N(0, ms x)
   coordinates (`map_sum_gaussian`), and Σ relu(g)² has the Chernoff lower tail E exp(−relu(g)²/ms) = (1 + 1/√3)/2
   (`lowerTail_relu_sq`); conditionally on W_a the same tail applies to W_b h/√m (`ngptMlp_ms_lower`). In the stack,
   block l's weights are independent of x_l (a function of earlier blocks, `indep_block`) and `stream_inv` pins ms x_l
   ≥ 1/4 on every sample, so no event on the stream is needed (`init_mlp_branch_lower`: a union over the L blocks).
   With the Gaussian operator norm of a square block (`opNorm_bad_le`) `ngpt_mlp_transport_init` gives the transport
   bound with probability ≥ 1 − L(2 e^(−n/8) + (81 e^(−8))^n) → 1 on every ray with log L = o(n). The operator-norm
   event is proved for square blocks (m = n) only; the (BF0) tail holds for all m, n. -/
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.DepthRay.Sphere
import TensorEngine.Proofs.DepthRay.Suffix

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs (stdG)
open TensorEngine.Programs.ResNet (nrm nrm_nonneg nrm_sq)
open Ops
open TensorEngine.Programs.Stab (ms)

/-- E exp(−c relu(z)²) = (1 + 1/√(1 + 2cv))/2 for z ~ N(0, v): relu(z)² + relu(−z)² = z². -/
lemma integral_exp_neg_relu_sq (v : NNReal) {c : ℝ} (hc : 0 ≤ c) :
    ∫ z, Real.exp (-(c * relu z ^ 2)) ∂gaussianReal 0 v = (1 + 1 / Real.sqrt (1 + 2 * c * v)) / 2 := by
  have hb : ∀ f : ℝ → ℝ, Measurable f → (∀ z, 0 ≤ f z ∧ f z ≤ 1) → Integrable f (gaussianReal 0 v) :=
    fun f hf h => (integrable_const (1 : ℝ)).mono' hf.aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by simpa [abs_of_nonneg (h z).1] using (h z).2)
  have hexp : ∀ z : ℝ, 0 ≤ Real.exp (-(c * z ^ 2)) ∧ Real.exp (-(c * z ^ 2)) ≤ 1 := fun z =>
    ⟨(Real.exp_pos _).le, Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg z])⟩
  have hf : Measurable fun z : ℝ => Real.exp (-(c * relu z ^ 2)) := by
    simp only [relu_real]
    fun_prop
  have hi := hb _ hf fun z => by
    simp only [relu_real]
    exact ⟨(Real.exp_pos _).le, Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg (max z 0)])⟩
  rw [ActLower.integral_symmetrize v _ hf hi]
  have hsum : ∀ z : ℝ, Real.exp (-(c * relu z ^ 2)) + Real.exp (-(c * relu (-z) ^ 2))
      = 1 + Real.exp (-(c * z ^ 2)) := by
    intro z
    rcases le_total 0 z with h | h
    · simp [relu_real, max_eq_left h, max_eq_right (neg_nonpos.2 h), add_comm]
    · simp [relu_real, max_eq_right h, max_eq_left (neg_nonneg.2 h)]
  have hg : Measurable fun z : ℝ => Real.exp (-(c * z ^ 2)) := by fun_prop
  simp_rw [hsum]
  rw [integral_add (integrable_const 1) (hb _ hg hexp), ActLower.integral_exp_neg_mul_sq v hc]
  simp

/-- A linear form of one row of an iid Gaussian matrix has the Gaussian law of `map_sum_gaussian`. -/
lemma integral_row {p d : ℕ} (r : Fin p) (c : Fin d → ℝ) {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ W : Fin p → Fin d → ℝ, f (∑ j, W r j * c j) ∂(Measure.pi fun _ : Fin p => stdG (Fin d))
      = ∫ z, f z ∂gaussianReal 0 (∑ j, c j ^ 2).toNNReal := by
  have hG : Measurable fun w : Fin d → ℝ => ∑ j, w j * c j := by fun_prop
  have hm : (stdG (Fin d)).map (fun w : Fin d → ℝ => ∑ j, w j * c j) = gaussianReal 0 (∑ j, c j ^ 2).toNNReal :=
    Programs.Stab.map_sum_gaussian c
  have h2 := integral_map (μ := Measure.pi fun _ : Fin p => stdG (Fin d)) (φ := Function.eval r)
    (measurable_pi_apply r).aemeasurable (f := fun w : Fin d → ℝ => f (∑ j, w j * c j))
    (hf.comp hG).aestronglyMeasurable
  rw [(measurePreserving_eval (fun _ : Fin p => stdG (Fin d)) r).map_eq] at h2
  rw [← hm, integral_map hG.aemeasurable hf.aestronglyMeasurable]
  exact h2.symm

/-- **Lower tail of a relu chi-square**: Σ_r relu((W v/√d)_r)² for a p × d iid Gaussian W is ≥ p·ms(v)/16 except
    with probability e^(−p/8) (Chernoff: E exp(−relu(g)²/ms v) = (1 + 1/√3)/2 ≤ 0.79). -/
lemma lowerTail_relu_sq {p d : ℕ} (hd : 0 < d) (v : Fin d → ℝ) (hs : 0 < Programs.Stab.ms v) :
    (Measure.pi fun _ : Fin p => stdG (Fin d))
        {W | ∑ r, relu (linear (1 / Real.sqrt d) W v r) ^ 2 ≤ p * Programs.Stab.ms v / 16}
      ≤ ENNReal.ofReal (Real.exp (-(p : ℝ) / 8)) := by
  set μ := Measure.pi fun _ : Fin p => stdG (Fin d)
  set s := Programs.Stab.ms v with hsdef
  set c : Fin d → ℝ := fun j => v j * (1 / Real.sqrt d) with hcdef
  have hdr : (0 : ℝ) < d := by exact_mod_cast hd
  have hc : ∑ j, c j ^ 2 = s := by
    simp only [hcdef, mul_pow, div_pow, one_pow, Real.sq_sqrt hdr.le, hsdef, Programs.Stab.ms]
    rw [← sum_mul]
    ring
  set Y : Fin p → (Fin p → Fin d → ℝ) → ℝ := fun r W => relu (∑ j, W r j * c j) ^ 2 with hY
  have hlin : ∀ (W : Fin p → Fin d → ℝ) r, relu (linear (1 / Real.sqrt d) W v r) ^ 2 = Y r W := by
    intro W r
    simp only [hY, linear_apply, hcdef, sum_mul]
    refine congrArg (fun x => relu x ^ 2) (sum_congr rfl fun j _ => by ring)
  have hYm : ∀ r, Measurable (Y r) := fun r => by
    simp only [hY, relu_real]
    fun_prop
  have hind : iIndepFun Y μ :=
    iIndepFun_pi (X := fun _ (z : Fin d → ℝ) => relu (∑ j, z j * c j) ^ 2) fun _ =>
      (by simp only [relu_real]; fun_prop : Measurable fun z : Fin d → ℝ => relu (∑ j, z j * c j) ^ 2).aemeasurable
  have hset : {W | ∑ r, relu (linear (1 / Real.sqrt d) W v r) ^ 2 ≤ p * s / 16}
      = {W | (∑ r, Y r) W ≤ p * s / 16} := by
    ext W
    simp only [Set.mem_ofPred_eq, hlin, Finset.sum_apply]
  rw [hset]
  have hint : Integrable (fun W => Real.exp (-1 / s * (∑ r, Y r) W)) μ :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun W => by
      have h0 : 0 ≤ (∑ r, Y r) W := by
        simp only [Finset.sum_apply, hY]
        exact sum_nonneg fun r _ => sq_nonneg _
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      refine Real.exp_le_one_iff.2 ?_
      have : 0 ≤ 1 / s * (∑ r, Y r) W := by positivity
      linarith [neg_div s (1 : ℝ), show -1 / s * (∑ r, Y r) W = -(1 / s * (∑ r, Y r) W) by ring])
  have hch := measure_le_le_exp_mul_mgf (μ := μ) (X := ∑ r, Y r) (p * s / 16) (t := -1 / s)
    (by rw [neg_div]; exact neg_nonpos.2 (by positivity)) hint
  rw [hind.mgf_sum hYm] at hch
  have hmgf : ∀ r, mgf (Y r) μ (-1 / s) = (1 + 1 / Real.sqrt 3) / 2 := by
    intro r
    have e : ∀ W : Fin p → Fin d → ℝ, Real.exp (-1 / s * Y r W)
        = (fun z : ℝ => Real.exp (-((1 / s) * relu z ^ 2))) (∑ j, W r j * c j) := fun W => by
      simp only [hY]
      congr 1
      ring
    unfold mgf
    simp_rw [e]
    refine (integral_row r c (f := fun z : ℝ => Real.exp (-((1 / s) * relu z ^ 2)))
      (by simp only [relu_real]; fun_prop)).trans ?_
    rw [hc, integral_exp_neg_relu_sq _ (by positivity)]
    have : 1 + 2 * (1 / s) * ((s.toNNReal : NNReal) : ℝ) = 3 := by
      rw [Real.coe_toNNReal _ hs.le]
      field_simp
      norm_num
    rw [this]
  simp only [hmgf, prod_const, card_univ, Fintype.card_fin] at hch
  have h3 : (1 + 1 / Real.sqrt 3) / 2 ≤ 79 / 100 := by
    have : (173 : ℝ) / 100 ≤ Real.sqrt 3 := Real.le_sqrt_of_sq_le (by norm_num)
    have h1 : 1 / Real.sqrt 3 ≤ 100 / 173 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]
      linarith
    linarith
  have hexp : Real.exp (-(-1 / s) * (p * s / 16)) = Real.exp (1 / 16) ^ p := by
    rw [← Real.exp_nat_mul]
    congr 1
    field_simp
  have hbase : Real.exp (1 / 16) * (79 / 100) ≤ Real.exp (-1 / 8) := by
    have h1 : (79 : ℝ) / 100 ≤ Real.exp (-3 / 16) := by linarith [Real.add_one_le_exp (-3 / 16 : ℝ)]
    calc Real.exp (1 / 16) * (79 / 100) ≤ Real.exp (1 / 16) * Real.exp (-3 / 16) := by gcongr
      _ = Real.exp (-1 / 8) := by rw [← Real.exp_add]; norm_num
  calc μ {W | (∑ r, Y r) W ≤ p * s / 16} = ENNReal.ofReal (μ.real {W | (∑ r, Y r) W ≤ p * s / 16}) :=
        (ofReal_measureReal (measure_ne_top _ _)).symm
    _ ≤ ENNReal.ofReal (Real.exp (-(p : ℝ) / 8)) := by
        refine ENNReal.ofReal_le_ofReal (hch.trans ?_)
        rw [hexp, show -(p : ℝ) / 8 = (p : ℕ) * (-1 / 8) by ring, Real.exp_nat_mul, ← mul_pow]
        exact pow_le_pow_left₀ (by positivity) ((mul_le_mul_of_nonneg_left h3 (Real.exp_pos _).le).trans hbase) p

section Block

variable {m n : ℕ}

/-- The weights (W_a, W_b) of one MLP block. -/
abbrev MBlk (m n : ℕ) := (Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)

/-- A block with iid N(0, 1) entries. -/
def blkLaw (m n : ℕ) : Measure (MBlk m n) :=
  (Measure.pi fun _ : Fin m => stdG (Fin n)).prod (Measure.pi fun _ : Fin n => stdG (Fin m))

instance : IsProbabilityMeasure (blkLaw m n) := by
  unfold blkLaw
  infer_instance

lemma ngptMlp_meas (ka kb : ℝ) :
    Measurable fun q : (Fin n → ℝ) × MBlk m n => ngptMlp ka kb q.2.1 q.2.2 q.1 := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [ngptMlp, linear_apply, relu_real]
  fun_prop

lemma ngptBlock_meas (eps epsB factor ka kb : ℝ) (step : Fin n → ℝ) :
    Measurable fun q : (Fin n → ℝ) × MBlk m n =>
      ngptBlock eps epsB factor step (ngptMlp ka kb q.2.1 q.2.2) q.1 := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [ngptBlock, normResidual, normResidualMix, rmsnorm_apply, meanSquare_eq, ngptMlp, linear_apply,
    relu_real]
  fun_prop

/-- **One block at a Gaussian init**: for a fixed input with ms x ≥ q > 0, the MLP branch W_b relu(W_a x) (factors
    1/√n, 1/√m) has ms ≥ q/256 except with probability e^(−m/8) + e^(−n/8) (two relu chi-square lower tails). -/
lemma ngptMlp_ms_lower (hn : 0 < n) (hm : 0 < m) {q : ℝ} (hq : 0 < q) {x : Fin n → ℝ} (hx : q ≤ ms x) :
    blkLaw m n {W | ms (ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt m) W.1 W.2 x) ≤ q / 256}
      ≤ ENNReal.ofReal (Real.exp (-(m : ℝ) / 8)) + ENNReal.ofReal (Real.exp (-(n : ℝ) / 8)) := by
  set ka := 1 / Real.sqrt n
  set kb := 1 / Real.sqrt m
  set bad1 : Set (Fin m → Fin n → ℝ) := {Wa | ∑ r, relu (linear ka Wa x r) ^ 2 ≤ m * ms x / 16} with hbad1
  have hm1 : MeasurableSet bad1 := by
    have : Measurable fun Wa : Fin m → Fin n → ℝ => ∑ r, relu (linear ka Wa x r) ^ 2 := by
      simp only [linear_apply, relu_real]
      fun_prop
    exact measurableSet_le this measurable_const
  set B2 : Set (MBlk m n) := {W | W.1 ∉ bad1 ∧ ms (ngptMlp ka kb W.1 W.2 x) ≤ q / 256} with hB2
  have hB2m : MeasurableSet B2 := by
    refine (measurable_fst hm1).compl.inter ?_
    have : Measurable fun W : MBlk m n => ngptMlp ka kb W.1 W.2 x :=
      (ngptMlp_meas ka kb).comp (measurable_const.prodMk measurable_id)
    have hms : Measurable fun W : MBlk m n => ms (ngptMlp ka kb W.1 W.2 x) := by
      simp only [ms]
      exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp this).pow_const 2).div_const _
    exact measurableSet_le hms measurable_const
  have hsub : {W : MBlk m n | ms (ngptMlp ka kb W.1 W.2 x) ≤ q / 256} ⊆ bad1 ×ˢ Set.univ ∪ B2 := by
    intro W hW
    by_cases h1 : W.1 ∈ bad1
    · exact Or.inl ⟨h1, trivial⟩
    · exact Or.inr ⟨h1, hW⟩
  have hxs : 0 < ms x := hq.trans_le hx
  have e1 : (Measure.pi fun _ : Fin m => stdG (Fin n)) bad1 ≤ ENNReal.ofReal (Real.exp (-(m : ℝ) / 8)) :=
    lowerTail_relu_sq hn x hxs
  have e2 : blkLaw m n B2 ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 8)) := by
    unfold blkLaw
    rw [Measure.prod_apply hB2m]
    calc ∫⁻ Wa, (Measure.pi fun _ : Fin n => stdG (Fin m)) (Prod.mk Wa ⁻¹' B2)
          ∂(Measure.pi fun _ : Fin m => stdG (Fin n))
        ≤ ∫⁻ _, ENNReal.ofReal (Real.exp (-(n : ℝ) / 8)) ∂(Measure.pi fun _ : Fin m => stdG (Fin n)) := by
          refine lintegral_mono fun Wa => ?_
          by_cases h1 : Wa ∈ bad1
          · have : Prod.mk Wa ⁻¹' B2 = ∅ := by
              ext Wb
              simp [hB2, h1]
            rw [this, measure_empty]
            exact bot_le
          · set h : Fin m → ℝ := fun r => relu (linear ka Wa x r)
            have hh : q / 16 < ms h := by
              simp only [hbad1, Set.mem_ofPred_eq, not_le] at h1
              have hmr : (0 : ℝ) < m := by exact_mod_cast hm
              simp only [ms, h]
              rw [lt_div_iff₀ hmr]
              nlinarith
            refine le_trans (measure_mono ?_) (lowerTail_relu_sq (p := n) hm h (by linarith))
            · intro Wb hWb
              simp only [Set.mem_preimage, hB2, Set.mem_ofPred_eq] at hWb ⊢
              have hnr : (0 : ℝ) < n := by exact_mod_cast hn
              have h2 := hWb.2
              simp only [ms] at h2
              rw [div_le_iff₀ hnr] at h2
              calc ∑ r, relu (linear kb Wb h r) ^ 2 ≤ ∑ r, linear kb Wb h r ^ 2 := by
                    refine sum_le_sum fun r _ => ?_
                    simp only [relu_real]
                    rcases le_total 0 (linear kb Wb h r) with h3 | h3
                    · rw [max_eq_left h3]
                    · rw [max_eq_right h3]
                      nlinarith [sq_nonneg (linear kb Wb h r)]
                _ ≤ q / 256 * n := h2
                _ ≤ n * ms h / 16 := by nlinarith
      _ = ENNReal.ofReal (Real.exp (-(n : ℝ) / 8)) := by simp
  calc blkLaw m n {W | ms (ngptMlp ka kb W.1 W.2 x) ≤ q / 256} ≤ blkLaw m n (bad1 ×ˢ Set.univ ∪ B2) :=
        measure_mono hsub
    _ ≤ blkLaw m n (bad1 ×ˢ Set.univ) + blkLaw m n B2 := measure_union_le _ _
    _ ≤ _ := by
        refine add_le_add ?_ e2
        unfold blkLaw
        rw [Measure.prod_prod, measure_univ, mul_one]
        exact e1

lemma exp_add_le_two_mul_min :
    ENNReal.ofReal (Real.exp (-(m : ℝ) / 8)) + ENNReal.ofReal (Real.exp (-(n : ℝ) / 8))
      ≤ ENNReal.ofReal (2 * Real.exp (-(min n m : ℕ) / 8)) := by
  rw [← ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le]
  refine ENNReal.ofReal_le_ofReal ?_
  have h1 : Real.exp (-(m : ℝ) / 8) ≤ Real.exp (-(min n m : ℕ) / 8) :=
    Real.exp_le_exp.2 (by have : ((min n m : ℕ) : ℝ) ≤ m := by exact_mod_cast min_le_right n m
                          linarith)
  have h2 : Real.exp (-(n : ℝ) / 8) ≤ Real.exp (-(min n m : ℕ) / 8) :=
    Real.exp_le_exp.2 (by have : ((min n m : ℕ) : ℝ) ≤ n := by exact_mod_cast min_le_left n m
                          linarith)
  linarith

/-- **One block, RMS form**: for ms x ≥ 1/4, Gaussian (W_a, W_b) give RMS(W_b relu(W_a x)/…) ≥ 2β₀ = 1/32 (β₀ = 1/64)
    except with probability 2 e^(−min(n, m)/8) (C₀ = 8). -/
theorem ngptMlp_nrm_lower (hn : 0 < n) (hm : 0 < m) {x : Fin n → ℝ} (hx : 1 / 4 ≤ ms x) :
    blkLaw m n {W | nrm (ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt m) W.1 W.2 x) < 2 * (1 / 64)}
      ≤ ENNReal.ofReal (2 * Real.exp (-(min n m : ℕ) / 8)) := by
  refine le_trans (measure_mono fun W hW => ?_)
    ((ngptMlp_ms_lower hn hm (by norm_num : (0 : ℝ) < 1 / 4) hx).trans exp_add_le_two_mul_min)
  simp only [Set.mem_ofPred_eq] at hW ⊢
  have h := (Real.sqrt_lt' (by norm_num)).1 hW
  linarith

end Block

section Stack

variable {m n L : ℕ}

/-- Block l of the stack sample ω is independent of every measurable function of the earlier blocks. -/
lemma indep_block (l : Fin L) {β : Type*} [MeasurableSpace β] {G : (Fin L → MBlk m n) → β} (hG : Measurable G)
    (hdet : ∀ ω ω' : Fin L → MBlk m n, (∀ j : Fin L, j < l → ω j = ω' j) → G ω = G ω') :
    IndepFun (fun ω : Fin L → MBlk m n => ω l) G (Measure.pi fun _ : Fin L => blkLaw m n) := by
  classical
  have hind : iIndepFun (fun i (ω : Fin L → MBlk m n) => ω i) (Measure.pi fun _ : Fin L => blkLaw m n) :=
    iIndepFun_pi (X := fun _ (b : MBlk m n) => b) fun _ => aemeasurable_id
  set T : Finset (Fin L) := Finset.univ.filter (· < l) with hT
  have hdisj : Disjoint ({l} : Finset (Fin L)) T := by
    rw [Finset.disjoint_left]
    intro j hj hj'
    simp only [hT, Finset.mem_singleton, Finset.mem_filter, Finset.mem_univ, true_and] at hj hj'
    exact lt_irrefl _ (hj ▸ hj')
  have h := hind.indepFun_finset {l} T hdisj fun _ => measurable_pi_apply _
  have hext : Measurable fun v : T → MBlk m n => (fun j => if hj : j ∈ T then v ⟨j, hj⟩ else default :
      Fin L → MBlk m n) :=
    measurable_pi_iff.2 fun j => by
      by_cases hj : j ∈ T <;> simp only [hj, dite_true, dite_false] <;> fun_prop
  have eG : G = (fun v : T → MBlk m n => G fun j => if hj : j ∈ T then v ⟨j, hj⟩ else default)
      ∘ fun ω (i : T) => ω i := by
    funext ω
    refine hdet _ _ fun j hj => ?_
    have : j ∈ T := by simp [hT, hj]
    simp [this]
  have eF : (fun ω : Fin L → MBlk m n => ω l)
      = (fun v : ({l} : Finset (Fin L)) → MBlk m n => v ⟨l, Finset.mem_singleton_self l⟩) ∘ fun ω (i : ({l} : Finset (Fin L))) => ω i := rfl
  rw [eF, eG]
  exact h.comp (measurable_pi_apply _) (hG.comp hext)

/-- The init weights W_a, W_b of block l from the stack sample ω (0 beyond the last block). -/
def wa (ω : Fin L → MBlk m n) (l : ℕ) : Fin m → Fin n → ℝ := if h : l < L then (ω ⟨l, h⟩).1 else 0

def wb (ω : Fin L → MBlk m n) (l : ℕ) : Fin n → Fin m → ℝ := if h : l < L then (ω ⟨l, h⟩).2 else 0

/-- The init stream of the executed nGPT MLP stack with the weights of ω. -/
def initStream (eps epsB factor ka kb : ℝ) (step : ℕ → Fin n → ℝ) (x0 : Fin n → ℝ) (ω : Fin L → MBlk m n) :
    ℕ → Fin n → ℝ :=
  ngptStream eps epsB factor step (fun l => ngptMlp ka kb (wa ω l) (wb ω l)) x0

variable {eps epsB factor ka kb : ℝ} {step : ℕ → Fin n → ℝ} {x0 : Fin n → ℝ}

lemma measurable_blk (l : ℕ) : Measurable fun ω : Fin L → MBlk m n => (wa ω l, wb ω l) := by
  by_cases h : l < L
  · simp only [wa, wb, h, dite_true]
    exact (measurable_pi_apply _)
  · simp only [wa, wb, h, dite_false]
    exact measurable_const

lemma initStream_meas (l : ℕ) :
    Measurable fun ω : Fin L → MBlk m n => initStream eps epsB factor ka kb step x0 ω l := by
  induction l with
  | zero => exact measurable_const
  | succ l ih =>
      exact (ngptBlock_meas (m := m) eps epsB factor ka kb (step l)).comp (ih.prodMk (measurable_blk l))

lemma initStream_det (l : ℕ) (ω ω' : Fin L → MBlk m n) (h : ∀ j : Fin L, (j : ℕ) < l → ω j = ω' j) :
    initStream eps epsB factor ka kb step x0 ω l = initStream eps epsB factor ka kb step x0 ω' l := by
  induction l with
  | zero => rfl
  | succ l ih =>
      have hw : wa ω l = wa ω' l ∧ wb ω l = wb ω' l := by
        by_cases hl : l < L
        · have := h ⟨l, hl⟩ (Nat.lt_succ_self l)
          simp [wa, wb, hl, this]
        · simp [wa, wb, hl]
      have := ih fun j hj => h j (by omega)
      simp only [initStream, ngptStream, ngptBlock] at this ⊢
      rw [this, hw.1, hw.2]

/-- The normalised stream keeps ms ≥ 1/4 on every weight sample (`stream_inv` with ε ≤ 1/4, D ≤ 1/4), so the block
    input is never small. -/
lemma initStream_ms {A d0 : ℝ} (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (hA : 0 ≤ A)
    (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0)
    (hstep : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L) (ω : Fin L → MBlk m n) {l : ℕ} (hl : l < L) :
    1 / 4 ≤ Programs.Stab.ms (initStream eps epsB factor ka kb step x0 ω l) := by
  obtain ⟨ha, ha', -⟩ := step_scale hA hL
  have h := stream_inv (F := fun l => ngptMlp ka kb (wa ω l) (wb ω l)) heps heps' hepsB ha ha' hd0 hd0' hx0 hstep
    l hl.le
  have hp : d0 * (1 / 2) ^ l ≤ d0 := mul_le_of_le_one_right hd0 (pow_le_one₀ (by norm_num) (by norm_num))
  have := h.2
  simp only [initStream]
  linarith

/-- **(BF0) at a Gaussian init**: along the realised init stream of the executed α = 1 nGPT MLP stack
    (`prenorm_mlp_stack(stream="normalized")`: step init L^-1, block weights iid Gaussian), some block has branch RMS
    below 2β₀ = 1/32 (the `hbf0` of `ngpt_mlp_transport`) with probability at most 2L e^(−min(n, m)/8). Block l's
    weights are independent of its input (`indep_block`) and the input has ms ≥ 1/4 (`initStream_ms`). -/
theorem init_mlp_branch_lower {A d0 : ℝ} (hn : 0 < n) (hm : 0 < m) (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4)
    (hepsB : 0 ≤ epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0) (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0)
    (hstep : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L) :
    (Measure.pi fun _ : Fin L => blkLaw m n)
        {ω | ∃ l < L, nrm (ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt m) (wa ω l) (wb ω l)
          (initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt m) step x0 ω l)) < 2 * (1 / 64)}
      ≤ ENNReal.ofReal (L * (2 * Real.exp (-(min n m : ℕ) / 8))) := by
  set ka : ℝ := 1 / Real.sqrt n
  set kb : ℝ := 1 / Real.sqrt m
  set μ := Measure.pi fun _ : Fin L => blkLaw m n
  set X : ℕ → (Fin L → MBlk m n) → Fin n → ℝ := fun l ω => initStream eps epsB factor ka kb step x0 ω l with hX
  have hblock : ∀ l : Fin L, μ {ω | nrm (ngptMlp ka kb (wa ω l) (wb ω l) (X l ω)) < 2 * (1 / 64)}
      ≤ ENNReal.ofReal (2 * Real.exp (-(min n m : ℕ) / 8)) := by
    intro l
    have hXm : Measurable (X l) := initStream_meas l
    have hind : IndepFun (fun ω : Fin L → MBlk m n => ω l) (X l) μ :=
      indep_block l hXm fun ω ω' h => initStream_det l ω ω' fun j hj => h j hj
    have hΦ : Measurable fun ω : Fin L → MBlk m n => (X l ω, ω l) := hXm.prodMk (measurable_pi_apply l)
    set B : Set ((Fin n → ℝ) × MBlk m n) :=
      {q | 1 / 4 ≤ ms q.1 ∧ ms (ngptMlp ka kb q.2.1 q.2.2 q.1) ≤ 1 / 1024} with hB
    have hBm : MeasurableSet B := by
      have h1 : Measurable fun q : (Fin n → ℝ) × MBlk m n => ms q.1 := by
        simp only [ms]
        exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp measurable_fst).pow_const 2).div_const _
      have h2 : Measurable fun q : (Fin n → ℝ) × MBlk m n => ms (ngptMlp ka kb q.2.1 q.2.2 q.1) := by
        simp only [ms]
        exact (Finset.measurable_sum _ fun i _ =>
          ((measurable_pi_apply i).comp (ngptMlp_meas ka kb)).pow_const 2).div_const _
      exact (measurableSet_le measurable_const h1).inter (measurableSet_le h2 measurable_const)
    have hsub : {ω | nrm (ngptMlp ka kb (wa ω l) (wb ω l) (X l ω)) < 2 * (1 / 64)}
        ⊆ (fun ω : Fin L → MBlk m n => (X l ω, ω l)) ⁻¹' B := by
      intro ω hω
      have hwa : wa ω l = (ω l).1 := by simp [wa]
      have hwb : wb ω l = (ω l).2 := by simp [wb]
      simp only [Set.mem_ofPred_eq, hwa, hwb] at hω
      refine ⟨initStream_ms heps heps' hepsB hA hL hd0 hd0' hx0 hstep ω l.2, ?_⟩
      exact ((Real.sqrt_lt' (by norm_num)).1 hω).le.trans (by norm_num)
    have hmap : μ.map (fun ω : Fin L → MBlk m n => (X l ω, ω l)) = (μ.map (X l)).prod (blkLaw m n) := by
      rw [← (measurePreserving_eval (fun _ : Fin L => blkLaw m n) l).map_eq]
      exact (indepFun_iff_map_prod_eq_prod_map_map hXm.aemeasurable (measurable_pi_apply l).aemeasurable).1
        hind.symm
    calc μ {ω | nrm (ngptMlp ka kb (wa ω l) (wb ω l) (X l ω)) < 2 * (1 / 64)} ≤ μ ((fun ω => (X l ω, ω l)) ⁻¹' B) :=
          measure_mono hsub
      _ = (μ.map fun ω => (X l ω, ω l)) B := (Measure.map_apply hΦ hBm).symm
      _ = ∫⁻ x, blkLaw m n (Prod.mk x ⁻¹' B) ∂(μ.map (X l)) := by rw [hmap, Measure.prod_apply hBm]
      _ ≤ ∫⁻ _, ENNReal.ofReal (2 * Real.exp (-(min n m : ℕ) / 8)) ∂(μ.map (X l)) := by
          refine lintegral_mono fun x => ?_
          by_cases hx : 1 / 4 ≤ ms x
          · refine le_trans (measure_mono fun W hW => ?_)
              ((ngptMlp_ms_lower hn hm (by norm_num : (0 : ℝ) < 1 / 4) hx).trans exp_add_le_two_mul_min)
            simp only [Set.mem_preimage, hB, Set.mem_ofPred_eq] at hW ⊢
            linarith [hW.2]
          · have : Prod.mk x ⁻¹' B = ∅ := by
              ext W
              simp only [Set.mem_preimage, hB, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
              exact fun h => hx h.1
            rw [this, measure_empty]
            exact bot_le
      _ = ENNReal.ofReal (2 * Real.exp (-(min n m : ℕ) / 8)) := by
          have : IsProbabilityMeasure (μ.map (X l)) := (Measure.isProbabilityMeasure_map_iff hXm.aemeasurable).2 inferInstance
          simp
  calc μ {ω | ∃ l < L, nrm (ngptMlp ka kb (wa ω l) (wb ω l) (X l ω)) < 2 * (1 / 64)}
      ≤ μ (⋃ l : Fin L, {ω | nrm (ngptMlp ka kb (wa ω l) (wb ω l) (X l ω)) < 2 * (1 / 64)}) := by
        refine measure_mono fun ω ⟨l, hl, h⟩ => ?_
        exact Set.mem_iUnion.2 ⟨⟨l, hl⟩, h⟩
    _ ≤ ∑ l : Fin L, μ {ω | nrm (ngptMlp ka kb (wa ω l) (wb ω l) (X l ω)) < 2 * (1 / 64)} :=
        measure_iUnion_fintype_le _ _
    _ ≤ ∑ _l : Fin L, ENNReal.ofReal (2 * Real.exp (-(min n m : ℕ) / 8)) := sum_le_sum fun l _ => hblock l
    _ = ENNReal.ofReal (L * (2 * Real.exp (-(min n m : ℕ) / 8))) := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg L),
          ENNReal.ofReal_natCast]

end Stack

section OpNorm

variable {n : ℕ}

open TensorEngine.Rules.TrainedDeep (OpG)

lemma opG_of_opNormLe {W : Fin n → Fin n → ℝ} (h : Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8) :
    OpG (1 / Real.sqrt n) W 8 := fun x => by
  have := pow_le_pow_left₀ (nrm_nonneg _) (by simpa using nrm_linear_le_R h x) 2
  rw [mul_pow, nrm_sq, nrm_sq] at this
  simpa [TensorEngine.Rules.TrainedDeep.ms, meanSquare_eq, ms] using this

lemma measurableSet_opBad :
    MeasurableSet {W : Fin n → Fin n → ℝ | ¬ Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8} := by
  have e : {W : Fin n → Fin n → ℝ | ¬ Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8}
      = (⋂ y : Fin n → ℝ, {W : Fin n → Fin n → ℝ |
          ∑ i, (∑ j, W i j / Real.sqrt n * y j) ^ 2 ≤ 8 ^ 2 * ∑ j, y j ^ 2})ᶜ := by
    ext W
    simp [Programs.Stab.OpNormLe]
  rw [e]
  exact (isClosed_iInter fun y => isClosed_le (by fun_prop) continuous_const).measurableSet.compl

/-- **Gaussian operator norm at a square block**: P(W_a has gain > 8 on some input) ≤ (81 e^(−8))^n (`opNorm_bad_le`
    through the law of one block of `matsLaw`). -/
lemma opG_bad_le :
    blkLaw n n {W | ¬ OpG (1 / Real.sqrt n) W.1 8} ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
  have h := Programs.Stab.opNorm_bad_le 1 0 n
  have hlaw := law_blk (L := 1) (n := n) 0
  have hS := measurableSet_opBad (n := n)
  have hνb : νb n {W | ¬ Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8}
      ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
    rw [← hlaw, Measure.map_apply (by unfold Programs.blk; fun_prop) hS]
    exact h
  calc blkLaw n n {W | ¬ OpG (1 / Real.sqrt n) W.1 8}
      ≤ blkLaw n n ({W : Fin n → Fin n → ℝ | ¬ Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8}
          ×ˢ Set.univ) := measure_mono fun W hW => ⟨fun h' => hW (opG_of_opNormLe h'), trivial⟩
    _ = νb n {W | ¬ Programs.Stab.OpNormLe (fun i j => W i j / Real.sqrt n) 8} := by
        unfold blkLaw
        rw [Measure.prod_prod, measure_univ, mul_one]
        rfl
    _ ≤ _ := hνb

end OpNorm

section Init

variable {n L : ℕ}

open TensorEngine.Rules.TrainedDeep (OpG)

/-- The Gaussian-init event of the nGPT MLP stack: every W_a has gain ≤ aA and every init branch has RMS ≥ 2β₀ = 1/32
    at the init stream. -/
def InitGood (eps epsB factor ka kb aA : ℝ) (step : ℕ → Fin n → ℝ) (x0 : Fin n → ℝ) (ω : Fin L → MBlk n n) : Prop :=
  (∀ l < L, OpG ka (wa ω l) aA) ∧
    ∀ l < L, 2 * (1 / 64) ≤ nrm (ngptMlp ka kb (wa ω l) (wb ω l) (initStream eps epsB factor ka kb step x0 ω l))

/-- **Init event at a Gaussian square MLP stack**: the failure probability of (the W_a operator envelope 8 and the
    (BF0) lower bound) is at most L(2 e^(−n/8) + (81 e^(−8))^n), which → 0 whenever log L = o(n). -/
theorem initGood_prob {A d0 eps epsB factor : ℝ} {step : ℕ → Fin n → ℝ} {x0 : Fin n → ℝ} (hn : 0 < n)
    (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L) (hd0 : 0 ≤ d0)
    (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0) (hstep : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L) :
    (Measure.pi fun _ : Fin L => blkLaw n n)
        {ω | ¬ InitGood eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) 8 step x0 ω}
      ≤ ENNReal.ofReal (L * (2 * Real.exp (-(n : ℝ) / 8) + (81 * Real.exp (-8)) ^ n)) := by
  set ka : ℝ := 1 / Real.sqrt n
  set μ := Measure.pi fun _ : Fin L => blkLaw n n
  have hbf := init_mlp_branch_lower (L := L) (m := n) (eps := eps) (epsB := epsB) (factor := factor) (step := step)
    (x0 := x0) hn hn heps heps' hepsB hA hL hd0 hd0' hx0 hstep
  have hop : ∀ l : Fin L, μ {ω : Fin L → MBlk n n | ¬ OpG ka (wa ω l) 8} ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
    intro l
    refine le_trans ?_ (opG_bad_le (n := n))
    have hset : {ω : Fin L → MBlk n n | ¬ OpG ka (wa ω l) 8}
        = (fun ω : Fin L → MBlk n n => ω l) ⁻¹' {W | ¬ OpG ka W.1 8} := by
      ext ω
      simp [wa]
    rw [hset]
    refine le_trans (Measure.le_map_apply (measurable_pi_apply l).aemeasurable _) (le_of_eq ?_)
    rw [(measurePreserving_eval (fun _ : Fin L => blkLaw n n) l).map_eq]
  have hsub : {ω : Fin L → MBlk n n | ¬ InitGood eps epsB factor ka ka 8 step x0 ω}
      ⊆ {ω : Fin L → MBlk n n | ∃ l < L, nrm (ngptMlp ka ka (wa ω l) (wb ω l) (initStream eps epsB factor ka ka step x0 ω l))
            < 2 * (1 / 64)} ∪ ⋃ l : Fin L, {ω : Fin L → MBlk n n | ¬ OpG ka (wa ω l) 8} := by
    intro ω hω
    by_contra hcon
    simp only [Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_and, not_lt, not_not]
      at hcon
    exact hω ⟨fun l hl => hcon.2 ⟨l, hl⟩, fun l hl => hcon.1 l hl⟩
  calc μ {ω : Fin L → MBlk n n | ¬ InitGood eps epsB factor ka ka 8 step x0 ω} ≤ _ := measure_mono hsub
    _ ≤ μ {ω : Fin L → MBlk n n | ∃ l < L, nrm (ngptMlp ka ka (wa ω l) (wb ω l) (initStream eps epsB factor ka ka step x0 ω l))
            < 2 * (1 / 64)} + μ (⋃ l : Fin L, {ω : Fin L → MBlk n n | ¬ OpG ka (wa ω l) 8}) := measure_union_le _ _
    _ ≤ ENNReal.ofReal (L * (2 * Real.exp (-(min n n : ℕ) / 8)))
          + ∑ l : Fin L, μ {ω : Fin L → MBlk n n | ¬ OpG ka (wa ω l) 8} := add_le_add hbf (measure_iUnion_fintype_le _ _)
    _ ≤ ENNReal.ofReal (L * (2 * Real.exp (-(min n n : ℕ) / 8)))
          + ∑ _l : Fin L, ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := add_le_add le_rfl (sum_le_sum fun l _ => hop l)
    _ = ENNReal.ofReal (L * (2 * Real.exp (-(n : ℝ) / 8) + (81 * Real.exp (-8)) ^ n)) := by
        rw [min_self, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
          ← ENNReal.ofReal_mul (Nat.cast_nonneg L), ← ENNReal.ofReal_add (by positivity) (by positivity)]
        ring_nf

/-- **The α = 1 nGPT MLP transport at a Gaussian init**: with probability ≥ 1 − L(2 e^(−n/8) + (81 e^(−8))^n) the init
    weights satisfy `hA` (W_a gain ≤ 8) and `hbf0` (β = 1/64) of `ngpt_mlp_transport`, so its trained-stream and per-block
    bounds hold for every trained history meeting the remaining (deterministic) hypotheses. Verifies the engine's α = 1
    nGPT rows (step init and lr L^-1) with S4a's (BF) discharged at init. -/
theorem ngpt_mlp_transport_init {A d0 eps epsB factor S lam : ℝ} {step : ℕ → Fin n → ℝ} {x0 : Fin n → ℝ}
    (hn : 0 < n) (heps : 0 ≤ eps) (heps' : eps ≤ 1 / 4) (hepsB : 0 ≤ epsB) (hA : 0 ≤ A) (hL : 32 * A ≤ L)
    (hd0 : 0 ≤ d0) (hd0' : d0 ≤ 1 / 8) (hx0 : SInv eps d0 x0) (hS : 0 ≤ S) (hlam : 0 ≤ lam)
    (hstep : ∀ l < L, ∀ i, |factor * step l i| ≤ A / L) :
    ∃ G : Set (Fin L → MBlk n n),
      (Measure.pi fun _ : Fin L => blkLaw n n) Gᶜ
          ≤ ENNReal.ofReal (L * (2 * Real.exp (-(n : ℝ) / 8) + (81 * Real.exp (-8)) ^ n)) ∧
      ∀ ω ∈ G, ∀ {step' : ℕ → Fin n → ℝ} {Wa' Wb' : ℕ → Fin n → Fin n → ℝ} {aB dA dB : ℝ},
        (∀ l < L, ∀ i, |factor * step' l i| ≤ A / L) →
        (∀ l < L, ∀ i, |factor * step' l i - factor * step l i| ≤ lam * S / L) →
        0 ≤ aB → 0 ≤ dA → 0 ≤ dB →
        (∀ l < L, OpG (1 / Real.sqrt n) (Wa' l) 8) → (∀ l < L, OpG (1 / Real.sqrt n) (Wb' l) aB) →
        (∀ l < L, OpG (1 / Real.sqrt n) (fun r a => Wa' l r a - wa ω l r a) (lam * dA)) →
        (∀ l < L, OpG (1 / Real.sqrt n) (fun a r => Wb' l a r - wb ω l a r) (lam * dB)) →
        lam * ((dB * 8 + aB * dA) + aB * 8 * ((2 * (2 * S + A * (dB * 8 + aB * dA) / (1 / 64)))
          * Real.exp (4 * d0 + (18 + 2 * (aB * 8) / (1 / 64)) * A))) ≤ 1 / 64 →
        nrm (fun i => ngptStream eps epsB factor step' (fun l => ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt n) (Wa' l) (Wb' l))
              x0 L i - initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) step x0 ω L i)
            ≤ lam * (2 * (2 * S + A * (dB * 8 + aB * dA) / (1 / 64)))
              * Real.exp (4 * d0 + (18 + 2 * (aB * 8) / (1 / 64)) * A) ∧
          ∀ l < L, nrm (fun i => ngptBlock eps epsB factor (step' l) (ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt n) (Wa' l) (Wb' l))
                (initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) step x0 ω l) i
              - ngptBlock eps epsB factor (step l) (ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt n) (wa ω l) (wb ω l))
                (initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) step x0 ω l) i)
            ≤ lam * (2 * (2 * S + A * (dB * 8 + aB * dA) / (1 / 64))) / L := by
  refine ⟨{ω | InitGood eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) 8 step x0 ω},
    initGood_prob hn heps heps' hepsB hA hL hd0 hd0' hx0 hstep, ?_⟩
  intro ω hω step' Wa' Wb' aB dA dB hs' hds haB hdA hdB hA' hB' hdA' hdB' hsmall
  have hω : InitGood eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) 8 step x0 ω := hω
  exact ngpt_mlp_transport (Wa := wa ω) (Wb := wb ω) (Wa' := Wa') (Wb' := Wb') hstep hs' hds (by norm_num) haB hdA
    hdB hω.1 hA' hB' hdA' hdB' heps heps' hepsB hA hL hd0 hd0' hx0 hS (by norm_num : (0 : ℝ) < 1 / 64) hlam
    (fun l hl => hω.2 l hl) hsmall

end Init
