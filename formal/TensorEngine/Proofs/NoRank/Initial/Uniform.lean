import TensorEngine.Proofs.Programs.General.X.Congr
import TensorEngine.Proofs.Blocks.RectZdot.RayTransfer
import TensorEngine.Proofs.Programs.NoRank.ScalarLimit
import TensorEngine.Proofs.Programs.Rate.Stab
import TensorEngine.Proofs.VardimPL.Master

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

open ProgramsAS (atS gS coefS JointPLS)
open Limits (PseudoLipschitz)

/-- Complete convergence on each compact parameter cube, with its deterministic limit function. -/
def UniformLimit {r : ℕ} {X : ℕ → Type*} [∀ n, MeasurableSpace (X n)]
    (ν : ∀ n, Measure (X n)) (T : ∀ n, (Fin r → ℝ) → X n → ℝ) (t : (Fin r → ℝ) → ℝ) : Prop :=
  Continuous t ∧ ∀ R : ℝ, 0 ≤ R → ∀ ε > 0, Rate.SummableRate fun n =>
    ν n {x | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ ε < |T n c x - t c|}

variable {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ) (h : (Fin (r + K) → ℝ) → (Fin K → ℝ) → ℝ)

/-- The terminal test of the square encoding at fixed external scalars. -/
def sampleAverage (n : ℕ) (c : Fin r → ℝ) (W : Idx M n → ℝ) : ℝ :=
  let G := gS mat tr σ φ ψ c n K W
  (∑ i, h (coefS ψ c G) (G i)) / n

/-- The population counterpart of the terminal test. -/
def starAverage (c : Fin r → ℝ) : ℝ :=
  let Φ := atS φ c
  let Ψ := atS ψ c
  ∫ ξ, h (Fin.append c fun b => GenX.momStar mat tr σ Φ Ψ K b)
    (GenX.zG mat tr σ Φ K (GenX.thetaStarG mat tr σ Φ Ψ K K) ξ) ∂(stdPi K)

local notation "T" => sampleAverage mat tr σ φ ψ K h
local notation "t" => starAverage mat tr σ φ ψ K h

variable {L : ℝ} {p : ℕ} (hφ : JointPLS φ) (hψ : JointPLS ψ) (hh : PseudoLipschitz (stacked h) L p)
include hφ hψ hh

open VardimReal in
/-- P67 (42) bounds the second moment of the terminal average uniformly over deterministic parameters. -/
theorem average_square_bound (R : ℝ) (hR : 0 ≤ R) :
    ∃ B : ℝ, ∀ n, 0 < n → ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
      Integrable (T n c) (matsLaw M n) ∧ Integrable (fun W => (T n c W) ^ 2) (matsLaw M n) ∧
        (∫ W, (T n c W) ^ 2 ∂(matsLaw M n)) ≤ B := by
  classical
  -- Install the readout as moment K so the scalar moment table applies to it.
  let ψ' := Function.update ψ K (fun c m u => h (Fin.append c m) u)
  have hlast : ProgramsAS.joinS ψ' K = h := by
    funext m u
    simp only [ProgramsAS.joinS, ψ', Function.update_self, Fin.append_castAdd_natAdd]
  have hψ' : JointPLS ψ' := by
    intro k
    change ∃ l q, PseudoLipschitz (stacked (ProgramsAS.joinS ψ' k)) l q
    by_cases hk : k = K
    · subst k
      rw [hlast]
      exact ⟨L, p, hh⟩
    · have he : ProgramsAS.joinS ψ' k = ProgramsAS.joinS ψ k := by
        funext m u
        simp only [ProgramsAS.joinS, ψ', Function.update_of_ne hk]
      rw [he]
      exact hψ k
  obtain ⟨l, b, q, hprog⟩ := feedbackPL_atS mat tr σ hφ hψ' (K + 1) hR
  obtain ⟨_, Ms, htable⟩ := uniform_moments_family (C := Unit) («T» := K + 1)
    (L := l) (B := b) (R := 1) (p := q) M
  refine ⟨Ms K 2, fun n hn c hc => ?_⟩
  let S := sqSpec mat tr σ (atS φ c) (atS ψ' c)
  obtain ⟨hP, hb⟩ := hprog c hc
  have hq := fun j : ℕ =>
    (htable S rfl hP hb (wd n) n (Balanced.const hn) K (Nat.lt_succ_self K) j).2
  -- Changing moment K preserves every row and each earlier moment used by the readout.
  have hread (W : WIdx S (wd n) → ℝ) : outMoment S (wd n) W K = T n c (toIdx S n W) := by
    let G := gS mat tr σ φ ψ' c n K (toIdx S n W)
    let G₀ := gS mat tr σ φ ψ c n K (toIdx S n W)
    obtain ⟨hg, hm⟩ := GenX.gvarsT_moment_congr mat tr σ (atS φ c) (atS ψ c)
      (atS φ c) (atS ψ' c) K (toIdx S n W) fun k hk _ =>
        ⟨rfl, by simp only [atS, ψ', Function.update_of_ne hk.ne]⟩
    have hmV : ProgramsAS.momV (atS ψ' c) G = ProgramsAS.momV (atS ψ c) G₀ :=
      funext fun j => hm j j.isLt
    calc outMoment S (wd n) W K = GenX.momF (atS ψ' c) G K :=
          moments_eq mat tr σ (atS φ c) (atS ψ' c) n (execute S (wd n) W K) G
            (execute_eq mat tr σ (atS φ c) (atS ψ' c) n W K) K
      _ = (∑ i, h (coefS ψ' c G) (G i)) / n := by rw [ProgramsAS.momF_atS_self, hlast]
      _ = T n c (toIdx S n W) := by
        -- The readout depends on the earlier moments and the rows through the same finite sum.
        exact congrArg₂ (fun (m : Fin K → ℝ) (g : Fin n → Fin K → ℝ) =>
          (∑ i, h (Fin.append c m) (g i)) / (n : ℝ)) hmV (show G = G₀ from hg)
  have hcont := continuous_outMoment_of (S := S) («T» := K + 1) (wd n)
    (fun _ hk => hP.continuous_input hk) (fun _ hk => hP.continuous_moment hk) (Nat.lt_succ_self K)
  have hi : Integrable (fun W => outMoment S (wd n) W K) (law S (wd n)) :=
    (integrable_norm_iff hcont.aestronglyMeasurable).1 (by
      simpa only [Real.norm_eq_abs, pow_one] using (hq 1).1)
  -- Relabelling the one-class Gaussian seed preserves integrability and the integral.
  have hmp := toIdx_measurePreserving S n
  have he := toIdx_measurableEmbedding S n
  refine ⟨(hmp.integrable_comp_emb he).1 ?_, (hmp.integrable_comp_emb he).1 ?_, ?_⟩
  · change Integrable (fun W => T n c (toIdx S n W)) (law S (wd n))
    simpa only [hread] using hi
  · change Integrable (fun W => (T n c (toIdx S n W)) ^ 2) (law S (wd n))
    simpa only [sq_abs, hread] using (hq 2).1
  · -- The square spec has exactly M matrices, so its transported integral has the required law.
    calc
      (∫ W, (T n c W) ^ 2 ∂(matsLaw M n)) =
          ∫ W, (T n c (toIdx S n W)) ^ 2 ∂(law S (wd n)) :=
        (hmp.integral_comp he (fun W => (T n c W) ^ 2)).symm
      _ ≤ Ms K 2 := by simpa only [sq_abs, hread] using (hq 2).2

private lemma measurable_sampleAverage (n : ℕ) (c : Fin r → ℝ) : Measurable (T n c) := by
  let G := gS mat tr σ φ ψ c n K
  have hψc := jointPL_atS hψ c
  have hG : Measurable G :=
    GenX.measurable_gvarsTM mat tr σ (GenX.meas_xM σ (jointPL_atS hφ c) hψc) K
  have hm : Measurable fun W => ProgramsAS.momV (atS ψ c) (G W) :=
    measurable_pi_iff.2 fun b => (GenX.measurable_momF hψc b).comp hG
  have hc : Measurable fun W => coefS ψ c (G W) :=
    (Fin.continuous_append _ _).measurable.comp (measurable_const.prodMk hm)
  -- Stack the measurable coefficients and row in the argument of the PL test.
  change Measurable fun W => (∑ i, h (coefS ψ c (G W)) (G W i)) / (n : ℝ)
  refine (Finset.measurable_sum _ fun i _ => ?_).div_const (n : ℝ)
  have hu := (measurable_pi_apply i).comp hG
  simpa only [Function.comp_def, stacked, Fin.append_left, Fin.append_right] using
    hh.continuous.measurable.comp ((Fin.continuous_append _ _).measurable.comp (hc.prodMk hu))

private lemma average_subseq_center {k : ℕ → ℕ} (hk : StrictMono k)
    {x : ℕ → Fin r → ℝ} {c : Fin r → ℝ} (hx : Tendsto x atTop (𝓝 c)) (ε : ℝ) (hε : 0 < ε) :
    ∀ᶠ j in atTop, Integrable (T (k j) (x j)) (matsLaw M (k j)) ∧
      (∫ W, |T (k j) (x j) W - t c| ∂(matsLaw M (k j))) < ε := by
  classical
  -- Fill the unused widths with the limiting parameter before applying the master theorem.
  let y := Function.extend k x (fun _ => c)
  have hyk (j : ℕ) : y (k j) = x j := hk.injective.extend_apply _ _ j
  have hy : Tendsto y atTop (𝓝 c) := by
    refine Metric.tendsto_atTop.2 fun δ hδ => ?_
    obtain ⟨J, hJ⟩ := Metric.tendsto_atTop.1 hx δ hδ
    refine ⟨k J, fun n hn => ?_⟩
    by_cases hn' : ∃ j, k j = n
    · obtain ⟨j, rfl⟩ := hn'
      rw [hyk]
      exact hJ j (hk.le_iff_le.mp hn)
    · rw [show y n = c from Function.extend_apply' _ _ _ hn', dist_self]
      exact hδ
  have hP : CvP (matsLaw M) (fun n => T n (y n)) (t c) :=
    (master_random_scalars mat tr σ hφ hψ K (θ := fun n _ => y n) (θ0 := c)
      (fun i => Blocks.cvp_of_tendsto ((tendsto_pi_nhds.1 hy) i))).2.1 h L p hh
  let A (j : ℕ) := T (k j) (x j)
  let μ (j : ℕ) := matsLaw M (k j)
  have hA : CvP μ A (t c) := by
    simpa only [A, μ, hyk] using VardimReal.cvp_reindex hP hk.tendsto_atTop
  have hm (j : ℕ) : Measurable (A j) := measurable_sampleAverage mat tr σ φ ψ K h hφ hψ hh _ _
  -- A single cube bounds the second moment along the tail of the parameter sequence.
  obtain ⟨B, hB⟩ := average_square_bound mat tr σ φ ψ K h hφ hψ hh (‖c‖ + 1) (by positivity)
  have hb : ∀ᶠ j in atTop, Integrable (A j) (μ j) ∧
      Integrable (fun W => (A j W) ^ 2) (μ j) ∧ (∫ W, (A j W) ^ 2 ∂(μ j)) ≤ B := by
    filter_upwards [hk.tendsto_atTop.eventually_ge_atTop 1,
      hx.norm.eventually (gt_mem_nhds (lt_add_of_pos_right ‖c‖ one_pos))] with j hj hnorm
    exact hB _ hj _ hnorm.le
  have hcenter : ∀ᶠ j in atTop, Integrable (fun W => |A j W - t c| ^ 2) (μ j) ∧
      (∫ W, |A j W - t c| ^ 2 ∂(μ j)) ≤ 2 * B + 2 * (t c) ^ 2 := by
    filter_upwards [hb] with j ⟨_, hi, hsq⟩
    simp only [sq_abs]
    have h₂ := (memLp_two_iff_integrable_sq (hm j).aestronglyMeasurable).2 hi
    have hd : Integrable (fun W => (A j W - t c) ^ 2) (μ j) := (h₂.sub (memLp_const (t c))).integrable_sq
    refine ⟨hd, ?_⟩
    calc ∫ W, (A j W - t c) ^ 2 ∂(μ j)
        ≤ ∫ W, 2 * (A j W) ^ 2 + 2 * (t c) ^ 2 ∂(μ j) :=
          integral_mono hd ((hi.const_mul 2).add (integrable_const _))
            fun W => by nlinarith [sq_nonneg (A j W + t c)]
      _ ≤ 2 * B + 2 * (t c) ^ 2 := by
        rw [integral_add (hi.const_mul 2) (integrable_const _), integral_const_mul]
        simp only [integral_const, probReal_univ, one_smul]
        linarith only [hsq]
  have hmean := (VardimReal.tendsto_integral_pow_of_cvp hA hm (r := 1) le_rfl hcenter).2
  filter_upwards [hb, hmean.eventually (gt_mem_nhds hε)] with j hj he
  exact ⟨hj.1, by simpa only [pow_one] using he⟩

/-- P67 Theorem 2, (53)–(58), controls the uniform bias required in P68 R2 via mean absolute error. -/
theorem average_compact_center :
    Continuous t ∧ ∀ R : ℝ, 0 ≤ R → ∀ ε > 0,
      ∀ᶠ n in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
        (∫ W, |T n c W - t c| ∂(matsLaw M n)) < ε := by
  classical
  -- Integrate the pointwise triangle inequality in the universe of the matrix draw spaces.
  have tri {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} {f g v : Ω → ℝ}
      (hf : Integrable f μ) (hg : Integrable g μ) (hv : Integrable v μ) :
      (∫ w, |f w - v w| ∂μ) ≤ (∫ w, |f w - g w| ∂μ) + ∫ w, |g w - v w| ∂μ := by
    have hfg : Integrable (fun w => |f w - g w|) μ := (hf.sub hg).abs
    have hgv : Integrable (fun w => |g w - v w|) μ := (hg.sub hv).abs
    calc
      _ ≤ ∫ w, |f w - g w| + |g w - v w| ∂μ :=
        integral_mono (hf.sub hv).abs (hfg.add hgv) fun w => abs_sub_le (f w) (g w) (v w)
      _ = _ := integral_add hfg hgv
  have ht : Continuous t := by
    refine continuous_iff_seqContinuous.2 fun {x c} hx => Metric.tendsto_nhds.2 fun ε hε => ?_
    -- State each fixed-parameter estimate directly at width n before extracting increasing widths.
    have hfixed (j : ℕ) : ∀ᶠ n in atTop, Integrable (T n (x j)) (matsLaw M n) ∧
        (∫ W, |T n (x j) W - t (x j)| ∂(matsLaw M n)) < ε / 2 :=
      average_subseq_center mat tr σ φ ψ K h hφ hψ hh (k := fun n : ℕ => n)
        strictMono_id (x := fun _ => x j) (c := x j) tendsto_const_nhds (ε / 2) (half_pos hε)
    obtain ⟨k, hk, hfix⟩ := extraction_forall_of_eventually hfixed
    filter_upwards [average_subseq_center mat tr σ φ ψ K h hφ hψ hh hk hx (ε / 2) (half_pos hε)] with j hj
    obtain ⟨hi, he⟩ := hfix j
    have hd := tri (μ := matsLaw M (k j)) (f := fun _ => t (x j)) (g := T (k j) (x j))
      (v := fun _ => t c) (integrable_const _) hi (integrable_const _)
    have he' : (∫ W, |t (x j) - T (k j) (x j) W| ∂(matsLaw M (k j))) < ε / 2 := by
      simpa only [abs_sub_comm (t (x j))] using he
    simp only [integral_const, probReal_univ, one_smul] at hd
    change dist (t (x j)) (t c) < ε
    rw [Real.dist_eq]
    linarith only [hd, he', hj.2]
  refine ⟨ht, fun R _ ε hε => ?_⟩
  -- A sequence of violations on the closed ball has a convergent parameter subsequence.
  by_contra hfail
  have hbad : ∃ᶠ n in atTop, ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧
      ε ≤ ∫ W, |T n c W - t c| ∂(matsLaw M n) := by
    apply (not_eventually.1 hfail).mono
    intro n hn
    obtain ⟨c, hc⟩ := not_forall.1 hn
    obtain ⟨hcR, he⟩ := Classical.not_imp.1 hc
    exact ⟨c, hcR, not_lt.1 he⟩
  obtain ⟨k, hk, hbadk⟩ := extraction_of_frequently_atTop hbad
  choose x hx he using hbadk
  obtain ⟨c, _, u, hu, hxc⟩ := (isCompact_closedBall (0 : Fin r → ℝ) R).tendsto_subseq
    (fun j => mem_closedBall_zero_iff.2 (hx j))
  have hc := ht.continuousAt.tendsto.comp hxc
  obtain ⟨j, ⟨hi, hsmall⟩, hdist⟩ := ((average_subseq_center mat tr σ φ ψ K h hφ hψ hh
    (hk.comp hu) hxc (ε / 2) (half_pos hε)).and
    (hc.eventually (Metric.ball_mem_nhds (t c) (half_pos hε)))).exists
  have hd := tri (μ := matsLaw M (k (u j))) (f := T (k (u j)) (x (u j))) (g := fun _ => t c)
    (v := fun _ => t (x (u j))) hi (integrable_const _) (integrable_const _)
  simp only [Function.comp_apply, integral_const, probReal_univ, one_smul] at hd hsmall
  have hclose : |t c - t (x (u j))| < ε / 2 := by
    rw [abs_sub_comm, ← Real.dist_eq]
    exact Metric.mem_ball.1 hdist
  linarith only [hd, hsmall, hclose, he (u j)]

/-- Gaussian enlargement gives any fixed polynomial tail uniformly in the deterministic parameter. -/
theorem average_parameter_tail (R : ℝ) (hR : 0 ≤ R) (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
      matsLaw M n {W | ε ≤ |T n c W - t c|} ≤ ENNReal.ofReal (C / (n : ℝ) ^ s) := by
  obtain ⟨C, D, hC, hD, hstable⟩ := ProgramsAS.avgS_stable (mat := mat) (tr := tr) (σ := σ)
    hφ hψ K (h := h) (abs_nonneg L) (jointPL_bound hh)
  obtain ⟨_, hInt⟩ := average_square_bound mat tr σ φ ψ K h hφ hψ hh R hR
  have hcenter := (average_compact_center mat tr σ φ ψ K h hφ hψ hh).2 R hR (ε / 8) (by positivity)
  -- The operator norms and the order-8D row moment are bounded on one event for the whole cube.
  obtain ⟨a, ha⟩ := rowMom_sup mat tr σ hφ hψ K (8 * D) hR
  let high (n : ℕ) : Set (Idx M n → ℝ) :=
    {W | ∃ x : Fin r → ℝ, ‖x‖ ≤ R ∧ a < rowMom mat tr σ φ ψ K (8 * D) x n W}
  have href : ∀ᶠ n in atTop, matsLaw M n (opBad M n ∪ high n) ≤ ENNReal.ofReal (1 / 4) := by
    have ht : Tendsto (fun n => matsLaw M n (opBad M n) + matsLaw M n (high n)) atTop (𝓝 0) := by
      simpa only [add_zero] using (opBad_tendsto M).add ha
    filter_upwards [ht.eventually (gt_mem_nhds (ENNReal.ofReal_pos.2 (by norm_num : (0 : ℝ) < 1 / 4)))]
      with n hn
    exact (measure_union_le _ _).trans hn.le
  -- Inflating C enforces the stability precondition and makes the readout error less than ε/2.
  let A := max C (C / (ε / 2))
  have hCA : C ≤ A := le_max_left _ _
  have hCε : C ≤ (ε / 2) * A := by
    rw [mul_comm]
    exact (div_le_iff₀ (half_pos hε)).1 (le_max_right _ _)
  have hDpos : (0 : ℝ) < D := by exact_mod_cast (show 0 < D from hD)
  have hr : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / (4 * D : ℝ))) atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  let k := 2 * D * s
  refine ⟨((k : ℝ) + √2) ^ (2 * k), by positivity, ?_⟩
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop ⌈a⌉₊, href, hcenter,
    hr.eventually_gt_atTop (A + R + 1)] with n hn hna hrefn hcn hrn c hc
  let ρ := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hρ : A + R + 1 < ρ := hrn
  have hρ1 : 1 ≤ ρ := by linarith
  have hpow0 : 0 ≤ ρ ^ D := pow_nonneg (zero_le_one.trans hρ1) D
  obtain ⟨hcap, hunit⟩ := stab_small (n := n) hD (show A < ρ by linarith) (hC.trans hCA)
  have hfit : C * ρ ^ D ≤ √n := (mul_le_mul_of_nonneg_right hCA hpow0).trans hcap
  have hsmall : C * ρ ^ D / √n < ε / 2 := calc
    C * ρ ^ D / √n ≤ (ε / 2 * A) * ρ ^ D / √n :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hCε hpow0) (Real.sqrt_nonneg _)
    _ = ε / 2 * (A * ρ ^ D / √n) := by ring
    _ < ε / 2 * 1 := mul_lt_mul_of_pos_left hunit (half_pos hε)
    _ = ε / 2 := mul_one _
  -- Markov's inequality gives the centered test a further bad probability of at most 1/4.
  let offCenter : Set (Idx M n → ℝ) := {W | ε / 2 ≤ |T n c W - t c|}
  have hi : Integrable (fun W => |T n c W - t c|) (matsLaw M n) :=
    ((hInt n hn c hc).1.sub (integrable_const (t c))).abs
  have hoff : matsLaw M n offCenter ≤ ENNReal.ofReal (1 / 4) := by
    refine (Univ.meas_ge_le_ofReal_integral hi (fun _ => abs_nonneg _) (half_pos hε)).trans
      (ENNReal.ofReal_le_ofReal ?_)
    rw [div_le_iff₀ (half_pos hε)]
    linarith [hcn c hc]
  let bad := (opBad M n ∪ high n) ∪ offCenter
  have hbad : matsLaw M n bad ≤ ENNReal.ofReal (1 / 2) := by
    refine (measure_union_le _ _).trans ((add_le_add hrefn hoff).trans_eq ?_)
    rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]
    norm_num
  have hhalf : 1 / 2 ≤ (matsLaw M n).real badᶜ := by
    have hb : (matsLaw M n).real bad ≤ 1 / 2 :=
      (ENNReal.toReal_mono ENNReal.ofReal_ne_top hbad).trans_eq (ENNReal.toReal_ofReal (by norm_num))
    have hu := measureReal_union_le (μ := matsLaw M n) bad badᶜ
    rw [Set.union_compl_self, probReal_univ] at hu
    linarith
  -- Equal parameters leave only the Gaussian matrix perturbation in the stability estimate.
  have hdev := ProgramsAS.deviation_le_of_typical k («T» := T n c) («t» := t c) (ε := ε) (r := ρ)
    (zero_lt_one.trans_le hρ1) hhalf fun W hW V hd => by
      change W ∉ (opBad M n ∪ high n) ∪ {W | ε / 2 ≤ |T n c W - t c|} at hW
      simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hW
      have hrow : rowMom mat tr σ φ ψ K (8 * D) c n W ≤ (n : ℝ) := by
        have hle : rowMom mat tr σ φ ψ K (8 * D) c n W ≤ a :=
          le_of_not_gt fun hgt => hW.1.2 ⟨c, hc, hgt⟩
        exact hle.trans ((Nat.le_ceil a).trans (by exact_mod_cast hna))
      have hmove : |T n c V - T n c W| ≤ C * ρ ^ D / √n :=
        hstable n ρ c c W V hρ1 hfit (opOk hW.1.1) (hc.trans (by linarith))
          (ProgramsAS.rows_le_of_rowMom (G := gS mat tr σ φ ψ c n K W) hD hn hrow) hd.le
          (by simpa only [sub_self, norm_zero, mul_zero] using zero_le_one.trans hρ1)
      calc |T n c V - t c| ≤ |T n c V - T n c W| + |T n c W - t c| := abs_sub_le _ _ _
        _ < ε / 2 + ε / 2 := add_lt_add (hmove.trans_lt hsmall) hW.2
        _ = ε := add_halves ε
  -- The 2k-th distance moment at radius ρ has denominator exactly n^s.
  have hpow : ρ ^ (2 * k) = (n : ℝ) ^ s := by
    have hk : 2 * k = 4 * D * s := by
      dsimp only [k]
      ring
    rw [hk, pow_mul, ProgramsAS.rpow_pow_eq hD]
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal (hpow ▸ hdev)

/-- P68 R2 and P73 (22)–(26) applied to the deterministic parameter family before substitution. -/
theorem average_cube_complete : UniformLimit (matsLaw M) T t := by
  classical
  have ht := (average_compact_center mat tr σ φ ψ K h hφ hψ hh).1
  refine ⟨ht, fun R hR ε hε => ?_⟩
  have he : 0 < ε / 3 := by positivity
  have hR' : 0 ≤ R + 2 := by linarith
  obtain ⟨C, D, hC, hD, hs⟩ := ProgramsAS.avgS_stable (mat := mat) (tr := tr) (σ := σ)
    hφ hψ K (abs_nonneg L) (jointPL_bound hh)
  -- Allow for the rounding of the endpoints when bounding both grid tails and the center.
  obtain ⟨b, Q, hQ, hrow⟩ := rowMom_tail mat tr σ hφ hψ K (8 * D) hR' (r + 2)
  obtain ⟨P, hP, htest⟩ := average_parameter_tail mat tr σ φ ψ K h hφ hψ hh (R + 2) hR' (ε / 3) he (r + 2)
  have huc := (isCompact_closedBall (0 : Fin r → ℝ) (R + 2)).uniformContinuousOn_of_continuous ht.continuousOn
  obtain ⟨δ, hδ, hmod⟩ := Metric.uniformContinuousOn_iff.1 huc (ε / 3) he
  let A := (2 * R + 3) ^ r * (Q + P)
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  -- The operator event and the post-union-bound inverse-square term are summable.
  have hop : Rate.SummableRate (fun n => matsLaw M n (opBad M n)) :=
    Rate.rateIdeal_summableRate.mono (fun n => measure_iUnion_fintype_le _ _)
      (Rate.rateIdeal_summableRate.finset_sum (univ : Finset (Fin M))
        fun w _ => Rate.opNorm_I Rate.rateIdeal_summableRate w)
  have hsum : Summable fun n : ℕ => A / (n : ℝ) ^ 2 :=
    ((Real.summable_one_div_nat_pow.2 one_lt_two).mul_left A).congr fun n => by ring
  have hgrid : Rate.SummableRate (fun n : ℕ => ENNReal.ofReal (A / (n : ℝ) ^ 2)) := by
    unfold Rate.SummableRate
    rw [← ENNReal.ofReal_tsum_of_nonneg (fun n => by positivity) hsum]
    exact ENNReal.ofReal_ne_top
  refine Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) ?_
    (Rate.rateIdeal_summableRate.add hop hgrid)
  -- Enlarge the stability constant so that the interpolation error is below ε/3.
  let C' := max C (3 * C / ε)
  have hC' : C ≤ C' := le_max_left _ _
  have hρ : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / (4 * D : ℝ))) atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop ⌈b⌉₊, hrow, htest,
    (tendsto_one_div_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually (gt_mem_nhds hδ),
    hρ.eventually_gt_atTop (C' + R + 2)] with n hn hnb hrn htn hmesh hlarge
  let ρ := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hbig : C' + R + 2 < ρ := hlarge
  have hρ1 : 1 ≤ ρ := by linarith
  have hρD : 0 ≤ ρ ^ D := pow_nonneg (by linarith) D
  obtain ⟨hCn, hsmall⟩ := stab_small hD (show C' < ρ by linarith) (hC.trans hC')
  have hstep : C * ρ ^ D / √n < ε / 3 := by
    have hscaled := mul_le_mul_of_nonneg_right
      ((div_le_iff₀ hε).1 (show 3 * C / ε ≤ C' from le_max_right _ _)) hρD
    have hlt : C' * ρ ^ D < √n := (div_lt_one (Real.sqrt_pos.2 hn')).1 hsmall
    rw [div_lt_iff₀ (Real.sqrt_pos.2 hn')]
    nlinarith only [hscaled, mul_lt_mul_of_pos_right hlt hε]
  let N := 2 * ⌈(n : ℝ) * R⌉₊ + 1
  let B (z : Fin r → Fin N) : Set (Idx M n → ℝ) :=
    {W | b ≤ rowMom mat tr σ φ ψ K (8 * D) (gridPt n R z) n W} ∪
      {W | ε / 3 ≤ |T n (gridPt n R z) W - t (gridPt n R z)|}
  -- A good grid point controls the sample, and uniform continuity controls the change of center.
  have hsub : {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ R ∧ ε < |T n c W - t c|} ⊆ opBad M n ∪ ⋃ z, B z := by
    rintro W ⟨c, hc, hbad⟩
    by_contra hW
    simp only [B, Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_le] at hW
    obtain ⟨hw, hz⟩ := hW
    obtain ⟨z, hcz⟩ := exists_gridPt hn hc
    have hzR := norm_gridPt_le hn hR z
    have hb : b ≤ (n : ℝ) := (Nat.le_ceil b).trans (by exact_mod_cast hnb)
    have hrows := ProgramsAS.rows_le_of_rowMom hD hn (G := gS mat tr σ φ ψ (gridPt n R z) n K W)
      ((hz z).1.le.trans hb)
    have hcc : √n * ‖c - gridPt n R z‖ ≤ ρ := calc
      _ ≤ √n * (1 / n) := mul_le_mul_of_nonneg_left hcz (Real.sqrt_nonneg _)
      _ ≤ 1 := by
        rw [mul_one_div, div_le_one hn']
        exact Real.sqrt_le_self_iff.2 (Or.inr hn1)
      _ ≤ ρ := hρ1
    have hmove : |T n c W - T n (gridPt n R z) W| ≤ C * ρ ^ D / √n :=
      hs n ρ (gridPt n R z) c W W hρ1 ((mul_le_mul_of_nonneg_right hC' hρD).trans hCn)
        (opOk hw) (hzR.trans (by linarith)) hrows (by simpa using zero_le_one.trans hρ1) hcc
    have hcenter : |t (gridPt n R z) - t c| < ε / 3 := by
      rw [abs_sub_comm, ← Real.dist_eq]
      exact hmod c (mem_closedBall_zero_iff.2 (hc.trans (by linarith))) _ (mem_closedBall_zero_iff.2 hzR)
        (by simpa only [dist_eq_norm] using hcz.trans_lt hmesh)
    have htri := abs_sub_le (T n c W) (T n (gridPt n R z) W) (t c)
    have htri' := abs_sub_le (T n (gridPt n R z) W) (t (gridPt n R z)) (t c)
    linarith only [hbad, htri, htri', hmove.trans_lt hstep, (hz z).2, hcenter]
  have hpoint (z : Fin r → Fin N) : matsLaw M n (B z) ≤ ENNReal.ofReal ((Q + P) / (n : ℝ) ^ (r + 2)) := by
    have hzR := norm_gridPt_le hn hR z
    refine (measure_union_le _ _).trans ((add_le_add (hrn _ hzR) (htn _ hzR)).trans ?_)
    rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_div]
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add le_rfl
    ((measure_iUnion_fintype_le _ _).trans ((sum_le_sum fun z _ => hpoint z).trans ?_))))
  -- Use the grid cardinality estimate with one extra inverse power of the width.
  rw [sum_const, card_univ, Fintype.card_fun]
  simp only [Fintype.card_fin]
  rw [nsmul_eq_mul, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  rw [Nat.cast_pow]
  calc (N : ℝ) ^ r * ((Q + P) / (n : ℝ) ^ (r + 2))
      = (N : ℝ) ^ r * (((Q + P) / n) / (n : ℝ) ^ (r + 1)) := by
          rw [div_div, pow_succ (n : ℝ) (r + 1), mul_comm (n : ℝ) ((n : ℝ) ^ (r + 1))]
    _ ≤ (2 * R + 3) ^ r * ((Q + P) / n) / n :=
      grid_card_le hn hR (y := (Q + P) / n) (by positivity)
    _ = A / (n : ℝ) ^ 2 := by
      dsimp [A]
      field_simp [hn'.ne']
      <;> ring

end TensorEngine.Programs.NoRank.Initial
