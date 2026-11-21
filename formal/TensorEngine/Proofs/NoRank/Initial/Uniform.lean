import TensorEngine.Proofs.Programs.General.X.Congr
import TensorEngine.Proofs.Programs.NoRank.ScalarLimit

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
        change (∑ i, h (Fin.append c (ProgramsAS.momV (atS ψ' c) G)) (G i)) / n =
          (∑ i, h (coefS ψ c G₀) (G₀ i)) / n
        rw [hmV, show G = G₀ from hg]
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
  · rw [← hmp.integral_comp he (fun W => (T n c W) ^ 2)]
    simpa only [sq_abs, hread] using (hq 2).2

/-- P67 Theorem 2, (53)–(58), controls the uniform bias required in P68 R2 via mean absolute error. -/
theorem average_compact_center :
    Continuous t ∧ ∀ R : ℝ, 0 ≤ R → ∀ ε > 0,
      ∀ᶠ n in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
        (∫ W, |T n c W - t c| ∂(matsLaw M n)) < ε := by
  sorry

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
  refine ⟨(average_compact_center mat tr σ φ ψ K h hφ hψ hh).1, ?_⟩
  sorry

end TensorEngine.Programs.NoRank.Initial
