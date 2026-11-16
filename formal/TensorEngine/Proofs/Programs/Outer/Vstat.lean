/- NE⊗OR⊤ programs: the law of large numbers for outer nonlinearities of every order (P73 §2, here by a uniform
   conditional LLN instead of Wasserstein distances).

   Setting: rows R_n : Fin n → ℝ^k on any probability spaces whose pseudo-Lipschitz averages converge in probability
   to those of a limit row Φ(ξ), ξ ~ N(0, I_j), Φ with pseudo-Lipschitz coordinates (`LawConv`). For a
   pseudo-Lipschitz kernel q(v; w₁, …, w_r) the V-statistic n^-r Σ_β q(v; R_β₁, …, R_β_r) (diagonals included)
   converges to `vlim Φ r (q v)` uniformly over bounded parameters v (`unif_vstat`): by induction on r, peeling the
   first summed row; the single-row case is a finite δ-net (`unif_lln`), the rest moment tails. With the outer row
   R_α as parameter the convergence holds in mean square over α (`ms_vstat`). -/
import TensorEngine.Proofs.Programs.Outer.Kernel
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Stability.Defs

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PseudoLipschitz)

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))

/-- Events of vanishing probability. -/
def Vanish (S : ∀ n, Set (Ω n)) : Prop := Tendsto (fun n => μ n (S n)) atTop (𝓝 0)

variable {μ}

lemma Vanish.mono {S S' : ∀ n, Set (Ω n)} (h : Vanish μ S) (hs : ∀ n, S' n ⊆ S n) : Vanish μ S' :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le) fun n => measure_mono (hs n)

lemma Vanish.union {A B : ∀ n, Set (Ω n)} (hA : Vanish μ A) (hB : Vanish μ B) :
    Vanish μ fun n => A n ∪ B n := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using hA.add hB)
    (fun _ => zero_le) fun n => measure_union_le _ _

lemma vanish_biUnion {ι : Type*} (T : Finset ι) {S : ι → ∀ n, Set (Ω n)} (h : ∀ t ∈ T, Vanish μ (S t)) :
    Vanish μ fun n => ⋃ t ∈ T, S t n := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using tendsto_finsetSum T h)
    (fun _ => zero_le) fun n => measure_biUnion_finset_le T _

/-- A variable converging in probability exceeds its limit by 1 with vanishing probability. -/
lemma CvP.vanish_gt {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ X c) : Vanish μ fun n => {ω | c + 1 ≤ X n ω} :=
  Vanish.mono (S := fun n => {ω | 1 ≤ |X n ω - c|}) (h 1 one_pos) fun n ω (hω : c + 1 ≤ X n ω) => by
    show 1 ≤ |X n ω - c|
    rw [abs_of_nonneg (by linarith)]
    linarith

variable {j k : ℕ}

/-- The rows R obey the master theorem with limit row Φ: every pseudo-Lipschitz average converges in probability to
    its Gaussian expectation. -/
def LawConv (μ : ∀ n, Measure (Ω n)) (R : ∀ n, Ω n → Fin n → Fin k → ℝ) (Φ : (Fin j → ℝ) → Fin k → ℝ) : Prop :=
  ∀ (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
    CvP μ (fun n ω => (∑ i, f (R n ω i)) / n) (∫ ξ, f (Φ ξ) ∂(stdPi j))

/-- D n ω v → 0 in probability uniformly over bounded parameters v. -/
def UnifSmall {E : Type*} [Norm E] (μ : ∀ n, Measure (Ω n)) (D : ∀ n, Ω n → E → ℝ) : Prop :=
  ∀ ρ ε : ℝ, 0 < ε → Vanish μ fun n => {ω | ∃ v, ‖v‖ ≤ ρ ∧ ε ≤ |D n ω v|}

/-- The moment averages (1/n) Σ_i (1 + ‖R_i‖)^q. -/
def momA {n : ℕ} (q : ℕ) (Rs : Fin n → Fin k → ℝ) : ℝ := (∑ i, (1 + ‖Rs i‖) ^ q) / n

lemma momA_nonneg {n : ℕ} (q : ℕ) (Rs : Fin n → Fin k → ℝ) : 0 ≤ momA q Rs := by
  unfold momA
  positivity

variable {R : ∀ n, Ω n → Fin n → Fin k → ℝ} {Φ : (Fin j → ℝ) → Fin k → ℝ}

lemma LawConv.momA (hR : LawConv μ R Φ) (q : ℕ) :
    CvP μ (fun n ω => momA (q + 1) (R n ω)) (∫ ξ, (1 + ‖Φ ξ‖) ^ (q + 1) ∂(stdPi j)) :=
  (hR (fun u : Fin k → ℝ => (1 + ‖u‖) ^ (q + 1)) _ q (Limits.pseudoLipschitz_one_add_norm_pow q)).congr
    fun _ _ => rfl

/-! ### Deterministic bounds -/

variable {E : Type*} [SeminormedAddCommGroup E] {Q : E × (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- Lipschitz in the parameter on a ball, with weight (1 + ‖z‖)^(p+1). -/
lemma PLn.lip_param (hQ : PLn Q L p) {ρ : ℝ} {v t : E} (hv : ‖v‖ ≤ ρ) (ht : ‖t‖ ≤ ρ) (z : Fin k → ℝ) :
    |Q (v, z) - Q (t, z)| ≤ |L| * (2 + 2 * ρ) ^ p * ‖v - t‖ * (1 + ‖z‖) ^ (p + 1) := by
  have h := hQ.abs (v, z) (t, z)
  have hd : ‖(v, z) - (t, z)‖ = ‖v - t‖ := by simp [Prod.norm_def]
  have hz := norm_nonneg z
  have hρ : 0 ≤ ρ := (norm_nonneg v).trans hv
  have hb : 1 + ‖(v, z)‖ + ‖(t, z)‖ ≤ (2 + 2 * ρ) * (1 + ‖z‖) := by
    simp only [Prod.norm_def]
    have h1 : max ‖v‖ ‖z‖ ≤ ρ + ‖z‖ := max_le (by linarith) (by linarith [(norm_nonneg v).trans hv])
    have h2 : max ‖t‖ ‖z‖ ≤ ρ + ‖z‖ := max_le (by linarith) (by linarith [(norm_nonneg v).trans hv])
    nlinarith [(norm_nonneg v).trans hv]
  rw [hd] at h
  calc |Q (v, z) - Q (t, z)| ≤ |L| * (1 + ‖(v, z)‖ + ‖(t, z)‖) ^ p * ‖v - t‖ := h
    _ ≤ |L| * ((2 + 2 * ρ) * (1 + ‖z‖)) ^ p * ‖v - t‖ := by gcongr
    _ ≤ |L| * ((2 + 2 * ρ) ^ p * (1 + ‖z‖) ^ (p + 1)) * ‖v - t‖ := by
        rw [mul_pow]
        have h1 : (1 + ‖z‖) ^ p ≤ (1 + ‖z‖) ^ (p + 1) := pow_le_pow_right₀ (by linarith) (Nat.le_succ p)
        have h2 : 0 ≤ (2 + 2 * ρ) ^ p := pow_nonneg (by linarith) p
        exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1 h2)
          (abs_nonneg L)) (norm_nonneg _)
    _ = |L| * (2 + 2 * ρ) ^ p * ‖v - t‖ * (1 + ‖z‖) ^ (p + 1) := by ring

lemma avg_sub_le {n : ℕ} (f g : Fin n → ℝ) {c : ℝ} (w : Fin n → ℝ) (h : ∀ i, |f i - g i| ≤ c * w i) :
    |(∑ i, f i) / n - (∑ i, g i) / n| ≤ c * ((∑ i, w i) / n) := by
  rw [← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast, mul_div_assoc', mul_sum]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => h i))
    (Nat.cast_nonneg n)

/-- A section z ↦ Q(t, z) is pseudo-Lipschitz. -/
lemma PLn.section (hQ : PLn Q L p) (t : E) : PseudoLipschitz (fun z => Q (t, z)) (|L| * (1 + 2 * ‖t‖) ^ p) p :=
  fun z z' => by
    have h := hQ.abs (t, z) (t, z')
    have hd : ‖(t, z) - (t, z')‖ = ‖z - z'‖ := by simp [Prod.norm_def]
    have hb : 1 + ‖(t, z)‖ + ‖(t, z')‖ ≤ (1 + 2 * ‖t‖) * (1 + ‖z‖ + ‖z'‖) := by
      simp only [Prod.norm_def]
      have := norm_nonneg t
      have := norm_nonneg z
      have := norm_nonneg z'
      have h1 : max ‖t‖ ‖z‖ ≤ ‖t‖ + ‖z‖ := max_le (by linarith) (by linarith)
      have h2 : max ‖t‖ ‖z'‖ ≤ ‖t‖ + ‖z'‖ := max_le (by linarith) (by linarith)
      nlinarith
    rw [hd] at h
    calc |Q (t, z) - Q (t, z')| ≤ |L| * (1 + ‖(t, z)‖ + ‖(t, z')‖) ^ p * ‖z - z'‖ := h
      _ ≤ |L| * ((1 + 2 * ‖t‖) * (1 + ‖z‖ + ‖z'‖)) ^ p * ‖z - z'‖ := by gcongr
      _ = |L| * (1 + 2 * ‖t‖) ^ p * (1 + ‖z‖ + ‖z'‖) ^ p * ‖z - z'‖ := by rw [mul_pow]; ring

/-! ### The uniform single-row law of large numbers -/

lemma UnifSmall.of_nonneg {D : ∀ n, Ω n → E → ℝ}
    (h : ∀ ρ ε : ℝ, 0 ≤ ρ → 0 < ε → Vanish μ fun n => {ω | ∃ v, ‖v‖ ≤ ρ ∧ ε ≤ |D n ω v|}) : UnifSmall μ D :=
  fun ρ ε hε => (h (max ρ 0) ε (le_max_right _ _) hε).mono fun _ _ ⟨v, hv, hD⟩ =>
    ⟨v, hv.trans (le_max_left _ _), hD⟩

/-- **Uniform conditional LLN.** For Q pseudo-Lipschitz on (parameter, row), (1/n) Σ_i Q(v, R_i) → ∫ Q(v, Φ) uniformly
    over ‖v‖ ≤ ρ, in probability. -/
theorem unif_lln [ProperSpace E] (hΦ : CoordPL Φ) (hR : LawConv μ R Φ) (hQ : PLn Q L p) :
    UnifSmall μ fun n ω v => (∑ i, Q (v, R n ω i)) / n - ∫ ξ, Q (v, Φ ξ) ∂(stdPi j) := by
  refine UnifSmall.of_nonneg fun ρ ε hρ hε => ?_
  set A := ∫ ξ, (1 + ‖Φ ξ‖) ^ (p + 1) ∂(stdPi j)
  have hA : 0 ≤ A := integral_nonneg fun _ => by positivity
  set c := |L| * (2 + 2 * ρ) ^ p
  have hc : 0 ≤ c := by positivity
  set δ := min 1 (ε / (3 * (c * (A + 1) + 1)))
  have hδ : 0 < δ := lt_min one_pos (by positivity)
  have hcδ : c * δ * (A + 1) ≤ ε / 3 := by
    have h1 : δ ≤ ε / (3 * (c * (A + 1) + 1)) := min_le_right _ _
    have h2 : c * (A + 1) * δ ≤ c * (A + 1) * (ε / (3 * (c * (A + 1) + 1))) :=
      mul_le_mul_of_nonneg_left h1 (by positivity)
    have h3 : c * (A + 1) * (ε / (3 * (c * (A + 1) + 1))) ≤ ε / 3 := by
      rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith [mul_nonneg hc (by linarith : (0 : ℝ) ≤ A + 1)]
    linarith
  have hint : ∀ t, Integrable (fun ξ => Q (t, Φ ξ)) (stdPi j) := fun t =>
    hQ.integrable_kernel hΦ.continuous.aestronglyMeasurable (hΦ.integrable_pow (p + 1)) t
  obtain ⟨T, hTs, hcov⟩ := (isCompact_closedBall (0 : E) ρ).elim_nhds_subcover (fun x => Metric.ball x δ)
    (fun x _ => Metric.ball_mem_nhds x hδ)
  refine ((CvP.vanish_gt (hR.momA p)).union (vanish_biUnion T fun t _ => hR _ _ p (hQ.section t) (ε / 3)
    (by positivity))).mono fun n ω ⟨v, hv, hD⟩ => ?_
  by_contra hnot
  simp only [Set.mem_union, Set.mem_iUnion, Set.mem_setOf_eq, not_or, not_exists, not_le] at hnot
  obtain ⟨hmom, hT⟩ := hnot
  obtain ⟨t, ht, hvt⟩ := Set.mem_iUnion₂.1 (hcov (mem_closedBall_zero_iff.2 hv))
  have htρ : ‖t‖ ≤ ρ := mem_closedBall_zero_iff.1 (hTs t ht)
  have hvt' : ‖v - t‖ ≤ δ := (dist_eq_norm v t ▸ Metric.mem_ball.1 hvt).le
  have havg : |(∑ i, Q (v, R n ω i)) / n - (∑ i, Q (t, R n ω i)) / n| ≤ ε / 3 := by
    refine (avg_sub_le _ _ _ fun i => hQ.lip_param hv htρ (R n ω i)).trans ?_
    have : c * ‖v - t‖ * momA (p + 1) (R n ω) ≤ c * δ * (A + 1) :=
      mul_le_mul (mul_le_mul_of_nonneg_left hvt' hc) hmom.le (momA_nonneg _ _) (by positivity)
    exact (le_of_eq (by rfl)).trans (this.trans hcδ)
  have hlim : |∫ ξ, Q (t, Φ ξ) ∂(stdPi j) - ∫ ξ, Q (v, Φ ξ) ∂(stdPi j)| ≤ ε / 3 := by
    rw [← integral_sub (hint t) (hint v)]
    refine (abs_integral_le_integral_abs).trans ((integral_mono (hint t |>.sub (hint v)).abs
      ((hΦ.integrable_pow (p + 1)).const_mul (c * ‖v - t‖)) fun ξ => ?_).trans ?_)
    · show |Q (t, Φ ξ) - Q (v, Φ ξ)| ≤ _
      rw [abs_sub_comm]
      exact hQ.lip_param hv htρ (Φ ξ)
    · rw [integral_const_mul]
      have : c * ‖v - t‖ * A ≤ c * δ * (A + 1) := by
        gcongr
        linarith
      exact this.trans hcδ
  have := hT t ht
  have htri := abs_sub_le ((∑ i, Q (v, R n ω i)) / n) ((∑ i, Q (t, R n ω i)) / n)
    (∫ ξ, Q (v, Φ ξ) ∂(stdPi j))
  have htri2 := abs_sub_le ((∑ i, Q (t, R n ω i)) / n) (∫ ξ, Q (t, Φ ξ) ∂(stdPi j))
    (∫ ξ, Q (v, Φ ξ) ∂(stdPi j))
  linarith

end TensorEngine.Programs.Outer
