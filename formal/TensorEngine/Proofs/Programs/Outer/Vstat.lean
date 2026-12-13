/- NE⊗OR⊤ programs: the law of large numbers for outer nonlinearities of every order (P73 §2, here by a uniform
   conditional LLN instead of Wasserstein distances).

   Setting: rows R_n : Fin n → ℝ^k on any probability spaces whose pseudo-Lipschitz averages converge in probability
   to those of a limit row Φ(ξ), ξ ~ N(0, I_j), Φ with pseudo-Lipschitz coordinates (`LawConv`). For a
   pseudo-Lipschitz kernel q(v; w₁, …, w_r) the V-statistic n^-r Σ_β q(v; R_β₁, …, R_β_r) (diagonals included)
   converges to `vlim Φ r (q v)` uniformly over bounded parameters v (`unif_vstat`): by induction on r, peeling the
   first summed row; the single-row case is a finite δ-net (`unif_lln`), the rest moment tails. With the outer row
   R_α as parameter the convergence holds in mean square over α (`ms_vstat`). `vlim` is the integral against the
   product of r copies of the row law (`vlim_eq_integral_pi`). -/
import TensorEngine.Proofs.Programs.Outer.Kernel
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PLn PseudoLipschitz)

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

/-- Every pseudo-Lipschitz average of the rows R converges in probability to its expectation under the limit row Φ:
    the second half of `GenX.Good`, under any laws μ. -/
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
lemma _root_.TensorEngine.Limits.PLn.lip_param (hQ : PLn Q L p) {ρ : ℝ} {v t : E} (hv : ‖v‖ ≤ ρ) (ht : ‖t‖ ≤ ρ) (z : Fin k → ℝ) :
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

lemma avg_sub_le_mul {n : ℕ} (f g : Fin n → ℝ) {c : ℝ} (w : Fin n → ℝ) (h : ∀ i, |f i - g i| ≤ c * w i) :
    |(∑ i, f i) / n - (∑ i, g i) / n| ≤ c * ((∑ i, w i) / n) := by
  rw [← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast, mul_div_assoc', mul_sum]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => h i))
    (Nat.cast_nonneg n)

/-- A section z ↦ Q(t, z) is pseudo-Lipschitz. -/
lemma _root_.TensorEngine.Limits.PLn.section (hQ : PLn Q L p) (t : E) : PseudoLipschitz (fun z => Q (t, z)) (|L| * (1 + 2 * ‖t‖) ^ p) p :=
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
      _ = |L| * (1 + 2 * ‖t‖) ^ p * (1 + ‖z‖ + ‖z'‖) ^ p * ‖z - z'‖ := by
          rw [mul_pow]
          ring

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
    refine (avg_sub_le_mul _ _ _ fun i => hQ.lip_param hv htρ (R n ω i)).trans ?_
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

/-! ### V-statistics -/

/-- The V-statistic n^-r Σ_(β ∈ [n]^r) q(R_β₁, …, R_β_r), diagonals included. -/
def vstat {n r : ℕ} (q : (Fin r → Fin k → ℝ) → ℝ) (Rs : Fin n → Fin k → ℝ) : ℝ :=
  (∑ β : Fin r → Fin n, q fun l => Rs (β l)) / (n : ℝ) ^ r

lemma vstat_zero {n : ℕ} (q : (Fin 0 → Fin k → ℝ) → ℝ) (Rs : Fin n → Fin k → ℝ) : vstat q Rs = q Fin.elim0 := by
  unfold vstat
  rw [Fintype.sum_unique, pow_zero, div_one]
  congr 1
  funext l
  exact l.elim0

/-- Peel the first summed row. -/
lemma vstat_succ {n r : ℕ} (q : (Fin (r + 1) → Fin k → ℝ) → ℝ) (Rs : Fin n → Fin k → ℝ) :
    vstat q Rs = (∑ γ, vstat (fun w => q (Fin.cons (Rs γ) w)) Rs) / n := by
  unfold vstat
  rw [← Finset.sum_div, div_div, ← pow_succ, ← (Fin.consEquiv fun _ => Fin n).sum_comp, Fintype.sum_prod_type]
  congr 1
  refine sum_congr rfl fun γ _ => sum_congr rfl fun β _ => ?_
  congr 1
  funext l
  exact Fin.cases rfl (fun _ => rfl) l

/-- A V-statistic of a kernel dominated by a product is dominated by the power of the average. -/
lemma vstat_abs_le {n r : ℕ} {q : (Fin r → Fin k → ℝ) → ℝ} {C : ℝ} {g : (Fin k → ℝ) → ℝ}
    (hq : ∀ w, |q w| ≤ C * ∏ l, g (w l)) (Rs : Fin n → Fin k → ℝ) :
    |vstat q Rs| ≤ C * ((∑ i, g (Rs i)) / n) ^ r := by
  unfold vstat
  rw [abs_div, abs_of_nonneg (a := (n : ℝ) ^ r) (by positivity), div_pow, mul_div_assoc']
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  rw [← Fin.prod_const r (∑ i, g (Rs i)), Fintype.prod_sum, mul_sum]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun β _ => hq _)

lemma one_add_norm_prod_le {X : Type*} [SeminormedAddCommGroup X] (a : E) (b : X) :
    1 + ‖(a, b)‖ ≤ (1 + ‖a‖) * (1 + ‖b‖) := by
  rw [Prod.norm_def]
  have := norm_nonneg a
  have := norm_nonneg b
  have : max ‖a‖ ‖b‖ ≤ ‖a‖ + ‖b‖ := max_le (by linarith) (by linarith)
  nlinarith

lemma one_add_norm_pi_le {X : Type*} [SeminormedAddCommGroup X] {r : ℕ} (w : Fin r → X) :
    1 + ‖w‖ ≤ ∏ l, (1 + ‖w l‖) := by
  have hP : 1 ≤ ∏ l, (1 + ‖w l‖) := one_le_prod₀ fun l _ => by linarith [norm_nonneg (w l)]
  suffices ‖w‖ ≤ ∏ l, (1 + ‖w l‖) - 1 by linarith
  refine (pi_norm_le_iff_of_nonneg (by linarith)).2 fun l => ?_
  rw [← mul_prod_erase _ _ (mem_univ l)]
  have h1 : 1 ≤ ∏ i ∈ univ.erase l, (1 + ‖w i‖) := one_le_prod₀ fun i _ => by linarith [norm_nonneg (w i)]
  nlinarith [norm_nonneg (w l)]

/-- Growth of a kernel, split into the parameter and the summed rows. -/
lemma _root_.TensorEngine.Limits.PLn.growth_split {r : ℕ} {q : E × (Fin r → Fin k → ℝ) → ℝ} (hq : PLn q L p) (v : E)
    (w : Fin r → Fin k → ℝ) :
    |q (v, w)| ≤ (|q 0| + |L|) * (1 + ‖v‖) ^ (p + 1) * ∏ l, (1 + ‖w l‖) ^ (p + 1) := by
  refine (hq.growth _).trans ?_
  rw [mul_assoc, prod_pow, ← mul_pow]
  gcongr
  exact (one_add_norm_prod_le v w).trans (mul_le_mul_of_nonneg_left (one_add_norm_pi_le w) (by positivity))

/-- `vlim` integrates against r iid copies of the row law: ∫ q d((Φ_* N(0, I_j))^⊗r). -/
theorem vlim_eq_integral_pi (hΦ : CoordPL Φ) : ∀ (r : ℕ) {E : Type*} [SeminormedAddCommGroup E]
    {q : E × (Fin r → Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}, PLn q L p → ∀ v,
      vlim Φ r (fun w => q (v, w)) = ∫ w, q (v, w) ∂Measure.pi fun _ => (stdPi j).map Φ
  | 0, E, _, q, L, p, _, v => by
      rw [Measure.pi_of_empty _ Fin.elim0, integral_dirac]
      rfl
  | r + 1, E, _, q, L, p, hq, v => by
      have hq' := hq.comp_hom (consHom E (Fin k → ℝ) r) norm_consHom
      have hΦm : Measurable Φ := hΦ.continuous.measurable
      set ν := (stdPi j).map Φ
      obtain ⟨L', hF⟩ := vlim_pl hΦ r hq'
      have hG : Continuous fun y => vlim Φ r (fun w => q (consHom E (Fin k → ℝ) r ((v, y), w))) :=
        hF.continuous.comp (continuous_const.prodMk continuous_id)
      have e := (measurePreserving_piFinSuccAbove (fun _ : Fin (r + 1) => ν) 0).symm
      have he (z : (Fin k → ℝ) × (Fin r → Fin k → ℝ)) :
          (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (r + 1) => Fin k → ℝ) 0).symm z = Fin.cons z.1 z.2 := by
        simp only [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Equiv.coe_fn_mk,
          Fin.insertNth_zero']
      have hgrow : Integrable (fun w : Fin (r + 1) → Fin k → ℝ => q (v, w)) (Measure.pi fun _ => ν) := by
        have hν : Integrable (fun y : Fin k → ℝ => (1 + ‖y‖) ^ (p + 1)) ν :=
          (integrable_map_measure (by fun_prop) hΦm.aemeasurable).2 (hΦ.integrable_pow (p + 1))
        refine ((Integrable.fintype_prod (f := fun _ y => (1 + ‖y‖) ^ (p + 1)) fun _ => hν).const_mul
          ((|q 0| + |L|) * (1 + ‖v‖) ^ (p + 1))).mono'
          (hq.continuous.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => ?_)
        rw [Real.norm_eq_abs]
        exact hq.growth_split v w
      have hprod : Integrable (fun z : (Fin k → ℝ) × (Fin r → Fin k → ℝ) => q (v, Fin.cons z.1 z.2))
          (ν.prod (Measure.pi fun _ => ν)) := by
        have := (e.integrable_comp_emb (MeasurableEquiv.measurableEmbedding _)).2 hgrow
        simpa only [Function.comp_def, he] using this
      calc vlim Φ (r + 1) (fun w => q (v, w))
          = ∫ ξ, vlim Φ r (fun w => q (consHom E (Fin k → ℝ) r ((v, Φ ξ), w))) ∂stdPi j := rfl
        _ = ∫ y, vlim Φ r (fun w => q (consHom E (Fin k → ℝ) r ((v, y), w))) ∂ν :=
          (integral_map hΦm.aemeasurable hG.aestronglyMeasurable).symm
        _ = ∫ y, ∫ w, q (v, Fin.cons y w) ∂Measure.pi (fun _ => ν) ∂ν :=
          integral_congr_ae (Filter.Eventually.of_forall fun y => vlim_eq_integral_pi hΦ r hq' (v, y))
        _ = ∫ z, q (v, Fin.cons z.1 z.2) ∂ν.prod (Measure.pi fun _ => ν) := (integral_prod _ hprod).symm
        _ = ∫ w, q (v, w) ∂Measure.pi fun _ => ν := by
          rw [← e.integral_comp' (fun w => q (v, w))]
          simp only [he]

/-- Outside the ball ‖z‖ ≤ ρ the weight (1 + ‖z‖)^(p+1) is at most (1 + ‖z‖)^(p+2) / (1 + ρ). -/
lemma tail_weight {ρ : ℝ} (hρ : 0 ≤ ρ) {z : Fin k → ℝ} (hz : ρ < ‖z‖) (p : ℕ) :
    (1 + ‖z‖) ^ (p + 1) ≤ (1 + ‖z‖) ^ (p + 2) / (1 + ρ) := by
  rw [le_div_iff₀ (by linarith), pow_succ _ (p + 1)]
  exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)

lemma avg_const_le {n : ℕ} {c : ℝ} (hc : 0 ≤ c) : (∑ _i : Fin n, c) / n ≤ c := by
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rcases Nat.eq_zero_or_pos n with h | h
  · simp [h, hc]
  · rw [mul_div_cancel_left₀ c (by positivity : (n : ℝ) ≠ 0)]

/-- **Uniform LLN for V-statistics of every order.** For q pseudo-Lipschitz on (parameter, r summed rows),
    n^-r Σ_β q(v; R_β) → `vlim Φ r (q v)` uniformly over ‖v‖ ≤ ρ, in probability. -/
theorem unif_vstat (hΦ : CoordPL Φ) (hR : LawConv μ R Φ) : ∀ (r : ℕ) {E : Type*} [SeminormedAddCommGroup E]
    [ProperSpace E] {q : E × (Fin r → Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}, PLn q L p →
      UnifSmall μ fun n ω v => vstat (fun w => q (v, w)) (R n ω) - vlim Φ r (fun w => q (v, w))
  | 0, E, _, _, q, L, p, _ => fun ρ ε hε => by
      have h : ∀ n, {ω | ∃ v : E, ‖v‖ ≤ ρ ∧ ε ≤ |vstat (fun w => q (v, w)) (R n ω) - vlim Φ 0 (fun w => q (v, w))|}
          = ∅ := fun n => Set.eq_empty_of_forall_notMem fun ω ⟨v, _, hv⟩ => by
        rw [vstat_zero, vlim, sub_self, abs_zero] at hv
        linarith
      simp only [Vanish, h, measure_empty]
      exact tendsto_const_nhds
  | r + 1, E, _, _, q, L, p, hq => by
      have hq' := hq.comp_hom (consHom E (Fin k → ℝ) r) norm_consHom
      have ih := unif_vstat hΦ hR r hq'
      obtain ⟨LQ, hQ⟩ := vlim_pl hΦ r hq'
      have hl := unif_lln hΦ hR hQ
      refine UnifSmall.of_nonneg fun ρ ε hρ hε => ?_
      set q' := fun x : (E × (Fin k → ℝ)) × (Fin r → Fin k → ℝ) => q (consHom E (Fin k → ℝ) r x)
      set Q := fun x : E × (Fin k → ℝ) => vlim Φ r (fun w => q' (x, w))
      set A := ∫ ξ, (1 + ‖Φ ξ‖) ^ (p + 1) ∂(stdPi j)
      set B := ∫ ξ, (1 + ‖Φ ξ‖) ^ (p + 1 + 1) ∂(stdPi j)
      have hB : 0 ≤ B := integral_nonneg fun _ => by positivity
      set C1 := |q' 0| + |(|L|)|
      set CQ := |Q 0| + |LQ|
      set K0 := (1 + ρ) ^ (p + 1) * (C1 * (A + 1) ^ r + CQ)
      have hK0 : 0 ≤ K0 := by
        have : 0 ≤ A := integral_nonneg fun _ => by positivity
        positivity
      set ρ' := max ρ (3 * K0 * (B + 1) / ε)
      have hρ' : 0 ≤ ρ' := hρ.trans (le_max_left _ _)
      have htail : K0 * (B + 1) / (1 + ρ') ≤ ε / 3 := by
        rw [div_le_div_iff₀ (by linarith) (by norm_num)]
        have h1 : 3 * K0 * (B + 1) / ε ≤ ρ' := le_max_right _ _
        rw [div_le_iff₀ hε] at h1
        nlinarith [mul_nonneg hK0 (by linarith : (0 : ℝ) ≤ B + 1)]
      refine (((ih ρ' (ε / 3) (by positivity)).union (hl ρ (ε / 3) (by positivity))).union
        ((CvP.vanish_gt (hR.momA p)).union (CvP.vanish_gt (hR.momA (p + 1))))).mono fun n ω ⟨v, hv, hD⟩ => ?_
      by_contra hnot
      simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_exists, not_and, not_le] at hnot
      obtain ⟨⟨hI, hL⟩, hm1, hm2⟩ := hnot
      have hM : 0 ≤ momA (p + 1) (R n ω) := momA_nonneg _ _
      -- one summed row peeled: the remaining V-statistic against its integrated kernel, per row γ
      have hrow : ∀ γ, |vstat (fun w => q' ((v, R n ω γ), w)) (R n ω) - Q (v, R n ω γ)|
          ≤ ε / 3 + K0 * ((1 + ‖R n ω γ‖) ^ (p + 1 + 1) / (1 + ρ')) := fun γ => by
        by_cases hγ : ‖R n ω γ‖ ≤ ρ'
        · have hn : ‖(v, R n ω γ)‖ ≤ ρ' := by
            rw [Prod.norm_def]
            exact max_le (hv.trans (le_max_left _ _)) hγ
          have := hI (v, R n ω γ) hn
          have : 0 ≤ K0 * ((1 + ‖R n ω γ‖) ^ (p + 1 + 1) / (1 + ρ')) := by positivity
          linarith
        · have hvz : (1 + ‖(v, R n ω γ)‖) ^ (p + 1) ≤ (1 + ρ) ^ (p + 1) * (1 + ‖R n ω γ‖) ^ (p + 1) := by
            rw [← mul_pow]
            gcongr
            exact (one_add_norm_prod_le v _).trans (by gcongr)
          have h1 : |vstat (fun w => q' ((v, R n ω γ), w)) (R n ω)|
              ≤ C1 * (1 + ‖(v, R n ω γ)‖) ^ (p + 1) * momA (p + 1) (R n ω) ^ r :=
            vstat_abs_le (g := fun z => (1 + ‖z‖) ^ (p + 1))
              (fun w => hq'.growth_split (v, R n ω γ) w) (R n ω)
          have h2 : |Q (v, R n ω γ)| ≤ CQ * (1 + ‖(v, R n ω γ)‖) ^ (p + 1) := hQ.growth _
          have h3 : momA (p + 1) (R n ω) ^ r ≤ (A + 1) ^ r := pow_le_pow_left₀ hM hm1.le r
          have hw := tail_weight hρ' (not_le.1 hγ) p
          have : |vstat (fun w => q' ((v, R n ω γ), w)) (R n ω) - Q (v, R n ω γ)|
              ≤ K0 * (1 + ‖R n ω γ‖) ^ (p + 1) := by
            refine (abs_sub _ _).trans ((add_le_add h1 h2).trans ?_)
            have hC1 : 0 ≤ C1 := by positivity
            have hCQ : 0 ≤ CQ := by positivity
            calc C1 * (1 + ‖(v, R n ω γ)‖) ^ (p + 1) * momA (p + 1) (R n ω) ^ r
                  + CQ * (1 + ‖(v, R n ω γ)‖) ^ (p + 1)
                ≤ C1 * ((1 + ρ) ^ (p + 1) * (1 + ‖R n ω γ‖) ^ (p + 1)) * (A + 1) ^ r
                  + CQ * ((1 + ρ) ^ (p + 1) * (1 + ‖R n ω γ‖) ^ (p + 1)) := by gcongr
              _ = K0 * (1 + ‖R n ω γ‖) ^ (p + 1) := by ring
          have : K0 * (1 + ‖R n ω γ‖) ^ (p + 1) ≤ K0 * ((1 + ‖R n ω γ‖) ^ (p + 1 + 1) / (1 + ρ')) :=
            mul_le_mul_of_nonneg_left hw hK0
          linarith
      have hsplit : vstat (fun w => q (v, w)) (R n ω) - vlim Φ (r + 1) (fun w => q (v, w))
          = (∑ γ, (vstat (fun w => q' ((v, R n ω γ), w)) (R n ω) - Q (v, R n ω γ))) / n
            + ((∑ γ, Q (v, R n ω γ)) / n - ∫ ξ, Q (v, Φ ξ) ∂(stdPi j)) := by
        rw [vstat_succ, sum_sub_distrib, sub_div]
        simp only [vlim, q', Q, consHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk]
        ring
      have hfirst : |(∑ γ, (vstat (fun w => q' ((v, R n ω γ), w)) (R n ω) - Q (v, R n ω γ))) / n|
          ≤ ε / 3 + ε / 3 := by
        rw [abs_div, Nat.abs_cast]
        refine (div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun γ _ => hrow γ))
          (Nat.cast_nonneg n)).trans ?_
        rw [sum_add_distrib, add_div]
        have hc := avg_const_le (n := n) (by positivity : (0 : ℝ) ≤ ε / 3)
        have : (∑ γ, K0 * ((1 + ‖R n ω γ‖) ^ (p + 1 + 1) / (1 + ρ'))) / n
            = K0 * momA (p + 1 + 1) (R n ω) / (1 + ρ') := by
          rw [← mul_sum, ← sum_div, momA]
          ring
        rw [this]
        have : K0 * momA (p + 1 + 1) (R n ω) / (1 + ρ') ≤ K0 * (B + 1) / (1 + ρ') := by
          gcongr
        linarith
      have := hL v hv
      rw [hsplit] at hD
      linarith [abs_add_le ((∑ γ, (vstat (fun w => q' ((v, R n ω γ), w)) (R n ω) - Q (v, R n ω γ))) / n)
        ((∑ γ, Q (v, R n ω γ)) / n - ∫ ξ, Q (v, Φ ξ) ∂(stdPi j))]

/-- **Outer LLN in mean square.** With the outer row as parameter, n^-r Σ_β q(R_α; R_β) − vlim Φ r (q(R_α, ·)) → 0 in
    mean square over α, in probability. -/
theorem ms_vstat (hΦ : CoordPL Φ) (hR : LawConv μ R Φ) {r : ℕ} {q : (Fin k → ℝ) × (Fin r → Fin k → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hq : PLn q L p) (ε : ℝ) (hε : 0 < ε) :
    Vanish μ fun n => {ω | ε ≤ Stab.ms fun α => vstat (fun w => q (R n ω α, w)) (R n ω)
      - vlim Φ r (fun w => q (R n ω α, w))} := by
  obtain ⟨LQ, hQ⟩ := vlim_pl hΦ r hq
  set F := fun u : Fin k → ℝ => vlim Φ r (fun w => q (u, w))
  set A := ∫ ξ, (1 + ‖Φ ξ‖) ^ (p + 1) ∂(stdPi j)
  have hA : 0 ≤ A := integral_nonneg fun _ => by positivity
  set B := ∫ ξ, (1 + ‖Φ ξ‖) ^ (2 * p + 2 + 1) ∂(stdPi j)
  have hB : 0 ≤ B := integral_nonneg fun _ => by positivity
  set K1 := (|q 0| + |L|) * (A + 1) ^ r + (|F 0| + |LQ|)
  have hK1 : 0 ≤ K1 := by positivity
  set ε0 := min 1 (ε / 2)
  have hε0 : 0 < ε0 := lt_min one_pos (by positivity)
  set ρ := 2 * K1 ^ 2 * (B + 1) / ε
  have hρ : 0 ≤ ρ := by positivity
  have htail : K1 ^ 2 * (B + 1) / (1 + ρ) < ε / 2 := by
    rw [div_lt_div_iff₀ (by linarith) (by norm_num)]
    have : ε * ρ = 2 * K1 ^ 2 * (B + 1) := by
      simp only [ρ]
      field_simp
    nlinarith
  refine ((unif_vstat hΦ hR r hq ρ ε0 hε0).union ((CvP.vanish_gt (hR.momA p)).union
    (CvP.vanish_gt (hR.momA (2 * p + 2))))).mono fun n ω hω => ?_
  by_contra hnot
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_exists, not_and, not_le] at hnot
  obtain ⟨hI, hm1, hm2⟩ := hnot
  have hM : 0 ≤ momA (p + 1) (R n ω) := momA_nonneg _ _
  have hα : ∀ α, (vstat (fun w => q (R n ω α, w)) (R n ω) - F (R n ω α)) ^ 2
      ≤ ε0 + K1 ^ 2 * ((1 + ‖R n ω α‖) ^ (2 * p + 2 + 1) / (1 + ρ)) := fun α => by
    have hw : 0 ≤ K1 ^ 2 * ((1 + ‖R n ω α‖) ^ (2 * p + 2 + 1) / (1 + ρ)) := by positivity
    by_cases hin : ‖R n ω α‖ ≤ ρ
    · have h := hI (R n ω α) hin
      have h0 : (vstat (fun w => q (R n ω α, w)) (R n ω) - F (R n ω α)) ^ 2 ≤ ε0 := by
        rw [← sq_abs]
        have h1 : ε0 ≤ 1 := min_le_left _ _
        nlinarith [abs_nonneg (vstat (fun w => q (R n ω α, w)) (R n ω) - F (R n ω α))]
      linarith
    · have h1 : |vstat (fun w => q (R n ω α, w)) (R n ω)|
          ≤ (|q 0| + |L|) * (1 + ‖R n ω α‖) ^ (p + 1) * momA (p + 1) (R n ω) ^ r :=
        vstat_abs_le (g := fun z => (1 + ‖z‖) ^ (p + 1))
          (fun w => hq.growth_split (R n ω α) w) (R n ω)
      have h2 : |F (R n ω α)| ≤ (|F 0| + |LQ|) * (1 + ‖R n ω α‖) ^ (p + 1) := hQ.growth _
      have h3 : momA (p + 1) (R n ω) ^ r ≤ (A + 1) ^ r := pow_le_pow_left₀ hM hm1.le r
      have hb : |vstat (fun w => q (R n ω α, w)) (R n ω) - F (R n ω α)| ≤ K1 * (1 + ‖R n ω α‖) ^ (p + 1) := by
        refine (abs_sub _ _).trans ((add_le_add h1 h2).trans ?_)
        have : (|q 0| + |L|) * (1 + ‖R n ω α‖) ^ (p + 1) * momA (p + 1) (R n ω) ^ r
            ≤ (|q 0| + |L|) * (1 + ‖R n ω α‖) ^ (p + 1) * (A + 1) ^ r := by gcongr
        linarith
      have hsq : (vstat (fun w => q (R n ω α, w)) (R n ω) - F (R n ω α)) ^ 2
          ≤ K1 ^ 2 * (1 + ‖R n ω α‖) ^ (2 * p + 2) := by
        rw [← sq_abs, show 2 * p + 2 = (p + 1) * 2 by ring, pow_mul, ← mul_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) hb 2
      have hw' := tail_weight hρ (not_le.1 hin) (2 * p + 1)
      have : K1 ^ 2 * (1 + ‖R n ω α‖) ^ (2 * p + 2) ≤ K1 ^ 2 * ((1 + ‖R n ω α‖) ^ (2 * p + 2 + 1) / (1 + ρ)) :=
        mul_le_mul_of_nonneg_left hw' (by positivity)
      have : 0 ≤ ε0 := hε0.le
      linarith
  have hms : Stab.ms (fun α => vstat (fun w => q (R n ω α, w)) (R n ω) - F (R n ω α)) < ε := by
    unfold Stab.ms
    refine (div_le_div_of_nonneg_right (sum_le_sum fun α _ => hα α) (Nat.cast_nonneg n)).trans_lt ?_
    rw [sum_add_distrib, add_div]
    have hc := avg_const_le (n := n) hε0.le
    have : (∑ α, K1 ^ 2 * ((1 + ‖R n ω α‖) ^ (2 * p + 2 + 1) / (1 + ρ))) / n
        = K1 ^ 2 * momA (2 * p + 2 + 1) (R n ω) / (1 + ρ) := by
      rw [← mul_sum, ← sum_div, momA]
      ring
    rw [this]
    have : K1 ^ 2 * momA (2 * p + 2 + 1) (R n ω) / (1 + ρ) ≤ K1 ^ 2 * (B + 1) / (1 + ρ) := by
      gcongr
    have : ε0 ≤ ε / 2 := min_le_right _ _
    linarith
  exact absurd hω (not_le.2 hms)

end TensorEngine.Programs.Outer
