/- Open-ball oscillation and `LocReg.comp_cont` (P447 Lemmas 1.1, 1.2): a Borel, polynomially bounded map that is
   continuous at the base row for a.e. row preserves local regularity. The envelope is the oscillation of g on an
   open ball whose radius is built from the envelopes of the arguments; the oscillation is jointly Borel in
   (centre, radius) because S(x, ρ) = sup g(B(x, ρ)) is lower semicontinuous on ρ > 0. This replaces `LocReg.eval`'s
   induction on piecewise syntax. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- Oscillation of g on the open ball B(x, ρ): sup g + sup (−g) there (0 when ρ ≤ 0). -/
def osc {r : ℕ} (g : (Fin r → ℝ) → ℝ) (x : Fin r → ℝ) (ρ : ℝ) : ℝ :=
  sSup (g '' Metric.ball x ρ) + sSup ((fun y => -g y) '' Metric.ball x ρ)

section Osc

variable {r : ℕ} {g : (Fin r → ℝ) → ℝ} {C : ℝ} {p : ℕ}

private def supBall (g : (Fin r → ℝ) → ℝ) (x : Fin r → ℝ) (ρ : ℝ) : ℝ :=
  sSup (g '' Metric.ball x ρ)

private lemma nonneg_of_polyBdd (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) : 0 ≤ C := by
  have h0 := hg 0
  simp only [norm_zero, add_zero, one_pow, mul_one] at h0
  exact (abs_nonneg (g 0)).trans h0

private lemma supBall_bound (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) (x : Fin r → ℝ) (ρ : ℝ) :
    ∀ v ∈ g '' Metric.ball x ρ, v ≤ C * (1 + ‖x‖ + ρ) ^ p := by
  rintro _ ⟨y, hy, rfl⟩
  have hdist : ‖y - x‖ < ρ := by simpa [Metric.mem_ball, dist_eq_norm] using hy
  have hny : ‖y‖ ≤ ‖y - x‖ + ‖x‖ := by
    simpa [sub_add_cancel] using norm_add_le (y - x) x
  have h1 : 1 + ‖y‖ ≤ 1 + ‖x‖ + ρ := by linarith
  have hC : 0 ≤ C := nonneg_of_polyBdd hg
  calc g y ≤ |g y| := le_abs_self (g y)
    _ ≤ C * (1 + ‖y‖) ^ p := hg y
    _ ≤ C * (1 + ‖x‖ + ρ) ^ p :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith [norm_nonneg y]) h1 p) hC

private lemma bddAbove_image_ball (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) (x : Fin r → ℝ) (ρ : ℝ) :
    BddAbove (g '' Metric.ball x ρ) :=
  ⟨C * (1 + ‖x‖ + ρ) ^ p, supBall_bound hg x ρ⟩

private lemma supBall_of_nonpos (g : (Fin r → ℝ) → ℝ) (x : Fin r → ℝ) {ρ : ℝ} (hρ : ρ ≤ 0) :
    supBall g x ρ = 0 := by
  have hemp : Metric.ball x ρ = ∅ :=
    Set.eq_empty_of_forall_notMem fun y hy => not_lt.2 (hρ.trans dist_nonneg) (Metric.mem_ball.1 hy)
  rw [supBall, hemp, Set.image_empty, Real.sSup_empty]

private lemma le_supBall (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) {x y : Fin r → ℝ} {ρ : ℝ}
    (hy : dist y x < ρ) : g y ≤ supBall g x ρ :=
  le_csSup (bddAbove_image_ball hg x ρ) ⟨y, Metric.mem_ball.2 hy, rfl⟩

private lemma supBall_le {x : Fin r → ℝ} {ρ B : ℝ} (hρ : 0 < ρ)
    (hb : ∀ y ∈ Metric.ball x ρ, g y ≤ B) : supBall g x ρ ≤ B :=
  csSup_le ⟨g x, x, Metric.mem_ball_self hρ, rfl⟩ fun _ ⟨y, hy, hv⟩ => hv ▸ hb y hy

private lemma isOpen_supBall_gt (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) (t : ℝ) :
    IsOpen {z : (Fin r → ℝ) × ℝ | 0 < z.2 ∧ t < supBall g z.1 z.2} := by
  rw [Metric.isOpen_iff]
  rintro ⟨x₀, ρ₀⟩ ⟨hρ₀, hgt₀⟩
  have hne : (g '' Metric.ball x₀ ρ₀).Nonempty := ⟨g x₀, x₀, Metric.mem_ball_self hρ₀, rfl⟩
  have hex : ∃ y₀ ∈ Metric.ball x₀ ρ₀, t < g y₀ := by
    by_contra h
    have hle : supBall g x₀ ρ₀ ≤ t :=
      csSup_le hne fun _ ⟨y, hy, hv⟩ => le_of_not_gt fun hgt => h ⟨y, hy, hgt.trans_eq hv.symm⟩
    exact not_le_of_gt hgt₀ hle
  obtain ⟨y₀, hy₀, hgy₀⟩ := hex
  have hdy₀ : dist y₀ x₀ < ρ₀ := Metric.mem_ball.1 hy₀
  set η : ℝ := (ρ₀ - dist y₀ x₀) / 2 with hη_def
  have hη : 0 < η := by linarith
  refine ⟨η, hη, ?_⟩
  rintro ⟨x, ρ⟩ hz
  have hdz : dist (x, ρ) (x₀, ρ₀) < η := Metric.mem_ball.1 hz
  rw [Prod.dist_eq, max_lt_iff] at hdz
  dsimp only at hdz
  obtain ⟨hdx, hdρ⟩ := hdz
  rw [Real.dist_eq] at hdρ
  have hρlo : ρ₀ - η < ρ := by linarith [(abs_lt.1 hdρ).1]
  have htri : dist y₀ x ≤ dist y₀ x₀ + dist x₀ x := dist_triangle y₀ x₀ x
  rw [dist_comm x₀ x] at htri
  have hyz : dist y₀ x < ρ := by linarith
  exact ⟨dist_nonneg.trans_lt hyz, hgy₀.trans_le (le_supBall hg hyz)⟩

private lemma measurable_supBall (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) :
    Measurable fun z : (Fin r → ℝ) × ℝ => supBall g z.1 z.2 := by
  refine measurable_of_Iic fun t => ?_
  have hgt : MeasurableSet {z : (Fin r → ℝ) × ℝ | t < supBall g z.1 z.2} := by
    have hU : MeasurableSet {z : (Fin r → ℝ) × ℝ | 0 < z.2 ∧ t < supBall g z.1 z.2} :=
      (isOpen_supBall_gt hg t).measurableSet
    by_cases ht : t < 0
    · have heq : {z : (Fin r → ℝ) × ℝ | t < supBall g z.1 z.2} =
          {z : (Fin r → ℝ) × ℝ | 0 < z.2 ∧ t < supBall g z.1 z.2} ∪
            {z : (Fin r → ℝ) × ℝ | z.2 ≤ 0} := by
        ext z
        simp only [Set.mem_ofPred_eq, Set.mem_union]
        constructor
        · intro hz
          rcases lt_or_ge 0 z.2 with hpos | hnonpos
          · exact Or.inl ⟨hpos, hz⟩
          · exact Or.inr hnonpos
        · rintro (⟨_, hz⟩ | hnonpos)
          · exact hz
          · rw [supBall_of_nonpos g z.1 hnonpos]
            exact ht
      rw [heq]
      exact hU.union (measurableSet_le measurable_snd measurable_const)
    · have heq : {z : (Fin r → ℝ) × ℝ | t < supBall g z.1 z.2} =
          {z : (Fin r → ℝ) × ℝ | 0 < z.2 ∧ t < supBall g z.1 z.2} := by
        ext z
        simp only [Set.mem_ofPred_eq]
        constructor
        · intro hz
          refine ⟨lt_of_not_ge fun hnonpos => ?_, hz⟩
          rw [supBall_of_nonpos g z.1 hnonpos] at hz
          exact ht hz
        · exact fun h => h.2
      rw [heq]
      exact hU
  have hcompl : (fun z : (Fin r → ℝ) × ℝ => supBall g z.1 z.2) ⁻¹' Set.Iic t =
      {z : (Fin r → ℝ) × ℝ | t < supBall g z.1 z.2}ᶜ := by
    ext z
    simp only [Set.mem_preimage, Set.mem_Iic, Set.mem_compl_iff, Set.mem_ofPred_eq, not_lt]
  rw [hcompl]
  exact hgt.compl

/-- The oscillation is jointly Borel in (centre, radius); g need not be measurable. -/
lemma measurable_osc (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) :
    Measurable fun z : (Fin r → ℝ) × ℝ => osc g z.1 z.2 :=
  (measurable_supBall hg).add
    (measurable_supBall (g := fun y => -g y) fun y => by simpa [abs_neg] using hg y)

lemma abs_sub_le_osc (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) {x y : Fin r → ℝ} {ρ : ℝ}
    (hy : dist y x < ρ) : |g y - g x| ≤ osc g x ρ := by
  have hρ : 0 < ρ := dist_nonneg.trans_lt hy
  have hx : dist x x < ρ := by
    rw [dist_self]
    exact hρ
  have hgneg : ∀ z, |-g z| ≤ C * (1 + ‖z‖) ^ p := fun z => by simpa [abs_neg] using hg z
  have hgy : g y ≤ supBall g x ρ := le_supBall hg hy
  have hgx : g x ≤ supBall g x ρ := le_supBall hg hx
  have hngy : -g y ≤ supBall (fun z => -g z) x ρ := le_supBall hgneg hy
  have hngx : -g x ≤ supBall (fun z => -g z) x ρ := le_supBall hgneg hx
  rw [abs_le]
  change -(supBall g x ρ + supBall (fun z => -g z) x ρ) ≤ g y - g x ∧
    g y - g x ≤ supBall g x ρ + supBall (fun z => -g z) x ρ
  constructor <;> linarith

lemma osc_nonneg (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) (x : Fin r → ℝ) (ρ : ℝ) :
    0 ≤ osc g x ρ := by
  rcases lt_or_ge 0 ρ with hρ | hρ
  · have hx : dist x x < ρ := by
      rw [dist_self]
      exact hρ
    have h1 : g x ≤ supBall g x ρ := le_supBall hg hx
    have h2 : -g x ≤ supBall (fun y => -g y) x ρ :=
      le_supBall (g := fun y => -g y) (fun y => by simpa [abs_neg] using hg y) hx
    change 0 ≤ supBall g x ρ + supBall (fun y => -g y) x ρ
    linarith
  · change 0 ≤ supBall g x ρ + supBall (fun y => -g y) x ρ
    rw [supBall_of_nonpos g x hρ, supBall_of_nonpos (fun y => -g y) x hρ, add_zero]

lemma osc_le (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) (x : Fin r → ℝ) {ρ : ℝ} (hρ : 0 < ρ) :
    osc g x ρ ≤ 2 * C * (1 + ‖x‖ + ρ) ^ p := by
  have h1 : supBall g x ρ ≤ C * (1 + ‖x‖ + ρ) ^ p :=
    supBall_le hρ fun y hy => supBall_bound hg x ρ (g y) ⟨y, hy, rfl⟩
  have h2 : supBall (fun y => -g y) x ρ ≤ C * (1 + ‖x‖ + ρ) ^ p :=
    supBall_le hρ fun y hy =>
      supBall_bound (g := fun z => -g z) (fun z => by simpa [abs_neg] using hg z)
        x ρ (-g y) ⟨y, hy, rfl⟩
  change supBall g x ρ + supBall (fun y => -g y) x ρ ≤ 2 * C * (1 + ‖x‖ + ρ) ^ p
  calc supBall g x ρ + supBall (fun y => -g y) x ρ
      ≤ C * (1 + ‖x‖ + ρ) ^ p + C * (1 + ‖x‖ + ρ) ^ p := add_le_add h1 h2
    _ = 2 * C * (1 + ‖x‖ + ρ) ^ p := by ring

/-- At a continuity point the oscillation vanishes as the radius does. -/
lemma tendsto_osc (hg : ∀ y, |g y| ≤ C * (1 + ‖y‖) ^ p) {x : Fin r → ℝ} (hx : ContinuousAt g x)
    {ρ : ℕ → ℝ} (hρ0 : ∀ j, 0 < ρ j) (hρ : Tendsto ρ atTop (𝓝 0)) :
    Tendsto (fun j => osc g x (ρ j)) atTop (𝓝 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨η, hη, hcont⟩ := Metric.continuousAt_iff.1 hx (ε / 3) (by linarith)
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 hρ η hη
  refine ⟨N, fun j hj => ?_⟩
  have hρj : ρ j < η := by
    have h := hN j hj
    rw [Real.dist_eq, sub_zero, abs_of_pos (hρ0 j)] at h
    exact h
  have hball : ∀ y ∈ Metric.ball x (ρ j), |g y - g x| < ε / 3 := fun y hy => by
    have hdy : dist y x < η := (Metric.mem_ball.1 hy).trans hρj
    simpa [Real.dist_eq] using hcont hdy
  have h1 : supBall g x (ρ j) ≤ g x + ε / 3 :=
    supBall_le (hρ0 j) fun y hy => by linarith [(abs_lt.1 (hball y hy)).2]
  have h2 : supBall (fun y => -g y) x (ρ j) ≤ -g x + ε / 3 :=
    supBall_le (hρ0 j) fun y hy => by linarith [(abs_lt.1 (hball y hy)).1]
  have hnonneg : 0 ≤ osc g x (ρ j) := osc_nonneg hg x (ρ j)
  have hle : osc g x (ρ j) ≤ 2 * (ε / 3) := by
    change supBall g x (ρ j) + supBall (fun y => -g y) x (ρ j) ≤ 2 * (ε / 3)
    linarith
  rw [Real.dist_eq, sub_zero, abs_of_nonneg hnonneg]
  linarith

end Osc

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {K : ℕ} {θ₀ : Θ}

/-- **Local regularity is preserved by a Borel polynomially bounded map that is continuous at the base row a.e.** -/
theorem LocReg.comp_cont {r : ℕ} {g : (Fin r → ℝ) → ℝ} (hgm : Measurable g) {Cg : ℝ} {q : ℕ}
    (hgb : ∀ x, |g x| ≤ Cg * (1 + ‖x‖) ^ q) {F : Fin r → Θ → (Fin K → ℝ) → ℝ} (hF : ∀ i, LocReg (F i) θ₀)
    (hc : ∀ᵐ e ∂(stdPi K), ContinuousAt g fun i => F i θ₀ e) :
    LocReg (fun θ e => g fun i => F i θ e) θ₀ := by
  have hCg : 0 ≤ Cg := nonneg_of_polyBdd hgb
  choose hm C p D hC hgr hDm hDb hD hlim using hF
  set Ca : ℝ := ∑ i, C i
  set P : ℕ := ∑ i, p i
  have hCa0 : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  have hCi : ∀ i, C i ≤ Ca := fun i => single_le_sum (f := C) (fun i _ => hC i) (mem_univ i)
  have hpi : ∀ i, p i ≤ P := fun i => single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (mem_univ i)
  have hV : ∀ θ e, ‖θ - θ₀‖ ≤ 1 → ‖fun i => F i θ e‖ ≤ Ca * (1 + ‖e‖) ^ P := fun θ e hθ =>
    (pi_norm_le_iff_of_nonneg (mul_nonneg hCa0 (by positivity))).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hgr i θ e hθ).trans (bnd_mono e (hC i) (hCi i) (hpi i))
  set ρ : ℕ → (Fin K → ℝ) → ℝ := fun j e => (∑ i, |D i j e|) + 1 / ((j : ℝ) + 1)
  have hρpos : ∀ j e, 0 < ρ j e := fun j e =>
    add_pos_of_nonneg_of_pos (sum_nonneg fun i _ => abs_nonneg _) (by positivity)
  set D' : ℕ → (Fin K → ℝ) → ℝ := fun j e => osc g (fun i => F i θ₀ e) (ρ j e)
  refine LocReg.mk' (C1 := Cg * (1 + Ca) ^ q) (p1 := P * q)
    (C2 := 2 ^ (q + 1) * Cg * (1 + Ca) ^ q) (p2 := P * q)
    (hgm.comp (measurable_pi_iff.2 hm)) D' (mul_nonneg hCg (pow_nonneg (by linarith) q))
    (mul_nonneg (mul_nonneg (by positivity) hCg) (pow_nonneg (by linarith) q)) ?_ ?_ ?_ ?_ ?_
  · intro θ e hθ
    have h1 : 1 + ‖fun i => F i θ e‖ ≤ (1 + Ca) * (1 + ‖e‖) ^ P := by
      have hVe := hV θ e hθ
      have hpow : (1 : ℝ) ≤ (1 + ‖e‖) ^ P := one_le_pow₀ (one_le_one_add_norm e)
      nlinarith
    calc |g fun i => F i θ e| ≤ Cg * (1 + ‖fun i => F i θ e‖) ^ q := hgb _
      _ ≤ Cg * ((1 + Ca) * (1 + ‖e‖) ^ P) ^ q :=
          mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (by linarith [norm_nonneg (fun i => F i θ e)]) h1 q) hCg
      _ = Cg * (1 + Ca) ^ q * (1 + ‖e‖) ^ (P * q) := by
          rw [mul_pow, ← pow_mul]
          ring
  · intro j
    have hρm : Measurable (ρ j) :=
      (Finset.measurable_sum _ fun i _ => (hDm i j).abs).add measurable_const
    exact (measurable_osc hgb).comp (f := fun e => ((fun i => F i θ₀ e), ρ j e))
      ((measurable_pi_iff.2 hm).prodMk hρm)
  · intro j e
    have hsum : ∑ i, |D i j e| ≤ Ca * (1 + ‖e‖) ^ P := by
      calc ∑ i, |D i j e| ≤ ∑ i, C i * (1 + ‖e‖) ^ P :=
            sum_le_sum fun i _ => (hDb i j e).trans (bnd_mono e (hC i) le_rfl (hpi i))
        _ = Ca * (1 + ‖e‖) ^ P := by rw [← Finset.sum_mul]
    have harg : 1 + ‖fun i => F i θ₀ e‖ + ρ j e ≤ 2 * (1 + Ca) * (1 + ‖e‖) ^ P := by
      have h1 : (1 : ℝ) ≤ (1 + ‖e‖) ^ P := one_le_pow₀ (one_le_one_add_norm e)
      have h2 : ‖fun i => F i θ₀ e‖ ≤ Ca * (1 + ‖e‖) ^ P := hV θ₀ e (by simp)
      have h3 : 1 / ((j : ℝ) + 1) ≤ 1 := inv_succ_le_one j
      have hmul : 2 * (1 + Ca) * (1 + ‖e‖) ^ P =
          2 * (1 + ‖e‖) ^ P + 2 * (Ca * (1 + ‖e‖) ^ P) := by ring
      dsimp only [ρ]
      linarith
    show |osc g (fun i => F i θ₀ e) (ρ j e)| ≤ _
    rw [abs_of_nonneg (osc_nonneg hgb _ _)]
    calc osc g (fun i => F i θ₀ e) (ρ j e)
        ≤ 2 * Cg * (1 + ‖fun i => F i θ₀ e‖ + ρ j e) ^ q := osc_le hgb _ (hρpos j e)
      _ ≤ 2 * Cg * (2 * (1 + Ca) * (1 + ‖e‖) ^ P) ^ q :=
          mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (by linarith [norm_nonneg (fun i => F i θ₀ e), hρpos j e]) harg q)
            (by linarith)
      _ = 2 ^ (q + 1) * Cg * (1 + Ca) ^ q * (1 + ‖e‖) ^ (P * q) := by
          rw [mul_pow, mul_pow, ← pow_mul, pow_succ]
          ring
  · intro (j : ℕ) θ e hθ
    have hdist : dist (fun i => F i θ e) (fun i => F i θ₀ e) < ρ j e := by
      rw [dist_eq_norm]
      have hd : ‖(fun i => F i θ e) - fun i => F i θ₀ e‖ ≤ ∑ i, |D i j e| :=
        (Limits.pi_norm_le_sum_abs _).trans
          (sum_le_sum fun i _ => (hD i j θ e hθ).trans (le_abs_self _))
      have hpos : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
      dsimp only [ρ]
      linarith
    exact abs_sub_le_osc hgb hdist
  · have hall : ∀ᵐ e ∂(stdPi K), ∀ i, Tendsto (fun j => D i j e) atTop (𝓝 0) := ae_all_iff.2 hlim
    filter_upwards [hc, hall] with e hec hed
    have hs : Tendsto (fun j => ∑ i, |D i j e|) atTop (𝓝 (∑ _i : Fin r, |(0 : ℝ)|)) :=
      tendsto_finsetSum _ fun i _ => (hed i).abs
    simp only [abs_zero, sum_const_zero] at hs
    have hinv : Tendsto (fun j : ℕ => 1 / ((j : ℝ) + 1)) atTop (𝓝 0) :=
      tendsto_one_div_add_atTop_nhds_zero_nat
    have hρlim : Tendsto (fun j => ρ j e) atTop (𝓝 0) := by
      simpa [ρ] using hs.add hinv
    exact tendsto_osc hgb hec (fun j => hρpos j e) hρlim

end TensorEngine.Programs.GenX.NonSmooth
