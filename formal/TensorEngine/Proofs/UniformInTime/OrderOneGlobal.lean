import TensorEngine.Proofs.UniformInTime.OrderOne

/-! Phase propagation for the engine's executed order-one trajectory. -/

open scoped BigOperators Matrix.Norms.L2Operator

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

variable {n : ℕ}

private lemma orientation_abs {d : ℝ} (hd : d = 1 ∨ d = -1) (v : ℝ) : |d * v| = |v| := by
  rcases hd with rfl | rfl <;> simp

set_option maxRecDepth 2048 in
set_option maxHeartbeats 800000 in
set_option exponentiation.threshold 2048 in
/-- Every prefix before the first progress anchor stays in the initial budget, including its last step. -/
theorem pre_anchor_bootstrap (hn : 0 < n) (η y d : ℝ) (w : Weights n)
    (hη : 0 < η) (hηmax : η ≤ (2 ^ 960 : ℝ)⁻¹) (hy : |y| ≤ 1) (hd : d = 1 ∨ d = -1)
    (hE : OrderOneEvent (coordinates w)) (hdir : d * out (coordinates w) ≤ d * y) (t : ℕ)
    (hpre : ∀ j < t, d * out (coordinates (run η y w j)) - d * out (coordinates w) <
      (5 / 4) * (2 ^ 32 : ℝ)⁻¹) :
    d * out (coordinates w) ≤ d * out (coordinates (run η y w t)) ∧
    d * out (coordinates (run η y w t)) ≤ d * y ∧
    accumulatedStep η y w t ≤ (5 / 8) * (2 ^ 15 : ℝ)⁻¹ ∧
    initialPotential (accumulatedStep η y w t) ≤
      d * out (coordinates (run η y w t)) - d * out (coordinates w) ∧
    |out (coordinates (run η y w t)) - y| ≤ |out (coordinates w) - y| *
      (1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹) ^ t := by
  let θ (t : ℕ) := coordinates (run η y w t)
  let F (t : ℕ) := d * out (θ t)
  let F₀ := d * out (coordinates w)
  let S := accumulatedStep η y w
  have hY : d * y ≤ 1 := by
    have hh := orientation_abs hd y
    linarith [le_abs_self (d * y)]
  have hF₀ : -(2 ^ 32 : ℝ)⁻¹ ≤ F₀ := by
    have hh := orientation_abs hd (out (coordinates w))
    have he := hE.output
    dsimp [F₀]
    linarith [neg_abs_le (d * out (coordinates w))]
  have hfac : 0 ≤ 1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹ := by
    have hh := hηmax
    norm_num at hh ⊢
    linarith
  induction t with
  | zero =>
    simpa [run, accumulatedStep, initialPotential] using
      (show d * out (coordinates w) ≤ d * out (coordinates w) ∧ d * out (coordinates w) ≤ d * y ∧
        (0 : ℝ) ≤ (5 / 8) * (2 ^ 15 : ℝ)⁻¹ ∧ 0 ≤ (0 : ℝ) ∧
        |out (coordinates w) - y| ≤ |out (coordinates w) - y| from
          ⟨le_rfl, hdir, by positivity, le_rfl, le_rfl⟩)
  | succ t ih =>
    obtain ⟨hlo, hhi, hbudget, hH, hres⟩ := ih (fun j hj => hpre j (by omega))
    change F₀ ≤ F t at hlo
    change F t ≤ d * y at hhi
    change S t ≤ _ at hbudget
    change initialPotential (S t) ≤ F t - F₀ at hH
    have hsmall : S t < (2 ^ 16 : ℝ)⁻¹ := pre_anchor_budget
      (hbudget.trans (by norm_num)) (hpre t (by omega)) hH
    have hstate := initial_phase_state_bounds hn η y w t hE (hbudget.trans (by norm_num))
    change norm₂ (a (θ t)) ≤ _ ∧ ‖A (θ t)‖ ≤ _ ∧ _ ∧ _ at hstate
    have hq : (2 ^ 103 : ℝ)⁻¹ ≤ norm₂ (z (θ t)) ^ 2 := by
      have hh := initial_envelope_floor (hsmall.le.trans (by norm_num))
      have he := hstate.2.2.2
      change initialEnvelope (S t) ≤ _ at he
      norm_num at hh ⊢
      linarith
    have hr : |y - out (θ t)| ≤ 2 := by
      have he : |y - out (θ t)| = d * y - F t := by
        have hn : 0 ≤ d * y - d * out (θ t) := sub_nonneg.mpr hhi
        rw [← orientation_abs hd (y - out (θ t)), mul_sub, abs_of_nonneg hn]
      rw [he]
      norm_num at hF₀
      linarith
    have hB : ‖A (θ t)‖ ≤ 2 ^ 158 := hstate.2.1.trans (by norm_num)
    have hM : norm₂ (a (θ t)) ≤ 2 ^ 52 := hstate.1.trans (by norm_num)
    have hbudget' : S t ≤ 2 ^ 105 := hbudget.trans (by norm_num)
    obtain ⟨I, hsec, hIlower, hIupper⟩ := order_one_trajectory_secant hn η y w t
      hη hηmax hE.exponential hbudget' hB hM hq hr
    change (15 / 16) * norm₂ (z (θ t)) ^ 2 ≤ I at hIlower
    let δ := η * (d * y - F t)
    have hδ : 0 ≤ δ := mul_nonneg hη.le (sub_nonneg.mpr hhi)
    have hδeq : δ = d * (η * (y - out (θ t))) := by
      dsimp [δ, F]
      ring
    have hsabs : |η * (y - out (θ t))| = δ := by
      rw [← orientation_abs hd, ← hδeq, abs_of_nonneg hδ]
    have hδmax : δ ≤ (1 / 8) * (2 ^ 15 : ℝ)⁻¹ := by
      rw [← hsabs, abs_mul, abs_of_pos hη]
      have hh := mul_le_mul hηmax hr (abs_nonneg _) (by positivity : 0 ≤ (2 ^ 960 : ℝ)⁻¹)
      norm_num at hh ⊢
      linarith
    have hSnext : S (t + 1) = S t + δ := by
      dsimp [S, accumulatedStep]
      rw [Finset.sum_range_succ]
      exact congrArg (_ + ·) hsabs
    have hSbound : S (t + 1) ≤ (5 / 8) * (2 ^ 15 : ℝ)⁻¹ := by
      rw [hSnext]
      norm_num at hsmall hδmax ⊢
      linarith
    have hFnext : F (t + 1) = F t + δ * I := by
      dsimp [F, θ]
      rw [hsec]
      dsimp [δ, F, θ]
      ring
    have hFn : F t ≤ F (t + 1) := by nlinarith [mul_nonneg hδ (by nlinarith [hq] : 0 ≤ I)]
    have hFy : F (t + 1) ≤ d * y := by
      have hh := mul_nonneg (sub_nonneg.mpr hhi) (sub_nonneg.mpr hIupper)
      dsimp [δ] at hFnext
      nlinarith only [hh, hFnext]
    have hHnext : initialPotential (S (t + 1)) ≤ F (t + 1) - F₀ := by
      have hp := initial_potential_step hδ (show S t + δ ≤ 1 / 10880 by
        rw [← hSnext]
        exact hSbound.trans (by norm_num))
      have he := hstate.2.2.2
      change initialEnvelope (S t) ≤ norm₂ (z (θ t)) ^ 2 at he
      have hincr : (15 / 16) * δ * initialEnvelope (S t) ≤ δ * I := by
        have hh : (15 / 16) * initialEnvelope (S t) ≤ I := by nlinarith only [he, hIlower]
        nlinarith only [mul_le_mul_of_nonneg_left hh hδ]
      rw [← hSnext] at hp
      linarith only [hp, hH, hincr, hFnext]
    refine ⟨hlo.trans hFn, hFy, hSbound, hHnext, ?_⟩
    have hc := order_one_trajectory_step hn η y w t hη hηmax hE.exponential hbudget' hB hM hq hr
    simpa only [pow_succ, mul_assoc] using hc.trans (mul_le_mul_of_nonneg_right hres hfac)

set_option maxRecDepth 2048 in
set_option maxHeartbeats 800000 in
set_option exponentiation.threshold 2048 in
/-- An actual positive anchor bootstraps the cubic invariant and all subsequent executed state bounds. -/
theorem post_anchor_bootstrap (hn : 0 < n) (η y d : ℝ) (w : Weights n) (T : ℕ)
    (hη : 0 < η) (hηmax : η ≤ (2 ^ 960 : ℝ)⁻¹) (hy : |y| ≤ 1) (hd : d = 1 ∨ d = -1)
    (hE : OrderOneEvent (coordinates w))
    (hanchor : (2 ^ 34 : ℝ)⁻¹ ≤ d * out (coordinates (run η y w T)))
    (hbelow : d * out (coordinates (run η y w T)) ≤ d * y)
    (hQ : norm₂ (a (coordinates (run η y w T))) ^ 2 ≤ 2)
    (hS : accumulatedStep η y w T ≤ (2 ^ 15 : ℝ)⁻¹)
    (hA : ‖A (coordinates (run η y w T))‖ ≤ 129 / 16) :
    ∀ t, norm₂ (a (coordinates (run η y w (T + t)))) ≤ 2 ^ 52 ∧
      ‖A (coordinates (run η y w (T + t)))‖ ≤ 2 ^ 158 ∧
      (2 ^ 103 : ℝ)⁻¹ ≤ norm₂ (z (coordinates (run η y w (T + t)))) ^ 2 ∧
      accumulatedStep η y w (T + t) ≤ 2 ^ 105 ∧
      |out (coordinates (run η y w (T + t))) - y| ≤
        |out (coordinates (run η y w T)) - y| *
          (1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹) ^ t := by
  let θ (t : ℕ) := coordinates (run η y w t)
  let F (t : ℕ) := d * out (θ t)
  let S := accumulatedStep η y w
  let k : ℝ := (2 ^ 103 : ℝ)⁻¹
  let g : ℝ := (15 / 16) * k
  have hg : 0 < g := by
    dsimp [g, k]
    positivity
  have hd2 : d ^ 2 = 1 := by rcases hd with rfl | rfl <;> norm_num
  have hY : d * y ≤ 1 := by
    have hh := orientation_abs hd y
    linarith [le_abs_self (d * y)]
  have hCS (t : ℕ) : F t ^ 2 ≤ norm₂ (a (θ t)) ^ 2 * norm₂ (z (θ t)) ^ 2 := by
    simpa only [F, mul_pow, hd2, one_mul] using output_sq_le (θ t)
  let Inv (t : ℕ) : Prop :=
    (2 ^ 34 : ℝ)⁻¹ ≤ F t ∧ F t ≤ d * y ∧
    norm₂ (a (θ t)) ^ 2 ≤ (2 ^ 103 : ℝ) * F t ^ 3 ∧
    S t ≤ (2 ^ 15 : ℝ)⁻¹ + F t / g ∧
    ‖A (θ t)‖ ≤ 129 / 16 + (2 ^ 52 : ℝ) * (S t - S T)
  have bounds (t : ℕ) (ht : Inv t) :
      norm₂ (a (θ t)) ≤ 2 ^ 52 ∧ ‖A (θ t)‖ ≤ 2 ^ 158 ∧
      k ≤ norm₂ (z (θ t)) ^ 2 ∧ S t ≤ 2 ^ 105 ∧ |y - out (θ t)| ≤ 2 := by
    have hf : 0 < F t := lt_of_lt_of_le (by positivity) ht.1
    have hh := post_anchor_bounds (sq_nonneg (norm₂ (z (θ t)))) hf (ht.2.1.trans hY) (hCS t) ht.2.2.1
    have hSn := accumulatedStep_nonneg η y w T
    have hSb : S t ≤ 2 ^ 105 := by
      have hfrac := (div_le_div_iff_of_pos_right hg).mpr (ht.2.1.trans hY)
      have hb := ht.2.2.2.1
      dsimp [g, k] at hb hfrac
      norm_num at hb hfrac ⊢
      linarith
    refine ⟨?_, ?_, hh.2, hSb, ?_⟩
    · have hn0 := norm₂_nonneg (a (θ t))
      norm_num at hh ⊢
      nlinarith [sq_nonneg (norm₂ (a (θ t)) - 2 ^ 52)]
    · have ha := ht.2.2.2.2
      change 0 ≤ S T at hSn
      norm_num at ha hSb ⊢
      linarith
    · have he : |y - out (θ t)| = d * y - F t := by
        rw [← orientation_abs hd (y - out (θ t))]
        have hn : 0 ≤ d * y - d * out (θ t) := sub_nonneg.mpr ht.2.1
        rw [mul_sub, abs_of_nonneg hn]
      rw [he]
      linarith
  have hi : ∀ j : ℕ, Inv (T + j) := by
    intro j
    induction j with
    | zero =>
      simp only [Nat.add_zero]
      refine ⟨hanchor, hbelow, ?_, ?_, ?_⟩
      · have hp := pow_le_pow_left₀ (by positivity : 0 ≤ (2 ^ 34 : ℝ)⁻¹) hanchor 3
        change norm₂ (a (θ T)) ^ 2 ≤ _ at hQ ⊢
        change (2 ^ 34 : ℝ)⁻¹ ^ 3 ≤ F T ^ 3 at hp
        norm_num at hp ⊢
        nlinarith only [hp, hQ]
      · have hf : 0 ≤ F T := (by positivity : (0 : ℝ) ≤ (2 ^ 34 : ℝ)⁻¹).trans hanchor
        exact hS.trans (le_add_of_nonneg_right (div_nonneg hf hg.le))
      · simpa only [sub_self, mul_zero, add_zero] using hA
    | succ j ih =>
      let t := T + j
      change Inv t at ih
      obtain ⟨hM, hB, hq, hbudget, hr⟩ := bounds t ih
      obtain ⟨I, hsec, hIlower, hIupper⟩ := order_one_trajectory_secant hn η y w t
        hη hηmax hE.exponential hbudget hB hM hq hr
      let δ := η * (d * y - F t)
      have hδ : 0 ≤ δ := mul_nonneg hη.le (sub_nonneg.mpr ih.2.1)
      have hδeq : δ = d * (η * (y - out (θ t))) := by
        dsimp [δ, F]
        ring
      have hsabs : |η * (y - out (θ t))| = δ := by
        rw [← orientation_abs hd, ← hδeq, abs_of_nonneg hδ]
      have hFnext : F (t + 1) = F t + δ * I := by
        dsimp [F, θ]
        rw [hsec]
        dsimp [δ, F, θ]
        ring
      change (15 / 16) * norm₂ (z (θ t)) ^ 2 ≤ I at hIlower
      have hI : g ≤ I := by
        dsimp [g]
        exact (mul_le_mul_of_nonneg_left hq (by norm_num : (0 : ℝ) ≤ 15 / 16)).trans hIlower
      have hFn : F t ≤ F (t + 1) := by nlinarith [mul_nonneg hδ (hg.le.trans hI)]
      have hFy : F (t + 1) ≤ d * y := by
        have hh := mul_nonneg (sub_nonneg.mpr ih.2.1) (sub_nonneg.mpr hIupper)
        dsimp [δ] at hFnext
        nlinarith only [hh, hFnext]
      have hSnext : S (t + 1) = S t + δ := by
        dsimp [S, accumulatedStep]
        rw [Finset.sum_range_succ]
        exact congrArg (_ + ·) hsabs
      have hQnext : norm₂ (a (θ (t + 1))) ^ 2 ≤ (2 ^ 103 : ℝ) * F (t + 1) ^ 3 := by
        have hcur : 0 < d * out (θ t) := lt_of_lt_of_le (by positivity) ih.1
        have hstep := oriented_readout_cubic_step hn (θ t) (η * (y - out (θ t))) I d hd2 hcur
          (by simpa only [hδeq] using hδ) (by
            rw [← trajectory_signed_step hn η y w t]
            exact hsec) (by nlinarith [hIlower, sq_nonneg (norm₂ (z (θ t)))])
        rw [← trajectory_signed_step hn η y w t] at hstep
        change norm₂ (a (θ (t + 1))) ^ 2 / F (t + 1) ^ 3 ≤ norm₂ (a (θ t)) ^ 2 / F t ^ 3 at hstep
        have hfpos : 0 < F t := lt_of_lt_of_le (by positivity) ih.1
        have hnextpos : 0 < F (t + 1) := hfpos.trans_le hFn
        exact (div_le_iff₀ (pow_pos hnextpos 3)).mp
          (hstep.trans ((div_le_iff₀ (pow_pos hfpos 3)).mpr ih.2.2.1))
      have hbudgetnext : S (t + 1) ≤ (2 ^ 15 : ℝ)⁻¹ + F (t + 1) / g := by
        have hh := mul_le_mul_of_nonneg_left hI hδ
        have hb := ih.2.2.2.1
        have hb' : (S t - (2 ^ 15 : ℝ)⁻¹) * g ≤ F t :=
          (le_div_iff₀ hg).mp (by linarith only [hb])
        have hnext : (S (t + 1) - (2 ^ 15 : ℝ)⁻¹) * g ≤ F (t + 1) := by
          rw [hSnext]
          calc
            _ = (S t - (2 ^ 15 : ℝ)⁻¹) * g + δ * g := by ring
            _ ≤ F t + δ * I := add_le_add hb' hh
            _ = F (t + 1) := hFnext.symm
        have hh' := (le_div_iff₀ hg).mpr hnext
        linarith only [hh']
      have hAnext : ‖A (θ (t + 1))‖ ≤ 129 / 16 + (2 ^ 52 : ℝ) * (S (t + 1) - S T) := by
        have hh := signed_operator_growth hn (θ t) (η * (y - out (θ t)))
        rw [← trajectory_signed_step hn η y w t, hsabs] at hh
        have hm := mul_le_mul_of_nonneg_left hM hδ
        have ha := ih.2.2.2.2
        rw [hSnext]
        nlinarith only [hh, hm, ha]
      change Inv (t + 1)
      exact ⟨ih.1.trans hFn, hFy, hQnext, hbudgetnext, hAnext⟩
  intro t
  obtain ⟨hM, hB, hq, hbudget, hr⟩ := bounds (T + t) (hi t)
  refine ⟨hM, hB, hq, hbudget, ?_⟩
  induction t with
  | zero => simp
  | succ t ih =>
    obtain ⟨hm, hb, hq, hs, hr⟩ := bounds (T + t) (hi t)
    have hc := order_one_trajectory_step hn η y w (T + t) hη hηmax hE.exponential hs hb hm hq hr
    have hfac : 0 ≤ 1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹ := by
      have hh := hηmax
      norm_num at hh ⊢
      linarith
    simpa only [Nat.add_assoc, pow_succ, mul_assoc] using hc.trans
      (mul_le_mul_of_nonneg_right (ih hm hb hq hs hr) hfac)

lemma feature_le_gradient (θ : State n) : norm₂ (z θ) ^ 2 ≤ ‖G θ‖ ^ 2 := by
  let M : Matrix (Fin n) (Fin n) ℝ := fun i j => p θ i * x θ j / n
  have hh := norm_pack_sq (c θ) M (z θ)
  change ‖G θ‖ ^ 2 = norm₂ (c θ) ^ 2 + frob M ^ 2 + norm₂ (z θ) ^ 2 at hh
  nlinarith [sq_nonneg (norm₂ (c θ)), sq_nonneg (frob M)]

set_option maxRecDepth 2048 in
set_option maxHeartbeats 800000 in
set_option exponentiation.threshold 2048 in
/-- The net-compatible event gives all-time residual contraction and state bounds for executed SGD, for |y| ≤ 1. -/
theorem order_one_deterministic (hn : 0 < n) (η y : ℝ) (w : Weights n)
    (hη : 0 < η) (hηmax : η ≤ (2 ^ 960 : ℝ)⁻¹) (hy : |y| ≤ 1)
    (hE : OrderOneEvent (coordinates w)) :
    ∀ t, norm₂ (a (coordinates (run η y w t))) ≤ 2 ^ 52 ∧
      ‖A (coordinates (run η y w t))‖ ≤ 2 ^ 158 ∧
      (2 ^ 103 : ℝ)⁻¹ ≤ norm₂ (z (coordinates (run η y w t))) ^ 2 ∧
      (2 ^ 103 : ℝ)⁻¹ ≤ ‖G (coordinates (run η y w t))‖ ^ 2 ∧
      accumulatedStep η y w t ≤ 2 ^ 105 ∧
      |out (coordinates (run η y w t)) - y| ≤ |out (coordinates w) - y| *
        (1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹) ^ t := by
  let d : ℝ := if out (coordinates w) ≤ y then 1 else -1
  have hd : d = 1 ∨ d = -1 := by
    dsimp [d]
    split_ifs <;> simp
  have hdir : d * out (coordinates w) ≤ d * y := by
    dsimp [d]
    split_ifs with hh
    · simpa using hh
    · simp only [neg_mul, one_mul]
      linarith
  let F (t : ℕ) := d * out (coordinates (run η y w t))
  let F₀ := d * out (coordinates w)
  let p : ℝ := (5 / 4) * (2 ^ 32 : ℝ)⁻¹
  let q : ℝ := 1 - η * (15 / 16) * (2 ^ 103 : ℝ)⁻¹
  have hq : 0 ≤ q := by
    have hh := hηmax
    dsimp [q]
    norm_num at hh ⊢
    linarith
  have hF₀ : -(2 ^ 32 : ℝ)⁻¹ ≤ F₀ := by
    have hh := orientation_abs hd (out (coordinates w))
    have he := hE.output
    dsimp [F₀]
    linarith [neg_abs_le (d * out (coordinates w))]
  intro t
  have hstate : norm₂ (a (coordinates (run η y w t))) ≤ 2 ^ 52 ∧
      ‖A (coordinates (run η y w t))‖ ≤ 2 ^ 158 ∧
      (2 ^ 103 : ℝ)⁻¹ ≤ norm₂ (z (coordinates (run η y w t))) ^ 2 ∧
      accumulatedStep η y w t ≤ 2 ^ 105 ∧
      |out (coordinates (run η y w t)) - y| ≤ |out (coordinates w) - y| * q ^ t := by
    by_cases hex : ∃ T : ℕ, T ≤ t ∧ p ≤ F T - F₀
    · let T := Nat.find hex
      have hTle : T ≤ t := (Nat.find_spec hex).1
      have hprogress : p ≤ F T - F₀ := (Nat.find_spec hex).2
      have hpre : ∀ j < T, F j - F₀ < p := by
        intro j hj
        by_contra hh
        have hmin := Nat.find_min' hex (show j ≤ t ∧ p ≤ F j - F₀ from
          ⟨by omega, not_lt.mp hh⟩)
        change T ≤ j at hmin
        omega
      obtain ⟨hlo, hhi, hbudget, hH, hres⟩ :=
        pre_anchor_bootstrap hn η y d w hη hηmax hy hd hE hdir T hpre
      have hinit := initial_phase_state_bounds hn η y w T hE (hbudget.trans (by norm_num))
      have hanchor : (2 ^ 34 : ℝ)⁻¹ ≤ F T := by
        dsimp [p] at hprogress
        norm_num at hprogress hF₀ ⊢
        linarith
      have hQ : norm₂ (a (coordinates (run η y w T))) ^ 2 ≤ 2 := by
        have hh := hinit.1
        have hn0 := norm₂_nonneg (a (coordinates (run η y w T)))
        nlinarith
      obtain ⟨hM, hB, hf, hs, hr⟩ := post_anchor_bootstrap hn η y d w T hη hηmax hy hd hE
        hanchor hhi hQ (hbudget.trans (by norm_num)) hinit.2.1 (t - T)
      have hsum : T + (t - T) = t := Nat.add_sub_of_le hTle
      rw [hsum] at hM hB hf hs hr
      refine ⟨hM, hB, hf, hs, ?_⟩
      have hres' := mul_le_mul_of_nonneg_right hres (pow_nonneg hq (t - T))
      have hh := hr.trans hres'
      simpa only [q, mul_assoc, ← pow_add, hsum] using hh
    · have hpre : ∀ j < t, F j - F₀ < p := by
        intro j hj
        by_contra hh
        exact hex ⟨j, by omega, not_lt.mp hh⟩
      obtain ⟨hlo, hhi, hbudget, hH, hres⟩ :=
        pre_anchor_bootstrap hn η y d w hη hηmax hy hd hE hdir t hpre
      have hinit := initial_phase_state_bounds hn η y w t hE (hbudget.trans (by norm_num))
      have hf := initial_envelope_floor (hbudget.trans (by norm_num))
      refine ⟨hinit.1.trans (by norm_num), hinit.2.1.trans (by norm_num), ?_,
        hbudget.trans (by norm_num), hres⟩
      have hh := hf.trans hinit.2.2.2
      norm_num at hh ⊢
      linarith
  exact ⟨hstate.1, hstate.2.1, hstate.2.2.1,
    hstate.2.2.1.trans (feature_le_gradient _), hstate.2.2.2⟩

set_option maxRecDepth 2048 in
set_option maxHeartbeats 800000 in
set_option exponentiation.threshold 2048 in
/-- Targets beyond the initialization threshold reach a signed positive anchor by an explicit time. -/
theorem order_one_anchor_reached (hn : 0 < n) (η y d : ℝ) (w : Weights n)
    (hη : 0 < η) (hηmax : η ≤ (2 ^ 960 : ℝ)⁻¹) (hy : |y| ≤ 1) (hd : d = 1 ∨ d = -1)
    (hE : OrderOneEvent (coordinates w)) (htarget : (2 ^ 32 : ℝ)⁻¹ ≤ d * y) :
    ∃ T : ℕ, T ≤ ⌈(2 ^ 18 : ℝ) / η⌉₊ ∧ (2 ^ 34 : ℝ)⁻¹ ≤ d * out (coordinates (run η y w T)) := by
  let F (t : ℕ) := d * out (coordinates (run η y w t))
  let F₀ := d * out (coordinates w)
  let m : ℕ := ⌈(2 ^ 18 : ℝ) / η⌉₊
  have hF₀ : -(2 ^ 32 : ℝ)⁻¹ ≤ F₀ := by
    have hh := orientation_abs hd (out (coordinates w))
    have he := hE.output
    dsimp [F₀]
    linarith [neg_abs_le (d * out (coordinates w))]
  by_cases hzero : (2 ^ 34 : ℝ)⁻¹ ≤ F₀
  · exact ⟨0, Nat.zero_le _, by simpa [run] using hzero⟩
  have hdir : F₀ ≤ d * y := by
    norm_num at hzero htarget ⊢
    linarith
  by_contra hnone
  have hbelow (j : ℕ) (hj : j ≤ m) : F j < (2 ^ 34 : ℝ)⁻¹ := by
    by_contra hh
    exact hnone ⟨j, hj, not_lt.mp hh⟩
  have hincr (j : ℕ) (hj : j < m) : η * (45 / (2 ^ 54 : ℝ)) ≤ F (j + 1) - F j := by
    have hpre : ∀ i < j, F i - F₀ < (5 / 4) * (2 ^ 32 : ℝ)⁻¹ := by
      intro i hi
      have hh := hbelow i (by omega)
      norm_num at hF₀ hh ⊢
      linarith
    obtain ⟨hlo, hhi, hbudget, hH, hres⟩ :=
      pre_anchor_bootstrap hn η y d w hη hηmax hy hd hE hdir j hpre
    have hs := initial_phase_state_bounds hn η y w j hE (hbudget.trans (by norm_num))
    have hq : (2 ^ 16 : ℝ)⁻¹ ≤ norm₂ (z (coordinates (run η y w j))) ^ 2 :=
      (initial_envelope_floor (hbudget.trans (by norm_num))).trans hs.2.2.2
    have hr : |y - out (coordinates (run η y w j))| ≤ 2 := by
      have hh := orientation_abs hd (y - out (coordinates (run η y w j)))
      have hY := (le_abs_self (d * y)).trans (by simpa only [orientation_abs hd y] using hy)
      rw [← hh, mul_sub, abs_of_nonneg (sub_nonneg.mpr hhi)]
      change d * y - F j ≤ 2
      change F₀ ≤ F j at hlo
      norm_num at hF₀
      linarith
    obtain ⟨I, hsec, hIlower, hIupper⟩ := order_one_trajectory_secant hn η y w j hη hηmax
      hE.exponential (hbudget.trans (by norm_num)) (hs.2.1.trans (by norm_num))
      (hs.1.trans (by norm_num)) (by
        norm_num at hq ⊢
        linarith) hr
    have hI : (15 / 16) * (2 ^ 16 : ℝ)⁻¹ ≤ I :=
      (mul_le_mul_of_nonneg_left hq (by norm_num : (0 : ℝ) ≤ 15 / 16)).trans hIlower
    have hδ : 3 * η * (2 ^ 34 : ℝ)⁻¹ ≤ η * (d * y - F j) := by
      have hh := hbelow j (by omega)
      have hgap : 3 * (2 ^ 34 : ℝ)⁻¹ ≤ d * y - F j := by
        norm_num at hh htarget ⊢
        linarith
      nlinarith only [mul_le_mul_of_nonneg_left hgap hη.le]
    have hFn : F (j + 1) = F j + (η * (d * y - F j)) * I := by
      dsimp [F]
      rw [hsec]
      ring
    have hh := mul_le_mul hδ hI (by norm_num : (0 : ℝ) ≤ (15 / 16) * (2 ^ 16 : ℝ)⁻¹)
      (mul_nonneg hη.le (sub_nonneg.mpr hhi))
    rw [hFn]
    norm_num at hh ⊢
    nlinarith only [hh]
  have hsum : ∀ j ≤ m, F₀ + (j : ℝ) * (η * (45 / (2 ^ 54 : ℝ))) ≤ F j := by
    intro j hj
    induction j with
    | zero => simp [F, F₀, run]
    | succ j ih =>
      have hp := ih (by omega)
      have hh := hincr j (by omega)
      rw [Nat.cast_add, Nat.cast_one]
      nlinarith only [hp, hh]
  have hceil : (2 ^ 18 : ℝ) ≤ (m : ℝ) * η :=
    (div_le_iff₀ hη).mp (Nat.le_ceil ((2 ^ 18 : ℝ) / η))
  have hh := hsum m le_rfl
  have hb := hbelow m le_rfl
  have hmul := mul_le_mul_of_nonneg_right hceil (by norm_num : (0 : ℝ) ≤ 45 / (2 ^ 54 : ℝ))
  norm_num at hh hb hF₀ hmul
  nlinarith only [hh, hb, hF₀, hmul]

end

end TensorEngine.UniformInTime.Tanh
