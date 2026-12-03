/- Soundness of the model's `param_activation` (`rules.param_activation`): the gradient of an effective parameter has
   entries (output gradient) × (this activation), so the parameter gradient's quantity has the scale g + the rule's
   exponent. -/
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.LinearRows
import TensorEngine.Rules.ParamActivation

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A matrix weight's gradient: dW_ij = k g_i x_j, so its mean square is ≤ K qg qx kk. For a lookup (`selects`) the
    rule adds the row's share of the uses (`readShare`, `linear.read_share`), assumed here in `hid`;
    `param_activation_lookup_sound` derives that case of `hid` from the executed weight VJP up to the id law. -/
theorem param_activation_linear_sound (op : OpInfo) (hk : op.kind = "linear" ∨ op.kind = "grouped")
    (a : Assumptions) (x k g : Exp)
    (xr : List Exp) (s : Effects) (m : Exp) (s' : Effects) (h : (paramActivation op (x :: xr) a k).run s = .ok (m, s'))
    (q qg qx kk qs : ℝ → ℝ) (hg : Upper A r qg g) (hx : Upper A r qx x) (hkk : Upper A r kk k)
    (hs : ∀ sh, op.readShare = some sh → Upper A r qs sh) (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg kk ∧ Nonneg qs) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * qx N * kk N * if op.selects then qs N else 1)) :
    Upper A r q (g.add m) := by
  have hu := upper_mul (upper_mul hg hx h0.1 h0.2.1) hkk (nonneg_mul h0.1 h0.2.1) h0.2.2.1
  have hn := nonneg_mul (nonneg_mul h0.1 h0.2.1) h0.2.2.1
  cases hsel : op.selects
  · simp only [hsel, Bool.false_eq_true, if_false, mul_one] at hid
    rcases hk with hk | hk <;> simp [paramActivation, hk, nth, hsel, need, holds, Env.flag, Env.var] at h
    all_goals obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    all_goals exact upper_of_val_eq (upper_of_single hu K hid hn) (by simp; ring)
  · simp only [hsel, if_true] at hid
    cases hrs : op.readShare with
    | none =>      -- no row share: the rule errors
      rcases hk with hk | hk <;> simp [paramActivation, hk, nth, hsel, hrs, need, holds, Env.flag, Env.var, oneTerm] at h
      all_goals cases h
    | some sh =>
      rcases hk with hk | hk <;> simp [paramActivation, hk, nth, hsel, hrs, need, holds, Env.flag, Env.var] at h
      all_goals obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
      all_goals exact upper_of_val_eq (upper_of_single (upper_mul hu (hs sh hrs) hn h0.2.2.2) K hid
        (nonneg_mul hn h0.2.2.2)) (by simp; ring)

/-- A lookup's `param_activation` with `hid` derived (claims.LINEAR_LOOKUP_ROWS): at each size N, `q` is the mean
    square of table row `t N`'s gradient under the executed weight VJP of the mean loss over the `nU N` uses of one
    example (use u: one-hot input at `ids N u`, output gradient `dy N u`, fused factor `fk N`). Still assumed: each
    use's output gradient within `qg` (`hdy`), the factor within `kk` (`hfk`), the one-hot input's nonzero entry 1
    within `qx` (`hx1`: the engine reads graph inputs at O(1) entries; a one-hot read at its RMS V^(-1/2) would
    violate it), and the id law (`hshare`: the row's share c_t / U within `qs`, UNIFORM_IDS for a token id;
    `param_activation_lookup_injective_sound` derives it for a position index). -/
theorem param_activation_lookup_sound (op : OpInfo) (hk : op.kind = "linear" ∨ op.kind = "grouped")
    (hsel : op.selects = true) (a : Assumptions) (x k g : Exp) (xr : List Exp) (s : Effects) (m : Exp) (s' : Effects)
    (h : (paramActivation op (x :: xr) a k).run s = .ok (m, s'))
    (q qg qx kk qs : ℝ → ℝ) (hg : Upper A r qg g) (hx : Upper A r qx x) (hkk : Upper A r kk k)
    (hs : ∀ sh, op.readShare = some sh → Upper A r qs sh) (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg kk ∧ Nonneg qs)
    (nm nV nU : ℝ → ℕ) (fk : ℝ → ℝ) (ids : ∀ N, Fin (nU N) → Fin (nV N)) (dy : ∀ N, Fin (nU N) → Fin (nm N) → ℝ)
    (t : ∀ N, Fin (nV N))
    (hq : ∀ N : ℝ, 1 ≤ N → q N = (∑ i, Ops.linearWeightVjp (fk N) (fun u i' => dy N u i' / (nU N : ℝ))
      (fun u => (Pi.single (ids N u) (1 : ℝ) : Fin (nV N) → ℝ)) i (t N) ^ 2) / (nm N : ℝ))
    (hdy : ∀ N : ℝ, 1 ≤ N → ∀ u, (∑ i, dy N u i ^ 2) / (nm N : ℝ) ≤ qg N)
    (hfk : ∀ N : ℝ, 1 ≤ N → fk N ^ 2 ≤ kk N) (hx1 : ∀ N : ℝ, 1 ≤ N → 1 ≤ qx N) (K : ℝ)
    (hshare : ∀ N : ℝ, 1 ≤ N →
      (((Finset.univ.filter (fun u => ids N u = t N)).card : ℝ) / (nU N : ℝ)) ^ 2 ≤ K * qs N) :
    Upper A r q (g.add m) := by
  refine param_activation_linear_sound op hk a x k g xr s m s' h q qg qx kk qs hg hx hkk hs h0 K fun N hN => ?_
  rw [hsel, if_pos rfl, hq N hN]
  obtain ⟨-, hms, -⟩ := linear_lookup_rows_identity_holds (nm N) (nV N) (nU N) (fk N) (qg N) (ids N) (dy N)
    (fun t' => (Finset.univ.filter (fun u => ids N u = t')).card) fun _ => rfl
  have hρ := hshare N hN
  have hKs : 0 ≤ K * qs N := le_trans (sq_nonneg _) hρ
  have hfg : fk N ^ 2 * qg N ≤ kk N * qg N := mul_le_mul_of_nonneg_right (hfk N hN) (h0.1 N hN)
  calc _ ≤ _ := hms (hdy N hN) (t N)
    _ ≤ K * qs N * (kk N * qg N) := mul_le_mul hρ hfg (mul_nonneg (sq_nonneg _) (h0.1 N hN)) hKs
    _ ≤ K * qs N * (kk N * qg N) * qx N :=
        le_mul_of_one_le_right (mul_nonneg hKs (mul_nonneg (h0.2.2.1 N hN) (h0.1 N hN))) (hx1 N hN)
    _ = K * (qg N * qx N * kk N * qs N) := by ring

/-- `param_activation_lookup_sound` for injective ids (a position index within an example): `hshare` is derived
    from claims.LINEAR_LOOKUP_ROWS (c_t / U ≤ 1 / U) with qs = 1 / U², K = 1. -/
theorem param_activation_lookup_injective_sound (op : OpInfo) (hk : op.kind = "linear" ∨ op.kind = "grouped")
    (hsel : op.selects = true) (a : Assumptions) (x k g : Exp) (xr : List Exp) (s : Effects) (m : Exp) (s' : Effects)
    (h : (paramActivation op (x :: xr) a k).run s = .ok (m, s')) (nm nV nU : ℝ → ℕ)
    (q qg qx kk : ℝ → ℝ) (hg : Upper A r qg g) (hx : Upper A r qx x) (hkk : Upper A r kk k)
    (hs : ∀ sh, op.readShare = some sh → Upper A r (fun N => (1 / (nU N : ℝ)) ^ 2) sh)
    (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg kk)
    (fk : ℝ → ℝ) (ids : ∀ N, Fin (nU N) → Fin (nV N)) (hinj : ∀ N, Function.Injective (ids N))
    (dy : ∀ N, Fin (nU N) → Fin (nm N) → ℝ) (t : ∀ N, Fin (nV N))
    (hq : ∀ N : ℝ, 1 ≤ N → q N = (∑ i, Ops.linearWeightVjp (fk N) (fun u i' => dy N u i' / (nU N : ℝ))
      (fun u => (Pi.single (ids N u) (1 : ℝ) : Fin (nV N) → ℝ)) i (t N) ^ 2) / (nm N : ℝ))
    (hdy : ∀ N : ℝ, 1 ≤ N → ∀ u, (∑ i, dy N u i ^ 2) / (nm N : ℝ) ≤ qg N)
    (hfk : ∀ N : ℝ, 1 ≤ N → fk N ^ 2 ≤ kk N) (hx1 : ∀ N : ℝ, 1 ≤ N → 1 ≤ qx N) :
    Upper A r q (g.add m) := by
  refine param_activation_lookup_sound op hk hsel a x k g xr s m s' h q qg qx kk _ hg hx hkk hs
    ⟨h0.1, h0.2.1, h0.2.2, fun N _ => sq_nonneg _⟩ nm nV nU fk ids dy t hq hdy hfk hx1 1 fun N _ => ?_
  obtain ⟨-, -, -, -, hi⟩ := linear_lookup_rows_identity_holds (nm N) (nV N) (nU N) (fk N) 0 (ids N) (dy N)
    (fun t' => (Finset.univ.filter (fun u => ids N u = t')).card) fun _ => rfl
  rw [one_mul]
  exact pow_le_pow_left₀ (by positivity) (hi (hinj N) (t N)) 2

/-- A short convolution tap's gradient is the output gradient times the corresponding input-window entry. -/
theorem param_activation_shortconv_sound (op : OpInfo) (hk : op.kind = "shortconv") (a : Assumptions) (x : Exp) (xr : List Exp) (g f : Exp) (s : Effects) (m : Exp)
    (s' : Effects) (h : (paramActivation op (x :: xr) a f).run s = .ok (m, s'))
    (q qg qx : ℝ → ℝ) (hg : Upper A r qg g) (hx : Upper A r qx x) (h0 : Nonneg qg ∧ Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * qx N)) : Upper A r q (g.add m) := by
  simp [paramActivation, hk, nth, need] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact upper_of_val_eq (upper_of_single (upper_mul hg hx h0.1 h0.2) K hid (nonneg_mul h0.1 h0.2)) (by simp)

/-- The broadcast sum's pick (`rulelang.broadcast_pick`): the independent term when the use's mean vanishes, else the larger of
    it and the coherent term shifted by the mean. -/
theorem upper_pick (hr : ∀ a, 0 ≤ r a) {u0 u1 qm : ℝ → ℝ} {t0 t1 : Exp} {mean : Option Exp}
    (h0 : Upper A r u0 t0) (h1 : Upper A r u1 t1) (hm : OptScale A r qm mean) (n0 : Nonneg u0) (nm : Nonneg qm)
    (n1 : Nonneg u1) :
    Upper A r (fun N => u0 N * qm N + u1 N) (match mean with | none => t1 | some mm => (t0.add mm).max t1) := by
  cases mean with
  | none => exact upper_of_single h1 1 (fun N hN => by simp [(hm : ∀ N : ℝ, 1 ≤ N → qm N = 0) N hN]) n1
  | some mm => exact upper_max2 hr (upper_mul h0 hm n0 nm) h1 (fun N _ => le_refl _)

/-- A broadcast parameter's gradient where its copies are identical (`initCoherent`): the output gradient times the
    copies' coherent term, the n² branch shared by the bias, gain, norm and lerp rules. -/
theorem upper_identical_copies {q qg qc : ℝ → ℝ} {g c : Exp} (hg : Upper A r qg g) (hc : Upper A r qc c)
    (h0 : Nonneg qg) (nc : Nonneg qc) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * qc N)) :
    Upper A r q (g.add c) :=
  upper_of_single (upper_mul hg hc h0 nc) K hid (nonneg_mul h0 nc)

/-- A bias broadcast over n = N^copies copies: its gradient sums the copies (claims.BROADCAST_BACKWARD_SUM): n² qg where
    they are identical (`initCoherent`), else with the coherent term carrying the use's mean (`broadcastMeanOf`). -/
theorem param_activation_bias_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "bias") (a : Assumptions) (xs : List Exp) (g f : Exp) (s : Effects) (m : Exp)
    (s' : Effects) (mean : Option Exp) (hm : broadcastMeanOf op a = pure mean)
    (h : (paramActivation op xs a f).run s = .ok (m, s')) (q qg n qm : ℝ → ℝ) (hg : Upper A r qg g)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut)) (hqm : OptScale A r qm mean)
    (h0 : Nonneg qg ∧ Nonneg qm) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * if initCoherent op a = true then n N ^ 2 else n N ^ 2 * qm N + n N)) :
    Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  have nb : Nonneg (fun N => n N ^ 2 * qm N + n N) := fun N hN => add_nonneg (mul_nonneg (nn2 N hN) (h0.2 N hN)) (nn N hN)
  by_cases hi : initCoherent op a = true
  · simp [paramActivation, hk, hm, hi, nth, need, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM,
      Gen.paramActivationRules, maxList] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_identical_copies hg (upper_of_val_eq (upper_count hn) (by simp)) h0.1 nn2 K
      (fun N hN => by simpa [hi] using hid N hN)
  replace hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * (n N ^ 2 * qm N + n N)) := fun N hN => by simpa [hi] using hid N hN
  simp [paramActivation, hk, hm, hi, nth, need, Claim.exponent, Claim.termValue, BROADCAST_BACKWARD_SUM,
    Gen.paramActivationRules, maxList] at h
  cases mean with
  | none =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_single (upper_mul hg (upper_pick hr (upper_count hn)
      (upper_of_val_eq (upper_count_half hn) (by simp)) hqm nn2 h0.2 nn) h0.1 nb) K hid (nonneg_mul h0.1 nb)
  | some mm =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_single (upper_mul hg (upper_pick hr (upper_of_val_eq (upper_count hn) (by simp))
      (upper_of_val_eq (upper_count_half hn) (by simp)) hqm nn2 h0.2 nn) h0.1 nb) K hid (nonneg_mul h0.1 nb)

/-- A gain broadcast over n copies: its gradient Σ_c dy_c x_c (claims.GAIN_PARAM_GRADIENT), x the gain's input; n² of
    one copy's where the copies are identical (`initCoherent`). -/
theorem param_activation_gain_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "gain") (a : Assumptions) (x : Exp) (xr : List Exp) (g f : Exp) (s : Effects) (m : Exp)
    (s' : Effects) (mean : Option Exp) (hm : broadcastMeanOf op a = pure mean)
    (h : (paramActivation op (x :: xr) a f).run s = .ok (m, s'))
    (q qg qx n qm : ℝ → ℝ) (hg : Upper A r qg g) (hqx : Upper A r qx x)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut)) (hqm : OptScale A r qm mean)
    (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg qm) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * ((if initCoherent op a = true then n N ^ 2 else n N ^ 2 * qm N + n N) *
      qx N))) : Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  have nu0 : Nonneg (fun N => n N ^ 2 * qx N) := nonneg_mul nn2 h0.2.1
  have nu1 : Nonneg (fun N => n N * qx N) := nonneg_mul nn h0.2.1
  have nb : Nonneg (fun N => n N ^ 2 * qx N * qm N + n N * qx N) :=
    fun N hN => add_nonneg (mul_nonneg (nu0 N hN) (h0.2.2 N hN)) (nu1 N hN)
  by_cases hi : initCoherent op a = true
  · simp [paramActivation, hk, hm, hi, nth, need, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT,
      Gen.paramActivationRules, maxList] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_identical_copies hg (upper_of_val_eq (upper_mul (upper_count hn) hqx nn2 h0.2.1) (by simp)) h0.1 nu0
      K (fun N hN => by simpa [hi] using hid N hN)
  replace hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * ((n N ^ 2 * qm N + n N) * qx N)) := fun N hN => by
    simpa [hi] using hid N hN
  simp [paramActivation, hk, hm, hi, nth, need, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT,
    Gen.paramActivationRules, maxList] at h
  cases mean with
  | none =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_single (upper_mul hg (upper_pick hr (upper_mul (upper_count hn) hqx nn2 h0.2.1)
      (upper_of_val_eq (upper_mul (upper_count_half hn) hqx nn h0.2.1) (by simp)) hqm nu0 h0.2.2 nu1) h0.1 nb) K
      (fun N hN => (hid N hN).trans_eq (by ring)) (nonneg_mul h0.1 nb)
  | some mm =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_single (upper_mul hg (upper_pick hr (upper_of_val_eq (upper_mul (upper_count hn) hqx nn2 h0.2.1) (by simp))
      (upper_of_val_eq (upper_mul (upper_count_half hn) hqx nn h0.2.1) (by simp)) hqm nu0 h0.2.2 nu1) h0.1 nb) K
      (fun N hN => (hid N hN).trans_eq (by ring)) (nonneg_mul h0.1 nb)

/-- A norm's gain broadcast over n copies: its gradient Σ_c dy_c x̂_c (claims.GAIN_PARAM_GRADIENT), x̂ the normalised
    input (`hent`, the model's `normEntries`: unit for RMS, D^-1/2 for unit-L2; below eps the input over sqrt(eps),
    claims.NORM_FLOOR_ENTRIES); n² of one copy's where the copies are identical (`initCoherent`). -/
theorem param_activation_norm_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (a : Assumptions) (xact : Exp) (xs : List Exp) (hent : normEntries op xs = pure xact)
    (g f : Exp) (s : Effects) (m : Exp) (s' : Effects) (mean : Option Exp) (hm : broadcastMeanOf op a = pure mean)
    (h : (paramActivation op xs a f).run s = .ok (m, s'))
    (q qg qx n qm : ℝ → ℝ) (hg : Upper A r qg g) (hqx : Upper A r qx xact)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut)) (hqm : OptScale A r qm mean)
    (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg qm) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * ((if initCoherent op a = true then n N ^ 2 else n N ^ 2 * qm N + n N) *
      qx N))) : Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  have nu0 : Nonneg (fun N => n N ^ 2 * qx N) := nonneg_mul nn2 h0.2.1
  have nu1 : Nonneg (fun N => n N * qx N) := nonneg_mul nn h0.2.1
  have nb : Nonneg (fun N => n N ^ 2 * qx N * qm N + n N * qx N) :=
    fun N hN => add_nonneg (mul_nonneg (nu0 N hN) (h0.2.2 N hN)) (nu1 N hN)
  by_cases hi : initCoherent op a = true
  · simp [paramActivation, hk, hm, hent, hi, nth, need, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT,
      Gen.paramActivationRules, maxList] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_identical_copies hg (upper_of_val_eq (upper_mul (upper_count hn) hqx nn2 h0.2.1) (by simp)) h0.1 nu0
      K (fun N hN => by simpa [hi] using hid N hN)
  replace hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * ((n N ^ 2 * qm N + n N) * qx N)) := fun N hN => by
    simpa [hi] using hid N hN
  simp [paramActivation, hk, hm, hent, hi, nth, need, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT,
    Gen.paramActivationRules, maxList] at h
  cases mean with
  | none =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_single (upper_mul hg (upper_pick hr (upper_mul (upper_count hn) hqx nn2 h0.2.1)
      (upper_of_val_eq (upper_mul (upper_count_half hn) hqx nn h0.2.1) (by simp)) hqm nu0 h0.2.2 nu1) h0.1 nb) K
      (fun N hN => (hid N hN).trans_eq (by ring)) (nonneg_mul h0.1 nb)
  | some mm =>
    simp at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upper_of_single (upper_mul hg (upper_pick hr (upper_of_val_eq (upper_mul (upper_count hn) hqx nn2 h0.2.1) (by simp))
      (upper_of_val_eq (upper_mul (upper_count_half hn) hqx nn h0.2.1) (by simp)) hqm nu0 h0.2.2 nu1) h0.1 nb) K
      (fun N hN => (hid N hN).trans_eq (by ring)) (nonneg_mul h0.1 nb)


/-- `param_activation_norm_sound` on the floor-bound branch: the normalised entries are claims.NORM_FLOOR_ENTRIES's
    x / sqrt(eps) (a clamp's x / eps, CLAMPED_NORM_FLOOR_ENTRIES), of the input's scale (`hqx`, the input's mean
    square; centred for a layer norm). Not wired into the graph-level bridge: graph-level soundness of a floor-bound
    norm's gain gradient is open. -/
theorem param_activation_norm_floor_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "norm")
    (hfb : op.floorBound = true) (a : Assumptions) (x : Exp) (xr : List Exp) (g f : Exp) (s : Effects) (m : Exp)
    (s' : Effects) (mean : Option Exp) (hm : broadcastMeanOf op a = pure mean)
    (h : (paramActivation op (x :: xr) a f).run s = .ok (m, s'))
    (q qg qx n qm : ℝ → ℝ) (hg : Upper A r qg g) (hqx : Upper A r qx x)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut)) (hqm : OptScale A r qm mean)
    (h0 : Nonneg qg ∧ Nonneg qx ∧ Nonneg qm) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * ((if initCoherent op a = true then n N ^ 2 else n N ^ 2 * qm N + n N) *
      qx N))) : Upper A r q (g.add m) :=
  param_activation_norm_sound hr op hk a (Exp.one.add x) (x :: xr)
    (by cases hcl : op.clamp <;> simp [normEntries, hfb, hcl, nth, need, NORM_FLOOR_ENTRIES, CLAMPED_NORM_FLOOR_ENTRIES,
      Claim.exponent, Claim.termValue]) g f s m s' mean hm h
    q qg qx n qm hg (upper_of_val_eq hqx (by simp)) hn hqm h0 K hid


/-- A lerp weight or a normalised residual's step: its gradient is the residual factor times Σ_c dy_c (b_c - a_c)
    (the factor is one for lerp; claims.GAIN_PARAM_GRADIENT with x = max(a, b): ms(b - a) ≤ 2 (ms a + ms b)). -/
theorem param_activation_lerp_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo)
    (hk : op.kind = "lerp" ∨ op.kind = "residual") (a : Assumptions)
    (x y : Exp) (xr : List Exp) (g f : Exp) (s : Effects) (m : Exp) (s' : Effects) (mean : Option Exp)
    (hm : broadcastMeanOf op a = pure mean) (h : (paramActivation op (x :: y :: xr) a f).run s = .ok (m, s'))
    (q qg qa qb qf n qm : ℝ → ℝ) (hg : Upper A r qg g) (ha : Upper A r qa x) (hb : Upper A r qb y)
    (hf : Upper A r qf f) (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (op.outputSize.sub op.paramFanOut))
    (hqm : OptScale A r qm mean) (h0 : Nonneg qg ∧ Nonneg qa ∧ Nonneg qb ∧ Nonneg qf ∧ Nonneg qm) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * ((if initCoherent op a = true then n N ^ 2 else n N ^ 2 * qm N + n N) *
      (qa N + qb N)) * if op.kind = "residual" then qf N else 1)) : Upper A r q (g.add m) := by
  have nn : Nonneg n := count_nonneg hn
  have nn2 : Nonneg (fun N => n N ^ 2) := fun N _ => sq_nonneg _
  have hab : Upper A r (fun N => qa N + qb N) (x.max y) := upper_max2 hr ha hb (fun N _ => le_refl _)
  have nab : Nonneg (fun N => qa N + qb N) := fun N hN => add_nonneg (h0.2.1 N hN) (h0.2.2.1 N hN)
  have nu0 : Nonneg (fun N => n N ^ 2 * (qa N + qb N)) := nonneg_mul nn2 nab
  have nu1 : Nonneg (fun N => n N * (qa N + qb N)) := nonneg_mul nn nab
  have nb : Nonneg (fun N => n N ^ 2 * (qa N + qb N) * qm N + n N * (qa N + qb N)) :=
    fun N hN => add_nonneg (mul_nonneg (nu0 N hN) (h0.2.2.2.2 N hN)) (nu1 N hN)
  have nL : Nonneg (fun N => qg N * (n N ^ 2 * (qa N + qb N) * qm N + n N * (qa N + qb N))) := nonneg_mul h0.1 nb
  have hpn := upper_mul (upper_count_half hn) hab nn nab
  have hpc := upper_mul (upper_count hn) hab nn2 nab
  by_cases hi : initCoherent op a = true
  · rcases hk with hk | hk <;>
    simp [paramActivation, hk, hm, hi, nth, need, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT,
      Gen.paramActivationRules, maxList] at h <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    · exact upper_identical_copies hg (upper_of_val_eq hpc (by simp)) h0.1 nu0 K
        (fun N hN => by simpa [hi, hk] using hid N hN)
    · exact upper_of_single (upper_of_val_eq (upper_mul (upper_mul hg (upper_of_val_eq
        (f := ((one.add (op.outputSize.sub op.paramFanOut)).add (x.max y)).add one) hpc (by simp)) h0.1 nu0) hf
        (nonneg_mul h0.1 nu0) h0.2.2.2.1) (by simp; ring)) K (fun N hN => by simpa [hi, hk] using hid N hN)
        (nonneg_mul (nonneg_mul h0.1 nu0) h0.2.2.2.1)
  replace hid : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * ((n N ^ 2 * qm N + n N) * (qa N + qb N)) *
      if op.kind = "residual" then qf N else 1) := fun N hN => by simpa [hi] using hid N hN
  have hid' : ∀ N : ℝ, 1 ≤ N → q N ≤ K * (qg N * (n N ^ 2 * (qa N + qb N) * qm N + n N * (qa N + qb N)) *
      if op.kind = "residual" then qf N else 1) := fun N hN => (hid N hN).trans_eq (by ring_nf)
  rcases hk with hk | hk <;>
  simp [paramActivation, hk, hm, hi, nth, need, Claim.exponent, Claim.termValue, GAIN_PARAM_GRADIENT,
    Gen.paramActivationRules, maxList] at h
  · cases mean with
    | none =>
      simp at h
      obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
      exact upper_of_single (upper_mul hg (upper_pick hr hpc (upper_of_val_eq hpn (by simp)) hqm nu0 h0.2.2.2.2 nu1)
        h0.1 nb) K (fun N hN => (hid' N hN).trans_eq (by simp [hk])) nL
    | some mm =>
      simp at h
      obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
      exact upper_of_single (upper_mul hg (upper_pick hr (upper_of_val_eq hpc (by simp))
        (upper_of_val_eq hpn (by simp)) hqm nu0 h0.2.2.2.2 nu1) h0.1 nb) K
        (fun N hN => (hid' N hN).trans_eq (by simp [hk])) nL
  · cases mean with
    | none =>
      simp at h
      obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
      exact upper_of_single (upper_of_val_eq (upper_mul (upper_mul hg (upper_pick hr hpc
        (upper_of_val_eq (f := ((one.add (smul 2⁻¹ (op.outputSize.sub op.paramFanOut))).add (x.max y)).add one) hpn (by simp)) hqm nu0 h0.2.2.2.2 nu1) h0.1 nb) hf nL h0.2.2.2.1) (by simp; ring)) K
        (fun N hN => (hid' N hN).trans_eq (by simp [hk])) (nonneg_mul nL h0.2.2.2.1)
    | some mm =>
      simp at h
      obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
      exact upper_of_single (upper_of_val_eq (upper_mul (upper_mul hg (upper_pick hr (upper_of_val_eq (f := ((one.add (op.outputSize.sub op.paramFanOut)).add (x.max y)).add one) hpc (by simp))
        (upper_of_val_eq (f := ((one.add (smul 2⁻¹ (op.outputSize.sub op.paramFanOut))).add (x.max y)).add one) hpn (by simp)) hqm nu0 h0.2.2.2.2 nu1) h0.1 nb) hf nL h0.2.2.2.1) (by simp; ring)) K
        (fun N hN => (hid' N hN).trans_eq (by simp [hk])) (nonneg_mul nL h0.2.2.2.1)

end TensorEngine.Rules
