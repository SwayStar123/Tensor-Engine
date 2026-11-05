/- Soundness of the remaining per-op rules: the update gains of every structure (`update_gains`), the linear map's
   delta in every channel and for every update structure, the linear map's backward at init scale and for
   non-aligned structures, the normalised residual's delta and backward, the softmax delta, and the backward of the
   shape ops. -/
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.ScaleRule

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### the update gains (`rules.update_gains`), one lemma per structure -/

/-- "aligned" (claims.ALIGNED_UPDATE_ACTION): the gain is fan_in (squared gain Gq ≤ K n²). -/
theorem updateGains_aligned_sound (fi fo pos : Exp) (rk : Option RankSetting) (gs : List Exp) (s s' : Effects)
    (h : (updateGains fi fo "aligned" pos rk).run s = .ok (gs, s')) (Gq n : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → Gq N ≤ K * n N ^ 2) :
    UpperSum A r Gq gs := by
  simp [updateGains, ALIGNED_UPDATE_ACTION, Claim.coef] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact upperSum_single (upper_of_val_eq (upper_of_single (upper_count hn) K (fun N hN => hid N hN)
    (fun N _ => sq_nonneg _)) (by simp))

/-- "independent" (claims.INDEPENDENT_UPDATE_ACTION): a CLT sum, Gq ≤ K n. -/
theorem updateGains_independent_sound (fi fo pos : Exp) (rk : Option RankSetting) (gs : List Exp) (s s' : Effects)
    (h : (updateGains fi fo "independent" pos rk).run s = .ok (gs, s')) (Gq n : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → Gq N ≤ K * n N) :
    UpperSum A r Gq gs := by
  simp [updateGains, INDEPENDENT_UPDATE_ACTION, Claim.coef] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  exact upperSum_single (upper_of_val_eq (upper_of_single (upper_count_half hn) K hid (count_nonneg hn)) (by simp))

/-- "sign" (claims.SIGN_UPDATE_COHERENCE, Stein's lemma): n² μ² + n (1 - μ²) with μ² ~ 1/P_eff: Gq ≤ K (n²/P + n)
    (P = N^positions, read with a lower bound: it divides). -/
theorem updateGains_sign_sound (hr : ∀ a, 0 ≤ r a) (fi fo pos : Exp) (rk : Option RankSetting) (gs : List Exp)
    (s s' : Effects) (h : (updateGains fi fo "sign" pos rk).run s = .ok (gs, s')) (Gq n P : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) (hP : ∀ N : ℝ, 1 ≤ N → P N = N ^ val A r pos) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → Gq N ≤ K * (n N ^ 2 / P N + n N)) : UpperSum A r Gq gs := by
  have heq : (updateGains fi fo "sign" pos rk).run s
      = (prune <$> SIGN_UPDATE_COHERENCE.exponent [("fan_in", fi), ("positions", pos)]).run s := by
    simp [updateGains]
  rw [heq] at h
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "fan_in" then (fun N => n N ^ 2) else (fun N => P N ^ 2)
  refine upperSum_prune hr (exponent_sound _ _ ts0 s s' h0' Q ?_ ?_ Gq ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩)
  · intro _ _ p _ N _; simp only [Q]; split_ifs <;> exact sq_nonneg _
  · simp only [SIGN_UPDATE_COHERENCE, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false,
      forall_eq_or_imp, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨⟨upper_count hn, fun _ => lower_count hP⟩, upper_count hn⟩
  · have hn0 : 0 ≤ n N := count_nonneg hn N hN
    have hP0 : 0 < P N := by rw [hP N hN]; exact Real.rpow_pos_of_pos (by linarith) _
    have hA : (P N ^ 2) ^ (-1 / 2 : ℝ) = (P N)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hP0.le]; norm_num; exact Real.rpow_neg_one _
    have hB : (n N ^ 2) ^ (2⁻¹ : ℝ) = n N := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hn0]; norm_num
    congr 1
    simp [claimSum, termProd, SIGN_UPDATE_COHERENCE, Q]
    rw [hA, hB]
    ring

theorem termProd_eq_zero' (Q : String → ℝ → ℝ) (N : ℝ) (t : List (String × Rat)) (p : String × Rat) (hp : p ∈ t)
    (hne : p.2 ≠ 0) (hz : Q p.1 N = 0) : termProd Q N t = 0 := by
  unfold termProd
  apply List.prod_eq_zero
  refine List.mem_map.mpr ⟨p, hp, ?_⟩
  rw [hz, Real.zero_rpow]
  exact_mod_cast hne

theorem upper_one (c : ℝ) : Upper A r (fun _ => c) one := ⟨c, fun N _ => by simp [val]⟩

/-- "flat" (claims.FLAT_UPDATE_ACTION, Muon): a flat spectrum over r = min(fan_in, fan_out) directions, and over the
    rank cap R when there is one: Gq ≤ K (n²/r + n²/R). The ranks divide, so they are read with LOWER bounds
    (`hrq`: r ≥ N^min(fi, fo), true for r = min(n_in, n_out) since N^min ≤ both; `hRq`: the cap). An absent cap
    (no limit) is the zero quantity of the dropped term. -/
theorem updateGains_flat_sound (hr : ∀ a, 0 ≤ r a) (fi fo pos : Exp) (rk : Option Exp) (gs : List Exp)
    (s s' : Effects) (h : (updateGains fi fo "flat" pos (rk.map .cap)).run s = .ok (gs, s')) (Gq n rq Rq : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) (hrq : Lower A r (fun N => rq N ^ 2) (fi.min fo))
    (hRq : ∀ R, rk = some R → Lower A r (fun N => Rq N ^ 2) R) (hrpos : ∀ N : ℝ, 1 ≤ N → 0 < rq N)
    (hRpos : ∀ N : ℝ, 1 ≤ N → 0 < Rq N) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → Gq N ≤ K * (n N ^ 2 / rq N + (if rk.isSome then n N ^ 2 / Rq N else 0))) :
    UpperSum A r Gq gs := by
  have heq : (updateGains fi fo "flat" pos (rk.map .cap)).run s
      = (prune <$> FLAT_UPDATE_ACTION.present [("update", some one), ("fan_in", some fi),
          ("rank", some (fi.min fo)), ("cap", rk), ("x", some one)]).run s := by
    cases rk <;> simp [updateGains, flatCapped]
  rw [heq] at h
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  refine upperSum_prune hr ?_
  let Q : String → ℝ → ℝ := fun nm => if nm = "fan_in" then (fun N => n N ^ 2) else if nm = "rank" then
    (fun N => rq N ^ 2) else if nm = "cap" then (if rk.isSome then (fun N => Rq N ^ 2) else fun _ => 0)
    else fun _ => 1
  refine present_sound _ _ ts0 s s' h0' Q ?_ ?_ ?_ Gq ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
  · intro _ _ p _ N _; simp only [Q]; split_ifs <;> first | exact sq_nonneg _ | exact le_refl _ | exact zero_le_one
  · cases rk with
    | none =>
      simp only [FLAT_UPDATE_ACTION, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false,
        forall_eq_or_imp, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
      simp
      constructorm* _ ∧ _
      all_goals (first | exact upper_one 1 | exact upper_count hn | exact fun _ => hrq | exact hrq | exact fun _ => hRq _ rfl | exact hRq _ rfl)
    | some R =>
      simp only [FLAT_UPDATE_ACTION, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false,
        forall_eq_or_imp, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
      simp
      constructorm* _ ∧ _
      all_goals (first | exact upper_one 1 | exact upper_count hn | exact fun _ => hrq | exact hrq | exact fun _ => hRq _ rfl | exact hRq _ rfl)
  · intro t ht hd N hN
    cases rk with
    | some R =>
      exfalso
      simp [FLAT_UPDATE_ACTION] at ht
      rcases ht with rfl | rfl <;> simp at hd
    | none =>
      simp [FLAT_UPDATE_ACTION] at ht
      rcases ht with rfl | rfl
      · simp at hd
      · exact termProd_eq_zero' Q N _ ("cap", -1 / 2) (by simp) (by norm_num) (by simp [Q])
  · have hn0 : 0 ≤ n N := count_nonneg hn N hN
    have hr0 := hrpos N hN
    have hR0 := hRpos N hN
    have hA : (rq N ^ 2) ^ (-1 / 2 : ℝ) = (rq N)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hr0.le]; norm_num; exact Real.rpow_neg_one _
    have hB : (Rq N ^ 2) ^ (-1 / 2 : ℝ) = (Rq N)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hR0.le]; norm_num; exact Real.rpow_neg_one _
    congr 1
    cases rk with
    | none => simp [claimSum, termProd, FLAT_UPDATE_ACTION, Q, hA]; ring
    | some R => simp [claimSum, termProd, FLAT_UPDATE_ACTION, Q, hA, hB]; ring

/-- "flat" at an exact rank (`RankSetting.exact`, `assumptions.ExactRank`: the shared rank reading's r, not re-minned
    with the fans): claims.FLAT_UPDATE_ACTION's rank term alone, Gq ≤ K n²/rq. The model's rank scale rq divides, so
    it is read with a LOWER bound (`hrq`: rq ≥ c N^rank); `upperSum_flat` takes rq = N^rank. -/
theorem updateGains_flat_exact_sound (fi fo pos rank : Exp) (gs : List Exp) (s s' : Effects)
    (h : (updateGains fi fo "flat" pos (some (.exact rank))).run s = .ok (gs, s')) (Gq n rq : ℝ → ℝ)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r fi) (hrq : Lower A r (fun N => rq N ^ 2) rank)
    (hrpos : ∀ N : ℝ, 1 ≤ N → 0 < rq N) (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → Gq N ≤ K * (n N ^ 2 / rq N)) :
    UpperSum A r Gq gs := by
  have heq : (updateGains fi fo "flat" pos (some (.exact rank))).run s
      = (FLAT_UPDATE_ACTION.present [("update", some one), ("fan_in", some fi), ("rank", some rank), ("cap", none),
          ("x", some one)]).run s := by
    simp [updateGains]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "fan_in" then (fun N => n N ^ 2) else if nm = "rank" then
    (fun N => rq N ^ 2) else if nm = "cap" then (fun _ => 0) else fun _ => 1
  refine present_sound _ _ gs s s' h Q ?_ ?_ ?_ Gq ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
  · intro _ _ p _ N _; simp only [Q]; split_ifs <;> first | exact sq_nonneg _ | exact le_refl _ | exact zero_le_one
  · simp only [FLAT_UPDATE_ACTION, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false,
      forall_eq_or_imp, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    constructorm* _ ∧ _
    all_goals (first | exact upper_one 1 | exact upper_count hn | exact fun _ => hrq)
  · intro t ht hd N hN
    simp [FLAT_UPDATE_ACTION] at ht
    rcases ht with rfl | rfl
    · simp at hd
    · exact termProd_eq_zero' Q N _ ("cap", -1 / 2) (by simp) (by norm_num) (by simp [Q])
  · have hr0 := hrpos N hN
    have hA : (rq N ^ 2) ^ (-1 / 2 : ℝ) = (rq N)⁻¹ := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hr0.le]; norm_num; exact Real.rpow_neg_one _
    congr 1
    simp [claimSum, termProd, FLAT_UPDATE_ACTION, Q, hA]
    ring

end TensorEngine.Rules
