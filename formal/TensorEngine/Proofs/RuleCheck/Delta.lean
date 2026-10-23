/- Soundness of the model's delta rules (`Rules.delta`: the change of an op's output in one channel), op by op.

   An absent change (`none`: no change in this channel) is a quantity that is 0; `OptScale` reads an optional exponent
   that way. The conclusion is `UpperSum` over the rule's terms (an empty list: no change). -/
import TensorEngine.Proofs.RuleCheck.DeltaBasic
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Rules.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- `delta` of `add`: claims.ADD_BOUND, ms(dx + dy) ≤ 2 (ms(dx) + ms(dy)) for any changes (an absent one is 0). -/
theorem delta_add_sound (op : OpInfo) (hk : op.kind = "add") (x y : Exp) (xr : List Exp) (dx dy : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: y :: xr) (dx :: dy :: dr) p ctx).run s = .ok (ts, s'))
    (qz qx qy : ℝ → ℝ) (hx : OptScale A r qx dx) (hy : OptScale A r qy dy) (h0 : Nonneg qx ∧ Nonneg qy) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + qy N)) : UpperSum A r qz ts := by
  have heq : (delta op (x :: y :: xr) (dx :: dy :: dr) p ctx).run s
      = (ADD_BOUND.present [("a", dx), ("b", dy)]).run s := by simp [delta, hk, nth, need]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qy
  refine present_sound _ _ ts s s' h Q ?_ ?_ ?_ qz ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
  · simp [ADD_BOUND, Q]; exact ⟨h0.1, h0.2⟩
  · cases dx <;> cases dy <;> simp [ADD_BOUND, Scaled, lookupE, Q, OptScale] at hx hy ⊢ <;> tauto
  · cases dx <;> cases dy <;> simp [ADD_BOUND, termProd, Q, OptScale] at hx hy ⊢ <;>
      first | exact ⟨hx, hy⟩ | exact hx | exact hy | (intro N hN; simp [hx N hN]) | (intro N hN; simp [hy N hN]) | skip
  · simp [claimSum, termProd, ADD_BOUND, Q]

/-- `delta` of an activation: claims.ACT_LIPSCHITZ (claims.ACT_SOFTPLUS_LIPSCHITZ for softplus),
    ms(act(x + d) - act(x)) ≤ c² ms(d). -/
theorem delta_act_sound (op : OpInfo) (hk : op.kind = "act") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s'))
    (qz qx : ℝ → ℝ) (hx : OptScale A r qx dx) (h0 : Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * qx N) : UpperSum A r qz ts := by
  have heq : ∃ s1, ((if ["softplus", "sqrt_softplus"].contains op.fn then ACT_SOFTPLUS_LIPSCHITZ
      else ACT_LIPSCHITZ).present [("dx", dx)]).run s1 = .ok (ts, s') := by
    cases dx with
    | none => exact ⟨s, by simpa [delta, hk, nth, need] using h⟩
    | some d =>
      by_cases hb : BOUNDED_INPUT.contains op.fn = true
      · have hb' : op.fn ∈ BOUNDED_INPUT := by simpa using hb
        have : (delta op (x :: xr) (some d :: dr) p ctx).run s
            = (requireLe d Exp.one >>= fun _ => (if ["softplus", "sqrt_softplus"].contains op.fn
                then ACT_SOFTPLUS_LIPSCHITZ else ACT_LIPSCHITZ).present [("dx", some d)]).run s := by
          simp [delta, hk, nth, need, bounded, hb']
        rw [this] at h
        obtain ⟨_, s1, h1⟩ := run_bind_ok _ _ _ _ _ h
        exact ⟨s1, h1⟩
      · simp at hb
        exact ⟨s, by simpa [delta, hk, nth, need, bounded, hb] using h⟩
  obtain ⟨s1, h1⟩ := heq
  let Q : String → ℝ → ℝ := fun _ => qx
  split at h1 <;>
  · refine present_sound _ _ ts s1 s' h1 Q ?_ ?_ ?_ qz ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    · simp [ACT_LIPSCHITZ, ACT_SOFTPLUS_LIPSCHITZ, Q]; exact h0
    · cases dx <;> simp [ACT_LIPSCHITZ, ACT_SOFTPLUS_LIPSCHITZ, Scaled, lookupE, Q, OptScale] at hx ⊢; exact hx
    · cases dx <;> simp [ACT_LIPSCHITZ, ACT_SOFTPLUS_LIPSCHITZ, termProd, Q, OptScale] at hx ⊢
      intro N hN; simp [hx N hN]
    · simp [claimSum, termProd, ACT_LIPSCHITZ, ACT_SOFTPLUS_LIPSCHITZ, Q]

/-- `delta` of a bias: claims.ADD_BOUND, the change of x + b is dx + db (one step of the bias: `qmu`). -/
theorem delta_bias_sound (op : OpInfo) (hk : op.kind = "bias") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (σ mu gr : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) (some ⟨σ, mu, gr⟩) ctx).run s = .ok (ts, s'))
    (qz qx qmu : ℝ → ℝ) (hx : OptScale A r qx dx) (hmu : OptScale A r qmu mu) (h0 : Nonneg qx ∧ Nonneg qmu)
    (K : ℝ) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qx N + qmu N)) : UpperSum A r qz ts := by
  have heq : (delta op (x :: xr) (dx :: dr) (some ⟨σ, mu, gr⟩) ctx).run s
      = (ADD_BOUND.present [("a", dx), ("b", mu)]).run s := by simp [delta, hk, nth, need]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else qmu
  refine present_sound _ _ ts s s' h Q ?_ ?_ ?_ qz ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
  · simp [ADD_BOUND, Q]; exact ⟨h0.1, h0.2⟩
  · cases dx <;> cases mu <;> simp [ADD_BOUND, Scaled, lookupE, Q, OptScale] at hx hmu ⊢ <;> tauto
  · cases dx <;> cases mu <;> simp [ADD_BOUND, termProd, Q, OptScale] at hx hmu ⊢ <;>
      first | exact ⟨hx, hmu⟩ | exact hx | exact hmu | (intro N hN; simp [hx N hN]) | (intro N hN; simp [hmu N hN]) | skip
  · simp [claimSum, termProd, ADD_BOUND, Q]

set_option maxHeartbeats 2000000 in
/-- `delta` of `mul`: claims.MUL_DELTA, (a + da)(b + db) - ab = da b + a db + da db, ms ≤ 3 (…). -/
theorem delta_mul_sound (op : OpInfo) (hk : op.kind = "mul") (a b : Exp) (xr : List Exp) (da db : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (a :: b :: xr) (da :: db :: dr) p ctx).run s = .ok (ts, s'))
    (qz qa qb qda qdb : ℝ → ℝ) (ha : Upper A r qa a) (hb : Upper A r qb b) (hda : OptScale A r qda da)
    (hdb : OptScale A r qdb db) (h0 : Nonneg qa ∧ Nonneg qb ∧ Nonneg qda ∧ Nonneg qdb) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (qda N * qb N + qa N * qdb N + qda N * qdb N)) : UpperSum A r qz ts := by
  have heq : (delta op (a :: b :: xr) (da :: db :: dr) p ctx).run s
      = ((fun ts => ts.map (·.add Exp.one)) <$> MUL_DELTA.present [("a", some a), ("da", da), ("b", some b),
          ("db", db)]).run s := by
    simp [delta, hk, nth, need, productDelta]
  rw [heq] at h
  obtain ⟨ts0, h0', rfl⟩ := run_map_ok _ _ _ _ _ h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qa else if nm = "b" then qb else if nm = "da" then qda
    else if nm = "db" then qdb else fun _ => 0
  have hsum : UpperSum A r qz ts0 := by
    refine present_sound _ _ ts0 s s' h0' Q ?_ ?_ ?_ qz ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    · intro _ _ p _ N hN
      simp only [Q]
      split_ifs
      exacts [h0.1 N hN, h0.2.1 N hN, h0.2.2.1 N hN, h0.2.2.2 N hN, le_refl 0]
    · intro t ht
      refine scaled_of_inputs Q _ t (fun p hp => ?_) (fun n v hnv => ?_)
      · simp [MUL_DELTA] at ht
        rcases ht with rfl | rfl | rfl <;> simp at hp <;> rcases hp with rfl | rfl <;> norm_num
      · cases da <;> cases db <;> simp only [OptScale] at hda hdb <;> simp at hnv <;>
          rcases hnv with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> subst_vars <;> simp [Q] <;> assumption
    · intro t ht hd
      refine drop_of_absent Q _ t (fun p hp => ?_) (fun n hn N hN => ?_) hd
      · simp [MUL_DELTA] at ht
        rcases ht with rfl | rfl | rfl <;> simp at hp <;> rcases hp with rfl | rfl <;> norm_num
      · simp only [Q]
        cases da <;> cases db <;> simp only [OptScale] at hda hdb <;> split_ifs with h1 h2 h3 <;> subst_vars <;>
          first
          | exact hda N hN
          | exact hdb N hN
          | rfl
          | (simp at hn)
    · congr 1; simp [claimSum, termProd, MUL_DELTA, Q]; ring
  -- adding ONE to every term keeps its value
  obtain ⟨C, hC⟩ := hsum
  exact ⟨C, fun N hN => by simpa [Function.comp_def] using hC N hN⟩

end TensorEngine.Rules
