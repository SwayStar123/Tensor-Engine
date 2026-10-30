/- Soundness of the model's dropout rules (`Rules.forward`, `Rules.delta`, `Rules.backward` for the `dropout` op), op
   by op, in the style of `Forward.lean` / `Delta3.lean` / `Backward.lean`: if the real quantity is bounded by the
   claim's identity read at every N (hypothesis `hid`) and the inputs have the scales the model is given, then it has
   the scale the model computes.

   The quantities are second moments, the noise ratio enters as r² (a `Upper` bound of scale `ρ`, the op's factor):
   * forward (claims.DROPOUT_FORWARD): E[y²] = (1 + r²) E[x²];
   * delta in a change channel: the mean of the change passes (`keep [dx]`);
   * delta in a noise channel: the input's noise is masked as the input is (claims.DROPOUT_FORWARD on it), and the
     op's own channel adds claims.DROPOUT_NOISE's r² E[x²] at the input's trained scale;
   * backward (claims.DROPOUT_FORWARD with g for x): the rule's one entry is the max of the claim's two terms
     (it once returned both terms as a list, which `solve._backward` read as two inputs' gradients and truncated). -/
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Forward
import TensorEngine.Rules.Delta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The noise channels (`rules.NOISE_CHANNELS`) the generated dropout change rule (`Gen.dropout`) masks a change in. -/
def noiseChannels : List String := ["noise", "example_noise"]

/-- The noise channel the generated dropout change rule injects the op's own noise into: per coordinate `noise`, per
    example `example_noise` (none for any other mask granularity). -/
def dropoutNoiseChannel (op : OpInfo) : Option String :=
  if op.per = "coordinate" then some "noise" else if op.per = "example" then some "example_noise" else none

/-- `forward` of dropout: claims.DROPOUT_FORWARD, E[y²] = (1 + r²) E[x²] (`rq` is r², bounded at the factor's scale). -/
theorem forward_dropout_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "dropout") (x ρ : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (hf : ctx.factor = some ρ) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx rq : ℝ → ℝ) (hx : Upper A r qx x) (hrq : Upper A r rq ρ) (h0 : Nonneg qx ∧ Nonneg rq)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N = (1 + rq N) * qx N) : ∃ m, maxList ts = some m ∧ Upper A r qy m := by
  have heq : (forwardPrim op (x :: rest) p ctx).run s
      = (DROPOUT_FORWARD.exponent [("x", x), ("ratio", ρ)]).run s := by
    simp [forwardPrim, hk, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "x" then qx else rq
  refine exponent_sound_max hr _ (by simp [DROPOUT_FORWARD]) _ ts s s' h Q ?_ ?_ qy ?_
  · simp only [DROPOUT_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq,
      List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, h0.2⟩
  · simp only [DROPOUT_FORWARD, List.mem_cons, forall_eq_or_imp, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hx, hrq⟩
  · exact ⟨1, fun N hN => by simp [claimSum, termProd, DROPOUT_FORWARD, Q, hid N hN]; nlinarith [h0.1 N hN]⟩

/-- The exponent reading of claims.DROPOUT_FORWARD applied to a quantity of scale `d`: the result has the scale of the
    largest term, if its second moment is at most (1 + r²) times the quantity's. Used for the input's masked noise
    (delta), and the output gradient (backward). -/
theorem dropout_forward_exponent_upper (d ρ : Exp) (t : List Exp) (s s1 : Effects)
    (h : (DROPOUT_FORWARD.exponent [("x", d), ("ratio", ρ)]).run s = .ok (t, s1)) (qy qd rq : ℝ → ℝ)
    (hd : Upper A r qd d) (hrq : Upper A r rq ρ) (h0 : Nonneg qd ∧ Nonneg rq)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N ≤ (1 + rq N) * qd N) : UpperSum A r qy t := by
  let Q : String → ℝ → ℝ := fun nm => if nm = "x" then qd else rq
  refine exponent_sound _ _ t s s1 h Q ?_ ?_ _ ⟨1, fun N hN => ?_⟩
  · simp only [DROPOUT_FORWARD, List.mem_cons, List.mem_singleton, forall_eq_or_imp, forall_eq,
      List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, h0.2⟩
  · simp only [DROPOUT_FORWARD, List.mem_cons, forall_eq_or_imp, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hd, hrq⟩
  · simp [claimSum, termProd, DROPOUT_FORWARD, Q]
    nlinarith [hid N hN, h0.1 N hN]

/-- `delta` of dropout in a change channel (not a noise channel): the mean of the change passes with factor exactly 1
    (`keep [dx]`); `qz` is the mask-averaged change's mean square (the masked part is the noise channel's). -/
theorem delta_dropout_change_sound (op : OpInfo) (hk : op.kind = "dropout") (ρ : Exp) (ctx : Ctx)
    (hf : ctx.factor = some ρ) (hch : ctx.channel ∉ noiseChannels) (x : Exp) (xr : List Exp)
    (dx : Option Exp) (dr : List (Option Exp)) (p : Option ParamScales) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) (qz qdx : ℝ → ℝ)
    (hdx : OptScale A r qdx dx) (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ qdx N) : UpperSum A r qz ts := by
  cases dx with
  | none =>
    simp [delta, hk, hf, hch, nth, need, ctxFactor, keep] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upperSum_nil fun N hN => by have := (hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN; linarith [hid N hN]
  | some d =>
    simp [delta, hk, hf, hch, nth, need, ctxFactor, keep] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    obtain ⟨C, hC⟩ := (hdx : Upper A r qdx d)
    exact ⟨C, fun N hN => by simpa using (hid N hN).trans (hC N hN)⟩

theorem dropoutNoiseChannel_mem (op : OpInfo) {c : String} (h : dropoutNoiseChannel op = some c) :
    c ∈ noiseChannels := by
  unfold dropoutNoiseChannel at h
  unfold noiseChannels
  split_ifs at h <;> cases h <;> simp

/-- `delta` of dropout in the noise channel the op injects into: the input's noise is masked as the input is
    (claims.DROPOUT_FORWARD on it: second moment times 1 + r²) and the op adds claims.DROPOUT_NOISE's fresh noise
    r² E[x²] at the input's trained scale; `qz` is the output noise's mean square, bounded by K times the sum. -/
theorem delta_dropout_noise_sound (op : OpInfo) (hk : op.kind = "dropout") (ρ : Exp) (ctx : Ctx)
    (hf : ctx.factor = some ρ) (hown : dropoutNoiseChannel op = some ctx.channel)
    (x : Exp) (xr : List Exp) (dx : Option Exp) (dr : List (Option Exp)) (p : Option ParamScales) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s'))
    (qz qx qdx rq : ℝ → ℝ) (hx : Upper A r qx x) (hdx : OptScale A r qdx dx) (hrq : Upper A r rq ρ)
    (h0 : Nonneg qx ∧ Nonneg qdx ∧ Nonneg rq) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * ((1 + rq N) * qdx N + rq N * qx N)) : UpperSum A r qz ts := by
  have hmem := dropoutNoiseChannel_mem op hown
  -- the op's own noise: claims.DROPOUT_NOISE, E[nu²] = r² E[x²]
  have own : ∀ (t : List Exp) (s0 s1 : Effects), (DROPOUT_NOISE.exponent [("x", x), ("ratio", ρ)]).run s0 = .ok (t, s1) →
      UpperSum A r (fun N => rq N * qx N) t := by
    intro t s0 s1 ht
    let Q : String → ℝ → ℝ := fun nm => if nm = "x" then qx else rq
    refine exponent_sound _ _ t s0 s1 ht Q ?_ ?_ _ ⟨1, fun N hN => ?_⟩
    · simp only [DROPOUT_NOISE, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
      simp
      exact ⟨h0.1, h0.2.2⟩
    · simp only [DROPOUT_NOISE, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
      simp
      exact ⟨hx, hrq⟩
    · simp [claimSum, termProd, DROPOUT_NOISE, Q, mul_comm]
  cases dx with
  | none =>
    simp [delta, hk, hf, hown, hmem, nth, need, ctxFactor] at h
    have hz := (hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0)
    refine upperSum_of_le (own ts s s' h) K (fun N hN => ?_) (fun N hN => mul_nonneg (h0.2.2 N hN) (h0.1 N hN))
    simpa [hz N hN] using hid N hN
  | some d =>
    simp [delta, hk, hf, hown, hmem, nth, need, ctxFactor] at h
    cases h1' : (DROPOUT_FORWARD.exponent [("x", d), ("ratio", ρ)]).run s with
    | error e => rw [h1'] at h; cases h
    | ok v1 =>
    obtain ⟨t1, s1⟩ := v1
    cases h2' : (DROPOUT_NOISE.exponent [("x", x), ("ratio", ρ)]).run s1 with
    | error e =>
      have h3 : ((fun p_1 : List Exp × Effects => (t1 ++ p_1.1, p_1.2)) <$>
          (DROPOUT_NOISE.exponent [("x", x), ("ratio", ρ)]).run s1 : Except String (List Exp × Effects))
          = .ok (ts, s') := by rw [h1'] at h; exact h
      rw [h2'] at h3; cases h3
    | ok v2 =>
    obtain ⟨t2, s2⟩ := v2
    have h1 := h1'
    have h2 := h2'
    have h3 : ((fun p_1 : List Exp × Effects => (t1 ++ p_1.1, p_1.2)) <$>
        (DROPOUT_NOISE.exponent [("x", x), ("ratio", ρ)]).run s1 : Except String (List Exp × Effects))
        = .ok (ts, s') := by rw [h1'] at h; exact h
    rw [h2'] at h3
    have h4 : (t1 ++ t2, s2) = (ts, s') := Except.ok.inj h3
    obtain ⟨rfl, -⟩ := Prod.mk.inj h4
    -- the masked input noise: claims.DROPOUT_FORWARD on it
    have pass : UpperSum A r (fun N => (1 + rq N) * qdx N) t1 :=
      dropout_forward_exponent_upper d ρ t1 s s1 h1 _ qdx rq (hdx : Upper A r qdx d) hrq ⟨h0.2.1, h0.2.2⟩
        (fun N hN => le_refl _)
    have hq : UpperSum A r (fun N => (1 + rq N) * qdx N + rq N * qx N) (t1 ++ t2) :=
      upperSum_append pass (own t2 s1 s2 h2) (fun N hN => le_refl _)
    exact upperSum_of_le hq K (fun N hN => hid N hN) (fun N hN =>
      add_nonneg (mul_nonneg (by linarith [h0.2.2 N hN]) (h0.2.1 N hN)) (mul_nonneg (h0.2.2 N hN) (h0.1 N hN)))

/-- `delta` of dropout in a noise channel it does not inject into (a per-example mask in the per-coordinate channel
    or the reverse): only the input's noise passes, masked as the input is (claims.DROPOUT_FORWARD). -/
theorem delta_dropout_noise_other_sound (op : OpInfo) (hk : op.kind = "dropout") (ρ : Exp)
    (ctx : Ctx) (hf : ctx.factor = some ρ) (hch : ctx.channel ∈ noiseChannels)
    (hown : dropoutNoiseChannel op ≠ some ctx.channel) (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) (qz qdx rq : ℝ → ℝ)
    (hdx : OptScale A r qdx dx) (hrq : Upper A r rq ρ) (h0 : Nonneg qdx ∧ Nonneg rq) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * ((1 + rq N) * qdx N)) : UpperSum A r qz ts := by
  cases dx with
  | none =>
    simp [delta, hk, hf, hch, hown, nth, need, ctxFactor] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upperSum_nil fun N hN => by
      have := (hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN
      simpa [this] using hid N hN
  | some d =>
    simp [delta, hk, hf, hch, hown, nth, need, ctxFactor] at h
    exact upperSum_of_le (dropout_forward_exponent_upper d ρ ts s s' h _ qdx rq (hdx : Upper A r qdx d) hrq h0
      (fun N hN => le_refl _)) K hid (fun N hN => mul_nonneg (by linarith [h0.2 N hN]) (h0.1 N hN))

/-- `backward` of dropout: claims.DROPOUT_FORWARD with the output gradient for x, E[(m g / q)²] = (1 + r²) E[g²]
    (an identity only where the mask is independent of g: `primitives.dropout.MASK_INDEPENDENT_GRADIENT`). The rule
    returns the max of the claim's two terms for the one input (one list entry per input, as `linear`). -/
theorem backward_dropout_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "dropout") (xs : List Exp)
    (g ρ : Exp) (p : Option ParamScales) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g p (some ρ) a).run s = .ok (out, s')) (qgx qg rq : ℝ → ℝ) (hg : Upper A r qg g)
    (hrq : Upper A r rq ρ) (h0 : Nonneg qg ∧ Nonneg rq) (hid : ∀ N : ℝ, 1 ≤ N → qgx N = (1 + rq N) * qg N) :
    ∃ m, out = [some m] ∧ Upper A r qgx m := by
  simp [backward, hk, need, maxOf] at h
  cases hm : (DROPOUT_FORWARD.exponent [("x", g), ("ratio", ρ)]).run s with
  | error e => rw [hm] at h; cases h
  | ok v =>
    obtain ⟨t, s1⟩ := v
    have hlen := exponent_length DROPOUT_FORWARD _ t s s1 hm
    obtain ⟨m, hmax⟩ := maxList_some (ts := t) (by intro e; simp [e, DROPOUT_FORWARD] at hlen)
    rw [hm] at h
    trace_state
    simp only [bind, Except.bind, hmax] at h
    have h4 : ([some m], s1) = (out, s') := Except.ok.inj h
    obtain ⟨rfl, -⟩ := Prod.mk.inj h4
    exact ⟨m, rfl, upper_of_upperSum hr (dropout_forward_exponent_upper g ρ t s s1 hm qgx qg rq hg hrq h0
      (fun N hN => (hid N hN).le)) hmax⟩

end TensorEngine.Rules
