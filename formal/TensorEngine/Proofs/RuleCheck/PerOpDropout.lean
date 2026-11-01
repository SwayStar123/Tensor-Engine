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
import TensorEngine.Proofs.RuleCheck.Forward3Basic
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Proofs.RuleCheck.Present
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Delta
import TensorEngine.Rules.Forward
import TensorEngine.Proofs.RuleCheck.ModelSpec

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The noise channels the generated dropout change rule (`Gen.dropout`) masks a change in: the literals of its
    channel test. -/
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
  have hc : ¬(ctx.channel = "noise" ∨ ctx.channel = "example_noise") := by simpa [noiseChannels] using hch
  cases dx with
  | none =>
    simp [delta, hk, hf, hc, nth, need] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upperSum_nil fun N hN => by have := (hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN; linarith [hid N hN]
  | some d =>
    simp [delta, hk, hf, hc, nth, need] at h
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
  have heq : (delta op (x :: xr) (dx :: dr) p ctx).run s
      = ((match dx with
          | none => (pure [] : RuleM (List Exp))
          | some d => DROPOUT_FORWARD.exponent [("x", d), ("ratio", ρ)]) >>= fun t1 =>
        (t1 ++ ·) <$> DROPOUT_NOISE.exponent [("x", x), ("ratio", ρ)]).run s := by
    unfold dropoutNoiseChannel at hown
    split_ifs at hown with hp1 hp2
    · have hc := (Option.some.inj hown).symm
      cases dx
      · simp [delta, hk, hf, hp1, hc, nth, need, Claim.present, Claim.exponent, DROPOUT_FORWARD]
      · simp [delta, hk, hf, hp1, hc, nth, need, Claim.present, DROPOUT_FORWARD]
    · have hc := (Option.some.inj hown).symm
      cases dx
      · simp [delta, hk, hf, hp1, hp2, hc, nth, need, Claim.present, Claim.exponent, DROPOUT_FORWARD]
      · simp [delta, hk, hf, hp1, hp2, hc, nth, need, Claim.present, DROPOUT_FORWARD]
  rw [heq] at h
  obtain ⟨t1, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨t2, h3, rfl⟩ := run_map_ok _ _ _ _ _ h2
  -- the masked input noise: claims.DROPOUT_FORWARD on it
  have pass : UpperSum A r (fun N => (1 + rq N) * qdx N) t1 := by
    cases dx with
    | none =>
      cases h1
      exact upperSum_nil fun N hN => by simp [(hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN]
    | some d =>
      exact dropout_forward_exponent_upper d ρ t1 s s1 h1 _ qdx rq (hdx : Upper A r qdx d) hrq ⟨h0.2.1, h0.2.2⟩
        (fun N hN => le_refl _)
  have hq : UpperSum A r (fun N => (1 + rq N) * qdx N + rq N * qx N) (t1 ++ t2) :=
    upperSum_append pass (own t2 s1 s' h3) (fun N hN => le_refl _)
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
  have hc : ctx.channel = "noise" ∨ ctx.channel = "example_noise" := by simpa [noiseChannels] using hch
  have hno : ¬((op.per = "coordinate" ∧ ctx.channel = "noise") ∨ (op.per = "example" ∧ ctx.channel = "example_noise")) := by
    rintro (⟨hp, hc'⟩ | ⟨hp, hc'⟩) <;> exact hown (by simp [dropoutNoiseChannel, hp, hc'])
  have heq : (delta op (x :: xr) (dx :: dr) p ctx).run s
      = (match dx with
        | none => (pure [] : RuleM (List Exp))
        | some d => DROPOUT_FORWARD.exponent [("x", d), ("ratio", ρ)]).run s := by
    cases dx <;> rcases hc with hc | hc <;> by_cases hp1 : op.per = "coordinate" <;>
      by_cases hp2 : op.per = "example" <;>
      simp [delta, hk, hf, hc, hp1, hp2, nth, need, Claim.present, Claim.exponent, DROPOUT_FORWARD] at hno ⊢
  rw [heq] at h
  cases dx with
  | none =>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    exact upperSum_nil fun N hN => by
      have := (hdx : ∀ N : ℝ, 1 ≤ N → qdx N = 0) N hN
      simpa [this] using hid N hN
  | some d =>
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
    have h4 : ([some m], s1) = (out, s') := by simpa [hmax] using Except.ok.inj h
    obtain ⟨rfl, -⟩ := Prod.mk.inj h4
    exact ⟨m, rfl, upper_of_upperSum hr (dropout_forward_exponent_upper g ρ t s s1 hm qgx qg rq hg hrq h0
      (fun N hN => (hid N hN).le)) hmax⟩

end TensorEngine.Rules
