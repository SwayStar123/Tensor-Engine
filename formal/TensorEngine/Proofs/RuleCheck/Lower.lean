/- Lower bounds on the forward scales: the engine reads a forward exponent as EXACT (a norm's delta divides by its input's
   scale, `ctx.exact`), which upper-bound propagation does not justify. Here the forward exponents the evaluator
   computes are shown to be attained (`Lower`: q(N) ≥ c N^(2 val e), c > 0) op by op, from the Positivity area's
   lower-bound claims (rms_norm_output_lower, the ReLU's half second moment of a symmetric input, the exact linear
   identity at init, non-cancellation of a sum), and through the whole sweep (`sweep_lower_sound`). That gives the
   norm's delta bridge its hypothesis (`DeltaHyp.normRms` in ChannelBridge.lean takes `Lower` of the input at
   `ctx.exact`), and `evaluate_sound_lower` combines the two passes. A term that is a max of several (bias, add)
   is attained when one of them dominates on every axis (a computable side condition). -/
import TensorEngine.Proofs.RuleCheck.LowerRule
import TensorEngine.Proofs.RuleCheck.Sweep

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### per op: the forward exponent is attained -/

theorem forward_linear_init_lower (op : OpInfo) (hk : op.kind = "linear") (x σ k : Exp) (rest : List Exp)
    (μ g : Option Exp) (ctx : Ctx) (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy s2 qx kk n : ℝ → ℝ) (hs2 : Lower A r s2 σ) (hx : Lower A r qx x) (hkk : Lower A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r (fans op).1)
    (hid : ∀ N : ℝ, 1 ≤ N → qy N = kk N * s2 N * (n N * qx N)) :
    ∀ m, maxList ts = some m → Lower A r qy m := by
  have heq : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s
      = (LINEAR_INIT_FORWARD.exponent [("sigma", σ), ("fan_in", (fans op).1), ("x", x), ("factor", k)]).run s := by
    simp [forwardPrim, hk, hf, hcoh, nth, need, ctxFactor]
  rw [heq] at h
  simp [Claim.exponent, Claim.termValue, LINEAR_INIT_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  have hl := lower_mul (lower_mul hkk hs2) (lower_mul (lower_size hn) hx)
  refine lower_of_le (lower_of_val_eq hl ?_) one_pos (fun N hN => by rw [one_mul, hid N hN])
  simp
  ring

theorem forward_bias_zero_lower (op : OpInfo) (hk : op.kind = "bias") (x gr : Exp) (rest : List Exp)
    (μ : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨none, μ, some gr⟩) ctx).run s = .ok (ts, s'))
    (hle : gr.le x = true) (qy qx : ℝ → ℝ) (hx : Lower A r qx x) (c : ℝ) (hc : 0 < c)
    (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qy N) :
    ∀ m, maxList ts = some m → Lower A r qy m := by
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, ADD_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  refine lower_of_le (lower_of_val_eq hx ?_) hc hid
  have := val_max_of_le (A := A) (r := r) (a := one.add x) (b := one.add gr) ?_
  · simpa using this
  · rw [le_true_iff] at hle ⊢
    intro y
    simpa using hle y

theorem forward_act_relu_lower (op : OpInfo) (hk : op.kind = "act") (hf : op.fn = "relu") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Lower A r qx x) (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qy N) :
    ∀ m, maxList ts = some m → Lower A r qy m := by
  simp [forwardPrim, hk, hf, nth, need, Claim.exponent, Claim.termValue, ACT_RELU_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  exact lower_of_le (lower_of_val_eq hx (by simp)) hc hid

theorem forward_norm_rms_lower (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (x σ : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy qg : ℝ → ℝ) (hg : Lower A r qg σ) (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qg N ≤ qy N) :
    ∀ m, maxList ts = some m → Lower A r qy m := by
  simp [forwardPrim, hk, hl, normOutput, l2Shift, need, nth, Claim.exponent, Claim.termValue, RMS_NORM_OUTPUT] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  exact lower_of_le (lower_of_val_eq hg (by simp)) hc hid

/-- `forward` of any norm (rms or l2, with or without a gain): its output scale g (`normOutput`) is attained
    (claims.rms_norm_output_lower / l2_norm_output_lower, `hid`). -/
theorem forward_norm_lower (op : OpInfo) (hk : op.kind = "norm") (p : Option ParamScales) (g : Exp)
    (hno : normOutput op p = pure g) (x : Exp) (rest : List Exp) (ctx : Ctx) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qg : ℝ → ℝ) (hg : Lower A r qg g) (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qg N ≤ qy N) :
    ∀ m, maxList ts = some m → Lower A r qy m := by
  simp [forwardPrim, hk, hno, nth, need] at h
  cases hl : (l2Shift op).run s with
  | error e => simp [hl] at h
  | ok v =>
    simp [hl] at h
    obtain ⟨rfl, -⟩ := h
    intro m hm
    simp [maxList] at hm
    subst hm
    exact lower_of_le hg hc hid

theorem forward_stream_lower (op : OpInfo) (hk : op.kind = "stream") (x : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (qy qx : ℝ → ℝ) (hx : Lower A r qx x) (hid : ∀ N : ℝ, 1 ≤ N → qy N = qx N) :
    ∀ m, maxList ts = some m → Lower A r qy m := by
  simp [forwardPrim, hk, nth, need] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  exact lower_of_le hx one_pos (fun N hN => by rw [hid N hN, one_mul])

theorem forward_residual_lower (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false)
    (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx : ℝ → ℝ) (hx : Lower A r qx x) (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qz N) :
    ∀ m, maxList ts = some m → Lower A r qz m := by
  simp [forwardPrim, hk, hn, hf, hd, hu, nth, need, ctxFactor, Claim.exponent, Claim.termValue, RESIDUAL_FORWARD,
    RESIDUAL_DEPTH_BOUND, requireLe] at h
  norm_num at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  exact lower_of_le (lower_of_val_eq hx (by simp)) hc hid

/-- A depth-tied residual's output is the stream plus branches added coherently: the stream's scale is attained too. -/
theorem forward_residual_tied_lower (op : OpInfo) (hk : op.kind = "residual") (hn : op.normalized = false)
    (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (ht : op.outputName ∈ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (gs : List Exp) (hgs : sumGains d "aligned" one = pure gs) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx : ℝ → ℝ) (hx : Lower A r qx x) (c : ℝ) (hc : 0 < c) (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qz N) :
    ∀ m, maxList ts = some m → Lower A r qz m := by
  rw [forward_residual_tied_run op hk hn x y k d rest p ctx ht hf hd gs hgs s] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  exact lower_of_le (lower_of_val_eq hx (by simp)) hc hid

theorem forward_gain_lower (op : OpInfo) (hk : op.kind = "gain") (x σ : Exp) (rest : List Exp)
    (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (qy qw qx : ℝ → ℝ) (hw : Lower A r qw σ) (hx : Lower A r qx x) (c : ℝ) (hc : 0 < c)
    (hid : ∀ N : ℝ, 1 ≤ N → c * (qw N * qx N) ≤ qy N) :
    ∀ m, maxList ts = some m → Lower A r qy m := by
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, GAIN_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  exact lower_of_le (lower_of_val_eq (lower_mul hw hx) (by simp)) hc hid

theorem forward_add_lower (op : OpInfo) (hk : op.kind = "add") (x y : Exp) (rest : List Exp)
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (hle : y.le x = true) (qz qx : ℝ → ℝ) (hx : Lower A r qx x) (c : ℝ) (hc : 0 < c)
    (hid : ∀ N : ℝ, 1 ≤ N → c * qx N ≤ qz N) :
    ∀ m, maxList ts = some m → Lower A r qz m := by
  simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, ADD_FORWARD] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro m hm
  simp [maxList] at hm
  subst hm
  refine lower_of_le (lower_of_val_eq hx ?_) hc hid
  have := val_max_of_le (A := A) (r := r) (a := one.add x) (b := one.add y) ?_
  · simpa using this
  · rw [le_true_iff] at hle ⊢
    intro z
    simpa using hle z

/-! ### the bridge: per op, which lower claim -/

/-- **Local lower soundness**: given its first input's lower bound (the only one any covered rule needs), the op's
    computed forward exponent is attained. -/
theorem lowHyp_sound {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List (ℝ → ℝ)} {qOut : ℝ → ℝ}
    (hyp : LowHyp A r op p ctx qIn qOut) (xs : List Exp) (hlen : List.Forall₂ (fun _ _ => True) qIn xs)
    (hx1 : ∀ q x, qIn.head? = some q → xs.head? = some x → Lower A r q x)
    (hok : lowerOK op p xs = true) (ts : List Exp) (eff : Effects) (h : (forward op xs p ctx).run {} = .ok (ts, eff)) :
    ∀ m, maxList ts = some m → Lower A r qOut m := by
  have hng : pretrainedShape p = false := by
    have := hok
    simp only [lowerOK, Bool.and_eq_true, beq_iff_eq] at this
    exact this.1
  have hok : lowerOKPrim op p xs = true := by
    have := hok
    simp only [lowerOK, Bool.and_eq_true] at this
    exact this.2
  rw [forward_of_noGrown hng] at h
  cases hyp with
  | linearInit hk hf hcoh hs2 hkk hn hid =>
    cases hlen with | cons _ _ =>
    exact forward_linear_init_lower _ hk _ _ _ _ _ _ _ hf hcoh _ ts eff h _ _ _ _ _ hs2 (hx1 _ _ rfl rfl) hkk hn hid
  | biasZero hk c hc hid =>
    cases hlen with | cons _ _ =>
    have hadd : (op.kind == "add") = false := by rw [hk]; decide
    simp [lowerOKPrim, hadd, hk, biasOK] at hok
    exact forward_bias_zero_lower _ hk _ _ _ _ _ _ ts eff h hok _ _ (hx1 _ _ rfl rfl) c hc hid
  | actRelu hk hf c hc hid =>
    cases hlen with | cons _ _ =>
    exact forward_act_relu_lower _ hk hf _ _ _ _ _ ts eff h _ _ (hx1 _ _ rfl rfl) c hc hid
  | normRms hk hl hg c hc hid =>
    cases hlen with | cons _ _ =>
    exact forward_norm_rms_lower _ hk hl _ _ _ _ _ _ _ ts eff h _ _ hg c hc hid
  | norm hk hno hg c hc hid =>
    cases hlen with | cons _ _ =>
    exact forward_norm_lower _ hk _ _ hno _ _ _ _ ts eff h _ _ hg c hc hid
  | stream hk hid =>
    cases hlen with | cons _ _ =>
    exact forward_stream_lower _ hk _ _ _ _ _ ts eff h _ _ (hx1 _ _ rfl rfl) hid
  | residual hk hn hu hf hd c hc hid =>
    cases hlen with | cons _ hlen => cases hlen with | cons _ _ =>
    exact forward_residual_lower _ hk hn _ _ _ _ _ _ _ hu hf hd _ ts eff h _ _ (hx1 _ _ rfl rfl) c hc hid
  | residualTied hk hn ht hf hd hgs c hc hid =>
    cases hlen with | cons _ hlen => cases hlen with | cons _ _ =>
    exact forward_residual_tied_lower _ hk hn _ _ _ _ _ _ _ ht hf hd _ hgs _ ts eff h _ _ (hx1 _ _ rfl rfl) c hc hid
  | gain hk hw c hc hid =>
    cases hlen with | cons _ _ =>
    exact forward_gain_lower _ hk _ _ _ _ _ _ _ ts eff h _ _ _ hw (hx1 _ _ rfl rfl) c hc hid
  | add hk c hc hid =>
    cases hlen with | cons _ hlen => cases hlen with | cons _ _ =>
    have hbias : (op.kind == "bias") = false := by rw [hk]; decide
    simp [lowerOKPrim, hbias, hk, addOK] at hok
    exact forward_add_lower _ hk _ _ _ _ _ _ ts eff h hok _ _ (hx1 _ _ rfl rfl) c hc hid

/-! ### through the sweep -/

theorem nodeRun_forward {sp : Split} {strict : Bool} {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {vs : List ChangeVal}
    {f : Exp} {tS tL tP tG : List Exp} (hsp : sp = {}) (h : nodeRun strict sp op p ctx vs = some (f, tS, tL, tP, tG)) :
    ∃ ts eff, (forward op (vs.map (·.1)) p ctx).run {} = .ok (ts, eff) ∧ maxList ts = some f := by
  simp only [nodeRun, hsp, splitForward_nil] at h
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error e => rw [hf] at h; cases h
  | ok fr =>
    obtain ⟨fts, fe⟩ := fr
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2)) p ctx).run {} with
    | error e => rw [hf, hd] at h; cases h
    | ok dr =>
      obtain ⟨⟨tS', tL', tP', tG'⟩, de⟩ := dr
      rw [hf, hd] at h
      simp only at h
      split_ifs at h
      cases hm : maxList fts with
      | none => rw [hm] at h; cases h
      | some f' =>
        rw [hm] at h
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, -⟩ := h
        exact ⟨fts, fe, rfl, hm⟩

/-- The sweep only appends to the values. -/
theorem fold_prefix (strict : Bool) (S : Streams) : ∀ (rest : List GOp) (env : List ChangeVal) (U : Streams)
    (vals : List ChangeVal) (V : Streams), rest.foldlM (sweepOp strict S) (env, U) = some (vals, V) → env <+: vals := by
  intro rest
  induction rest with
  | nil => intro env U vals V h; simp at h; obtain ⟨rfl, -⟩ := h; exact List.prefix_refl _
  | cons o rest ih =>
    intro env U vals V h
    rw [List.foldlM_cons] at h
    cases hst : sweepOp strict S (env, U) o with
    | none => simp [hst] at h
    | some st =>
      obtain ⟨env', U'⟩ := st
      simp only [hst, Option.bind_eq_bind, Option.bind_some] at h
      obtain ⟨vs, f, tS, tL, tP, tG, -, -, hcase⟩ := sweepOp_ok hst
      have hpre : ∃ v : ChangeVal, env' = env ++ [v] := by
        cases hs : o.stream with
        | none => rw [hs] at hcase; dsimp only at hcase; exact ⟨_, (Prod.mk.inj hcase).1⟩
        | some s => rw [hs] at hcase; dsimp only at hcase; exact ⟨_, (Prod.mk.inj hcase).1⟩
      obtain ⟨v, rfl⟩ := hpre
      exact (List.prefix_append env _).trans (ih _ U' vals V h)

/-- **The forward exponents of the sweep are attained**, on a set P of tensors closed under first inputs (each op with
    its output in P has its first input in P): every computed forward exponent there is, up to a constant, a lower
    bound of the real second moment, given the inputs', each such op's lower claim (`LowHyp`) and the dominance checks
    (`lowerOK`, on the computed inputs). Ops producing P have no forward split. Any sweep. -/
theorem fold_lower (P : Nat → Bool) (qF : Nat → ℝ → ℝ) (strict : Bool) (S : Streams) :
    ∀ (rest : List GOp) (env : List ChangeVal) (U : Streams) (vals : List ChangeVal) (V : Streams),
      rest.foldlM (sweepOp strict S) (env, U) = some (vals, V) →
      (∀ k (hk : k < rest.length), P (env.length + k) = true → rest[k].split = {}) →
      (∀ i (hi : i < env.length), P i = true → Lower A r (qF i) env[i].1) →
      (∀ k (hk : k < rest.length), P (env.length + k) = true →
        LowHyp A r rest[k].op rest[k].p rest[k].ctx (rest[k].inputs.map qF) (qF (env.length + k)) ∧
        ∀ i, rest[k].inputs.head? = some i → P i = true) →
      (∀ k (hk : k < rest.length) (vs : List ChangeVal), P (env.length + k) = true →
        rest[k].inputs.mapM (vals[·]?) = some vs → lowerOK rest[k].op rest[k].p (vs.map (·.1)) = true) →
      ∀ i (hi : i < vals.length), P i = true → Lower A r (qF i) vals[i].1 := by
  intro rest
  induction rest with
  | nil =>
    intro env U vals V h _ henv _ _
    simp at h
    obtain ⟨rfl, -⟩ := h
    exact henv
  | cons o rest ih =>
    intro env U vals V h hsplit henv hnode hok
    rw [List.foldlM_cons] at h
    cases hst : sweepOp strict S (env, U) o with
    | none => simp [hst] at h
    | some st =>
      obtain ⟨env', U'⟩ := st
      simp only [hst, Option.bind_eq_bind, Option.bind_some] at h
      obtain ⟨vs, f, tS, tL, tP, tG, hm, hn, hcase⟩ := sweepOp_ok hst
      have hpre : ∃ v : ChangeVal, env' = env ++ [v] ∧ v.1 = f := by
        cases hs : o.stream with
        | none => rw [hs] at hcase; dsimp only at hcase; exact ⟨_, (Prod.mk.inj hcase).1, rfl⟩
        | some s => rw [hs] at hcase; dsimp only at hcase; exact ⟨_, (Prod.mk.inj hcase).1, rfl⟩
      obtain ⟨v, rfl, hv1⟩ := hpre
      -- the inputs as read in the final values are those read here (an earlier prefix)
      have hpref : ∀ (ins : List Nat) (ws : List ChangeVal), ins.mapM (env[·]?) = some ws →
          ins.mapM (vals[·]?) = some ws := by
        have hprefix : env <+: vals := by
          exact (List.prefix_append env _).trans (fold_prefix strict S rest _ U' vals V h)
        intro ins
        induction ins with
        | nil => intro ws hw; simpa using hw
        | cons i ins ihi =>
          intro ws hw
          simp only [List.mapM_cons, Option.bind_eq_bind] at hw ⊢
          cases hi : env[i]? with
          | none => simp [hi] at hw
          | some v =>
            cases hrest : ins.mapM (env[·]?) with
            | none => simp [hi, hrest] at hw
            | some ws' =>
              simp [hi, hrest] at hw
              subst hw
              obtain ⟨t, ht⟩ := hprefix
              have hlt := (List.getElem?_eq_some_iff.mp hi).1
              rw [← ht, List.getElem?_append_left hlt, hi]
              rw [← ht] at ihi
              simp [ihi ws' hrest]
      have hL : P env.length = true → Lower A r (qF env.length) f := by
        intro hP
        obtain ⟨ts, eff, hrun, hmax⟩ := nodeRun_forward (hsplit 0 (by simp) (by simpa using hP)) hn
        have hN := hnode 0 (by simp) (by simpa using hP)
        simp only [List.getElem_cons_zero, add_zero] at hN
        have hok0 := hok 0 (by simp) vs (by simpa using hP) (hpref _ _ hm)
        simp only [List.getElem_cons_zero] at hok0
        have hlen : List.Forall₂ (fun _ _ => True) (o.inputs.map qF) (vs.map (·.1)) :=
          List.forall₂_map_left_iff.mpr (List.forall₂_map_right_iff.mpr
            (mapM_getElem_forall₂V (fun (_ : Nat) (_ : ChangeVal) => True) env id (fun _ _ => trivial)
              o.inputs vs hm |> fun h' => by simpa using h'))
        refine lowHyp_sound hN.1 (vs.map (·.1)) hlen (fun q x hq hx => ?_) hok0 ts eff hrun f hmax
        cases hi : o.inputs with
        | nil => rw [hi] at hq; simp at hq
        | cons i0 ins =>
          rw [hi] at hq hm
          simp only [List.map_cons, List.head?_cons, Option.some.injEq] at hq
          subst hq
          simp only [List.mapM_cons, Option.bind_eq_bind] at hm
          cases h0 : env[i0]? with
          | none => simp [h0] at hm
          | some v0 =>
            cases hr : ins.mapM (env[·]?) with
            | none => simp [h0, hr] at hm
            | some ws =>
              simp [h0, hr] at hm
              subst hm
              simp only [List.map_cons, List.head?_cons, Option.some.injEq] at hx
              subst hx
              obtain ⟨hlt, hv0⟩ := List.getElem?_eq_some_iff.mp h0
              have := henv i0 hlt (hN.2 i0 (by rw [hi]; rfl))
              rw [hv0] at this
              exact this
      refine ih (env ++ [v]) U' vals V h ?_ ?_ ?_ ?_
      · intro k hk hP
        have := hsplit (k + 1) (by simp; omega)
          (by simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using hP)
        simpa only [List.getElem_cons_succ] using this
      · intro i hi hP
        simp only [List.length_append, List.length_singleton] at hi
        by_cases hlt : i < env.length
        · rw [List.getElem_append_left hlt]; exact henv i hlt hP
        · have hi' : i = env.length := by omega
          subst hi'
          simpa [hv1] using hL hP
      · intro k hk hP
        have := hnode (k + 1) (by simp; omega) (by simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using hP)
        simp only [List.getElem_cons_succ] at this
        simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this
      · intro k hk ws hP hws
        have := hok (k + 1) (by simp; omega) ws
          (by simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using hP)
        simpa using this hws

/-- **`evaluate`'s propagation with the norms' deltas.** As `evaluate_sound`, with each op's change hypotheses allowed
    to use lower bounds of the forward scales on a set P of tensors (a norm's delta needs its input's scale from
    below at `ctx.exact`, `DeltaHyp.normRms`; P: the norms' inputs, closed under first inputs), which the forward
    pass gives (`fold_lower`, from the lower claims `LowHyp` of the ops producing P and the computed dominance checks
    `lowerOK`, with no forward split on those ops). Concludes both: every computed exponent bounds its real quantity
    from above, and the computed forward exponents of P are attained. -/
theorem evaluate_sound_lower (hr : ∀ a, 0 ≤ r a) (P : Nat → Bool) (q : Nat → ChangeQ) (ops : List GOp) (nIn : Nat)
    (vals : List ChangeVal) (S : Streams) (k : Nat)
    (h : evaluateStreams true ops (inputVals nIn) MAX_STREAM_ITERATIONS [] 0 = some (vals, S, true, k))
    (hsplit : ∀ j (hj : j < ops.length), P (nIn + j) = true → ops[j].split = {})
    (hin : ∀ i, i < nIn → ChangeR A r (q i) (Exp.one, none, none, none, none) ∧ (P i = true → Lower A r (q i).1 Exp.one))
    (hlow : ∀ j (hj : j < ops.length), P (nIn + j) = true →
      LowHyp A r ops[j].op ops[j].p ops[j].ctx (ops[j].inputs.map fun i => (q i).1) (q (nIn + j)).1 ∧
      ∀ i, ops[j].inputs.head? = some i → P i = true)
    (hok : ∀ j (hj : j < ops.length) (vs : List ChangeVal), P (nIn + j) = true →
      ops[j].inputs.mapM (vals[·]?) = some vs → lowerOK ops[j].op ops[j].p (vs.map (·.1)) = true)
    (hnode : ∀ j (hj : j < ops.length), (∀ i (hi : i < vals.length), P i = true → Lower A r (q i).1 vals[i].1) →
      NodeHyp A r ops[j] (ops[j].inputs.map q) (q (nIn + j))) :
    (∀ i (hi : i < vals.length), ChangeR A r (q i) vals[i]) ∧
      ∀ i (hi : i < vals.length), P i = true → Lower A r (q i).1 vals[i].1 := by
  obtain ⟨hfix, -⟩ := evaluateStreams_fixed true ops (inputVals nIn) _ [] 0 vals S k h
  have hL : ∀ i (hi : i < vals.length), P i = true → Lower A r (q i).1 vals[i].1 :=
    fold_lower P (fun i => (q i).1) true S ops (inputVals nIn) S vals S hfix
      (fun j hj hP => hsplit j hj (by simpa [inputVals] using hP))
      (fun i hi hP => by
        simp only [inputVals, List.length_replicate] at hi
        simpa [inputVals] using (hin i hi).2 hP)
      (fun j hj hP => by simpa [inputVals, Function.comp_def] using hlow j hj (by simpa [inputVals] using hP))
      (fun j hj vs hP => hok j hj vs (by simpa [inputVals] using hP))
  refine ⟨sweep_fixed_point_sound hr q ops (inputVals nIn) vals S hfix (fun i hi => ?_) (fun j hj => ?_), hL⟩
  · simp only [inputVals, List.length_replicate] at hi
    simpa [inputVals] using (hin i hi).1
  · simpa [inputVals] using hnode j hj hL

end TensorEngine.Rules
