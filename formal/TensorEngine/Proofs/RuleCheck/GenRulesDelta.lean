/- The generated delta rules (`Rules/Gen.lean`) through `rules.delta` (`Rules/Delta.lean`), as the per-op change
   theorems read them: the activation's, the norm's and the linear op's. Split from `GenRules.lean` so the forward and
   backward proofs do not rebuild with the delta rule. -/
import TensorEngine.Proofs.RuleCheck.GenRules
import TensorEngine.Rules.Delta

namespace TensorEngine.Rules

open Claims

theorem except_bind_ok {ε α β : Type} {m : Except ε α} {f : α → Except ε β} {b : β} (h : (m >>= f) = .ok b) :
    ∃ a, f a = .ok b := by
  cases m with
  | error e => simp [bind, Except.bind] at h
  | ok a => exact ⟨a, h⟩

/-- The claim the generated activation delta reads for `fn`, its input read sub-Gaussian when `sg`
    (claims.ACT_SOFTPLUS_LIPSCHITZ for softplus, ACT_EXP_LIPSCHITZ for exp, ACT_EXP_SUBGAUSSIAN_CHANGE for exp on a
    sub-Gaussian input, ACT_SQRT_LIPSCHITZ for sqrt, ACT_LIPSCHITZ for the rest). -/
def actLipschitzClaim (fn : String) (sg : Bool) : Claim :=
  if ["softplus", "sqrt_softplus"].contains fn then ACT_SOFTPLUS_LIPSCHITZ
  else if fn = "exp" then (if sg then ACT_EXP_SUBGAUSSIAN_CHANGE else ACT_EXP_LIPSCHITZ)
  else if fn = "sqrt" then ACT_SQRT_LIPSCHITZ else ACT_LIPSCHITZ

/-- The generated activation delta, whenever it succeeds, is the claim of its group (`actLipschitzClaim`) on the
    input change, after the bounded-input requirement. -/
theorem delta_act_present (op : OpInfo) (hk : op.kind = "act") (x : Exp)
    (xr : List Exp) (dx : Option Exp) (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) :
    ∃ s1, ((actLipschitzClaim op.fn op.subgaussianInput).present [("dx", dx)]).run s1 = .ok (ts, s') := by
  unfold actLipschitzClaim
  cases dx with
  | none =>
    refine ⟨s, ?_⟩
    have hts : ts = [] ∧ s' = s := by
      simp [delta, hk, Gen.act, nth, need, evalCase, Claim.present] at h
      split_ifs at h <;>
        simp [Claim.exponent, ACT_LIPSCHITZ, ACT_SOFTPLUS_LIPSCHITZ, ACT_EXP_LIPSCHITZ, ACT_SQRT_LIPSCHITZ,
          ACT_EXP_SUBGAUSSIAN_CHANGE, throw, throwThe, MonadExceptOf.throw] at h <;>
        (cases h; exact ⟨rfl, rfl⟩)
    obtain ⟨rfl, rfl⟩ := hts
    split_ifs <;>
      simp [Claim.present, Claim.exponent, ACT_LIPSCHITZ, ACT_SOFTPLUS_LIPSCHITZ, ACT_EXP_LIPSCHITZ, ACT_SQRT_LIPSCHITZ,
        ACT_EXP_SUBGAUSSIAN_CHANGE] <;>
      rfl
  | some d =>
    by_cases hE : op.fn = "exp"
    · cases hsg : op.subgaussianInput <;>
        simp [delta, hk, hE, hsg, Gen.act, nth, need, evalCase, Claim.present] at h ⊢ <;>
      · obtain ⟨a, ha⟩ := except_bind_ok h
        exact ⟨a.2, by simpa [Claim.present] using ha⟩
    simp [delta, hk, hE, Gen.act, nth, need, evalCase, Claim.present] at h
    by_cases hS : op.fn = "softplus" ∨ op.fn = "sqrt_softplus"
    · rcases hS with hf | hf <;> simp [hf] at h ⊢ <;>
      · obtain ⟨a, ha⟩ := except_bind_ok h
        exact ⟨a.2, by simpa [Claim.present] using ha⟩
    · have hf1 : op.fn ≠ "softplus" := fun e => hS (Or.inl e)
      have hf2 : op.fn ≠ "sqrt_softplus" := fun e => hS (Or.inr e)
      by_cases hQ : op.fn = "sqrt"
      · simp [hQ] at h ⊢
        obtain ⟨a, ha⟩ := except_bind_ok h
        exact ⟨a.2, by simpa [Claim.present] using ha⟩
      by_cases hA : op.fn = "abs" ∨ op.fn = "bounded_decay" ∨ op.fn = "gelu" ∨ op.fn = "gelu_tanh" ∨
          op.fn = "hardsigmoid" ∨ op.fn = "hardswish" ∨ op.fn = "identity" ∨ op.fn = "leaky_relu" ∨
          op.fn = "relu" ∨ op.fn = "relu6" ∨ op.fn = "sigmoid" ∨ op.fn = "silu" ∨ op.fn = "sin" ∨ op.fn = "tanh"
      · rcases hA with hf | hf | hf | hf | hf | hf | hf | hf | hf | hf | hf | hf | hf | hf <;> simp [hf] at h ⊢ <;>
          first
            | exact ⟨s, by simpa [Claim.present] using h⟩
            | (obtain ⟨a, ha⟩ := except_bind_ok h
               exact ⟨a.2, by simpa [Claim.present] using ha⟩)
      · simp [hA, hf1, hf2, hE, hQ, throw, throwThe, MonadExceptOf.throw] at h
        simp only [bind, Except.bind] at h
        split at h <;> simp at h

/-- The generated delta of a norm whose output scale is `g` (`hno`): the relative change if it is below the saturated
    bound `g`, else the bound, for a present input change relative to the exact input scale `xe`; then the gain's own step. -/
theorem delta_norm_run (op : OpInfo) (hk : op.kind = "norm") (hzg : op.zeroGain = false) (p : Option ParamScales) (g : Exp)
    (hno : normOutput op p = pure g) (x : Exp) (xr : List Exp) (dx : Option Exp) (dr : List (Option Exp))
    (ctx : Ctx) (xe : Exp) (hxe : ctx.exact = some xe) :
    delta op (x :: xr) (dx :: dr) p ctx = pure (keep
      [dx.map (fun d => if ((g.add d).sub xe).le g then (g.add d).sub xe else g), p.bind (·.mu)]) := by
  simp [delta, hk, hzg, hxe, Env.atExact, nth, need, hno]
  cases dx <;> cases p <;> simp [oneTerm, keep] <;> (try split_ifs) <;> rfl

/-- `delta_norm_run` for an RMS norm with a gain and a present input change. -/
theorem delta_norm_rms (op : OpInfo) (hk : op.kind = "norm") (hzg : op.zeroGain = false) (hl : op.normKind ≠ "l2") (x : Exp) (xr : List Exp)
    (d : Exp) (dr : List (Option Exp)) (σ : Exp) (mu gr : Option Exp) (ctx : Ctx) (xe : Exp)
    (hxe : ctx.exact = some xe) :
    delta op (x :: xr) (some d :: dr) (some ⟨some σ, mu, gr⟩) ctx = pure
      ((if ((((Exp.one.add σ).add Exp.one).add d).sub xe).le ((Exp.one.add σ).add Exp.one) = true
        then (((Exp.one.add σ).add Exp.one).add d).sub xe else (Exp.one.add σ).add Exp.one) :: mu.toList) := by
  rw [delta_norm_run op hk hzg _ _ (normOutput_rms op hl σ mu gr) x xr (some d) dr ctx xe hxe]
  cases mu <;> rfl

/-- The linear op's change terms (`Gen.linearDelta`): the step's action (mu + gain + factor + x), the init part's action
    (sigma + propagation gain + dx + factor) and the grown part's (grown + gain + factor + dx); absent parts have none. -/
def linearUpdates (gs : List Exp) (k x : Exp) (mu : Option Exp) : List (Option Exp) :=
  (gs.map (·.add k)).map fun u => sumOpt [mu, some u, some x]

def linearInit (σ pg k : Exp) (dx : Option Exp) : Option Exp := sumOpt [some σ, some pg, dx, some k]

def linearGrown (gs : List Exp) (k : Exp) (gr dx : Option Exp) : List (Option Exp) :=
  (gs.map (·.add k)).map fun u => sumOpt [gr, some u, dx]

/-- The unsplit init action takes the dense branch if there is no change or the use has no flat routed reading. -/
private theorem wholeInitGuard_false (env : Env) (st : String) (dx : Option Exp) (dr : List (Option Exp))
    (hst : structureOf env.op env.ctx.assumptions = pure st) (hdxs : env.dxs = dx :: dr)
    (hrows : dx = none ∨ st ≠ "flat" ∨ env.op.routedOutputSize = none) :
    holds env (.and (.and (.strIn (.var .structure) ["flat"]) (.not (.absent (.var .routedOutput))))
      (.not (.absent (.builtShare (.change 0))))) = pure false := by
  by_cases hflat : st = "flat"
  · subst st
    cases hr : env.op.routedOutputSize with
    | none => simp [hst, hr]
    | some e =>
      have hdx : dx = none := by simpa [hr] using hrows
      simp [hst, hr, hdxs, hdx, nth, need, optTerm]
  · simp [hst, hflat]

/-- The generated delta of a linear op in its unsplit branch (`Unsplit`: not summed by a route, or any use outside the
    shared and local channels) when the init action uses the dense gain. The shared channel emits the init part to
    local, prop_grown routes it to prop, and prop routes the grown part to prop_grown. -/
theorem delta_linear_eq (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option RankSetting) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : linearUpdateGains op st rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k)
    (x σ : Exp) (mu gr dx : Option Exp)
    (hpg : ∀ d ∈ dx, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (hrows : dx = none ∨ st ≠ "flat" ∨ op.routedOutputSize = none)
    (xr : List Exp) (dr : List (Option Exp)) (hun : Unsplit op ctx) :
    delta op (x :: xr) (dx :: dr) (some ⟨some σ, mu, gr⟩) ctx
      = (do
        modify fun s => { s with emits := s.emits ++
          ((if ctx.channel = "shared" then (linearInit σ pg k dx).toList else []).map fun e => ("local", e)) ++
          ((if ctx.channel = "prop_grown" then (linearInit σ pg k dx).toList else []).map fun e => ("prop", e)) ++
          ((if ctx.channel = "prop" then keep (linearGrown gs k gr dx) else []).map fun e => ("prop_grown", e)) }
        pure (keep (linearUpdates gs k x mu
          ++ [if ctx.channel = "shared" ∨ ctx.channel = "prop_grown" then none else linearInit σ pg k dx]
          ++ (if ctx.channel = "prop" then [] else linearGrown gs k gr dx)))) := by
  have hv : ValidRouteSupport op := Or.elim hun Or.inl (fun h => h.2.2)
  have hb : (if ctx.channel = "shared" ∨ ctx.channel = "local" then (pure !op.supportOver.toList.isEmpty : RuleM Bool)
      else pure false) = pure false := by
    rcases hun with hpl | ⟨h1, h2, _⟩
    · simp [show op.supportOver = none from hpl]
    · simp [h1, h2]
  have hguard (env : Env) (hop : env.op = op) (hctx : env.ctx = ctx) (hdxs : env.dxs = dx :: dr) :=
    wholeInitGuard_false env st dx dr (by simpa only [hop, hctx] using hst) hdxs
      (by simpa only [hop] using hrows)
  obtain ⟨pg0, hn⟩ : ∃ pg0, propagationGain (fans op).1 (fans op).2 none = pure pg0 := ⟨_, rfl⟩
  funext s
  simp [delta, hk, hst, hrank, hug, hf, hb, nth, need, ctxFactor, emitAll_eq, linearUpdates, linearInit,
    linearGrown, Gen.linearShare, hguard, eval, hv]
  by_cases hsh : ctx.channel = "shared"
  · cases mu <;> cases gr <;> cases dx <;>
      simp [hpg, hn, hsh, emitAll_eq, keep, sumOpt, List.filterMap_map, ← List.map_eq_flatMap, List.map_map,
        Function.comp_def] <;> rfl
  by_cases hp : ctx.channel = "prop"
  · cases mu <;> cases gr <;> cases dx <;>
      simp [hpg, hn, hp, emitAll_eq, keep, sumOpt, List.filterMap_map, ← List.map_eq_flatMap, List.map_map,
        Function.comp_def] <;> rfl
  by_cases hg : ctx.channel = "prop_grown"
  · cases mu <;> cases gr <;> cases dx <;>
      simp [hpg, hn, hg, emitAll_eq, keep, sumOpt, List.filterMap_map, ← List.map_eq_flatMap, List.map_map,
        Function.comp_def] <;> rfl
  · cases mu <;> cases gr <;> cases dx <;>
      simp [hpg, hn, hsh, hp, hg, keep, sumOpt, List.filterMap_map, ← List.map_eq_flatMap, List.map_map,
        Function.comp_def] <;> rfl

/-- `delta_linear_eq` as a run from the effects `s`. -/
theorem delta_linear_run (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option RankSetting) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : linearUpdateGains op st rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k)
    (x σ : Exp) (mu gr dx : Option Exp)
    (hpg : ∀ d ∈ dx, propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (hrows : dx = none ∨ st ≠ "flat" ∨ op.routedOutputSize = none)
    (xr : List Exp) (dr : List (Option Exp)) (s : Effects) (hun : Unsplit op ctx) :
    (delta op (x :: xr) (dx :: dr) (some ⟨some σ, mu, gr⟩) ctx).run s
      = .ok (keep (linearUpdates gs k x mu
          ++ [if ctx.channel = "shared" ∨ ctx.channel = "prop_grown" then none else linearInit σ pg k dx]
          ++ (if ctx.channel = "prop" then [] else linearGrown gs k gr dx)),
        { s with emits := s.emits ++
          ((if ctx.channel = "shared" then (linearInit σ pg k dx).toList else []).map fun e => ("local", e)) ++
          ((if ctx.channel = "prop_grown" then (linearInit σ pg k dx).toList else []).map fun e => ("prop", e)) ++
          ((if ctx.channel = "prop" then keep (linearGrown gs k gr dx) else []).map fun e => ("prop_grown", e)) }) := by
  rw [delta_linear_eq op hk ctx st hst rk hrank gs hug pg k hf x σ mu gr dx hpg hrows xr dr hun]
  rfl

/-- The generated delta of a routed linear op (`support_over` present) in the shared channel, for a live update of
    the grown size `g` with no input changing (the call `rules.forward` makes for a pretrained weight): the coherent
    parts of the step's action (g + coherent gain + factor + x) are shared terms, with SELECTED_RMS applied to flat
    coherent gains on a routed output. The own parts (g + own gain + factor + x) are emitted to the local channel on
    a member-private input (`private_input`) and kept in the shared channel otherwise (`primitives.linear.SPLIT_DELTA`).
    The init and grown parts need an input change and are absent. -/
theorem delta_linear_split_shared_run (op : OpInfo) (hk : op.kind = "linear") (e : Exp) (hr : op.supportOver = some e)
    (hv : ValidRouteSupport op)
    (ctx : Ctx) (hsh : ctx.channel = "shared") (st : String) (hst : structureOf op ctx.assumptions = pure st)
    (rk : Option RankSetting) (hrank : rankOf op ctx.assumptions = pure rk) (cgs ogs : List Exp)
    (hcg : selectedLinearGains op st
      (updateGainsPart (fans op).1 (fans op).2 st (positionsOf op) rk "coherent") = pure cgs)
    (hog : updateGainsPart (fans op).1 (fans op).2 st (positionsOf op) rk "own" = pure ogs) (k : Exp)
    (hf : ctx.factor = some k) (x σ g : Exp) (xr : List Exp) (dr : List (Option Exp)) (s : Effects) :
    (delta op (x :: xr) (none :: dr) (some ⟨some σ, some g, none⟩) ctx).run s
      = .ok (cgs.map (fun c => ((g.add c).add k).add x) ++
          (if op.privateInput = true then [] else ogs.map (fun o => ((g.add o).add k).add x)),
          { s with emits := s.emits ++ (if op.privateInput = true
              then ogs.map (fun o => ("local", ((g.add o).add k).add x)) else []) }) := by
  simp [delta, hk, hst, hrank, hf, hr, hsh, nth, need, hcg, hog, emitAll_run, ← List.map_eq_flatMap,
    Gen.linearSplitDelta, Gen.linearOwnGains, Gen.linearBuilt, Gen.linearClt, Gen.linearShare, propagationGainPart,
    optTerm, hv]
  cases op.privateInput <;> simp [Function.comp_def]

end TensorEngine.Rules
