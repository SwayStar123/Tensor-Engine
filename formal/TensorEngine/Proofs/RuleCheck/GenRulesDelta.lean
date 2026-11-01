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

/-- The generated activation delta, whenever it succeeds, is the claim of its group (claims.ACT_SOFTPLUS_LIPSCHITZ for
    softplus, claims.ACT_LIPSCHITZ for the rest) on the input change, after the bounded-input requirement. -/
theorem delta_act_present (op : OpInfo) (hk : op.kind = "act") (x : Exp) (xr : List Exp) (dx : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (dx :: dr) p ctx).run s = .ok (ts, s')) :
    ∃ s1, ((if ["softplus", "sqrt_softplus"].contains op.fn then ACT_SOFTPLUS_LIPSCHITZ else ACT_LIPSCHITZ).present
      [("dx", dx)]).run s1 = .ok (ts, s') := by
  cases dx with
  | none =>
    refine ⟨s, ?_⟩
    simp [delta, hk, Gen.act, nth, need, evalCase, Claim.present] at h
    split_ifs at h with h1 h2
    · have hn : ¬ (op.fn = "softplus" ∨ op.fn = "sqrt_softplus") := by
        rcases h1 with h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 | h1 <;> simp [h1]
      simpa [Claim.present, hn] using h
    · simpa [Claim.present, h2] using h
    · simp [throw, throwThe, MonadExceptOf.throw] at h
  | some d =>
    simp [delta, hk, Gen.act, nth, need, evalCase, Claim.present] at h
    by_cases hS : op.fn = "softplus" ∨ op.fn = "sqrt_softplus"
    · rcases hS with hf | hf <;> simp [hf] at h ⊢ <;>
      · obtain ⟨a, ha⟩ := except_bind_ok h
        exact ⟨a.2, by simpa [Claim.present] using ha⟩
    · have hf1 : op.fn ≠ "softplus" := fun e => hS (Or.inl e)
      have hf2 : op.fn ≠ "sqrt_softplus" := fun e => hS (Or.inr e)
      by_cases hA : op.fn = "bounded_decay" ∨ op.fn = "gelu" ∨ op.fn = "gelu_tanh" ∨ op.fn = "hardsigmoid" ∨
          op.fn = "hardswish" ∨
          op.fn = "identity" ∨ op.fn = "relu" ∨ op.fn = "relu6" ∨ op.fn = "sigmoid" ∨ op.fn = "silu" ∨
          op.fn = "sin" ∨ op.fn = "tanh"
      · rcases hA with hf | hf | hf | hf | hf | hf | hf | hf | hf | hf | hf | hf <;> simp [hf] at h ⊢ <;>
          first
            | exact ⟨s, by simpa [Claim.present] using h⟩
            | (obtain ⟨a, ha⟩ := except_bind_ok h
               exact ⟨a.2, by simpa [Claim.present] using ha⟩)
      · simp [hA, hf1, hf2, throw, throwThe, MonadExceptOf.throw] at h
        simp only [bind, Except.bind] at h
        split at h <;> simp at h

/-- The generated delta of a norm whose output scale is `g` (`hno`): the relative change if it is below the saturated
    bound `g`, else the bound, for a present input change relative to the exact input scale `xe`; then the gain's own step. -/
theorem delta_norm_run (op : OpInfo) (hk : op.kind = "norm") (p : Option ParamScales) (g : Exp)
    (hno : normOutput op p = pure g) (x : Exp) (xr : List Exp) (dx : Option Exp) (dr : List (Option Exp))
    (ctx : Ctx) (xe : Exp) (hxe : ctx.exact = some xe) :
    delta op (x :: xr) (dx :: dr) p ctx = pure (keep
      [dx.map (fun d => if ((g.add d).sub xe).le g then (g.add d).sub xe else g), p.bind (·.mu)]) := by
  simp [delta, hk, hxe, Env.atExact, nth, need, hno]
  cases dx <;> cases p <;> simp [oneTerm, keep] <;> (try split_ifs) <;> rfl

/-- `delta_norm_run` for an RMS norm with a gain and a present input change. -/
theorem delta_norm_rms (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (x : Exp) (xr : List Exp)
    (d : Exp) (dr : List (Option Exp)) (σ : Exp) (mu gr : Option Exp) (ctx : Ctx) (xe : Exp)
    (hxe : ctx.exact = some xe) :
    delta op (x :: xr) (some d :: dr) (some ⟨some σ, mu, gr⟩) ctx = pure
      ((if ((((Exp.one.add σ).add Exp.one).add d).sub xe).le ((Exp.one.add σ).add Exp.one) = true
        then (((Exp.one.add σ).add Exp.one).add d).sub xe else (Exp.one.add σ).add Exp.one) :: mu.toList) := by
  rw [delta_norm_run op hk _ _ (normOutput_rms op hl σ mu gr) x xr (some d) dr ctx xe hxe]
  cases mu <;> rfl

/-- The generated delta of a linear op not summed by a route (`Plain`): the step's action
    (mu + gain + factor + x), the init part (sigma + propagation gain + dx + factor; in the shared channel emitted to
    the local one instead), and the grown part (grown + gain + factor + dx); an absent part has no term. -/
theorem delta_linear_run (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option Exp) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k) (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (x σ : Exp) (mu gr dx : Option Exp) (xr : List Exp) (dr : List (Option Exp)) (s : Effects)
    (hplain : Plain op) :
    (delta op (x :: xr) (dx :: dr) (some ⟨some σ, mu, gr⟩) ctx).run s
      = .ok (keep ((gs.map (·.add k)).map (fun u => sumOpt [mu, some u, some x])
          ++ [if ctx.channel = "shared" then none else sumOpt [some σ, some pg, dx, some k]]
          ++ (gs.map (·.add k)).map (fun u => sumOpt [gr, some u, dx])),
        { s with emits := s.emits ++
            ((if ctx.channel = "shared" then (sumOpt [some σ, some pg, dx, some k]).toList else []).map
              fun e => ("local", e)) }) := by
  have hp : op.supportOver = none := hplain
  simp [delta, hk, hst, hrank, hug, hf, hpg, hp, nth, need, ctxFactor, emitAll_run]
  by_cases hsh : ctx.channel = "shared"
  · cases mu <;> cases gr <;> cases dx <;>
      simp [hsh, emitAll_run, keep, sumOpt, List.filterMap_map, ← List.map_eq_flatMap, List.map_map,
        Function.comp_def] <;> rfl
  · cases mu <;> cases gr <;> cases dx <;>
      simp [hsh, keep, sumOpt, List.filterMap_map, ← List.map_eq_flatMap, List.map_map, Function.comp_def] <;> rfl

/-- The generated delta of a routed linear op (`support_over` present) in the shared channel, for a live update of
    the grown size `g` with no input changing (the call `rules.forward` makes for a pretrained weight): the coherent
    parts of the step's action (g + coherent gain + factor + x) are terms of the shared channel in both cases; the own
    parts (g + own gain + factor + x) are emitted to the local channel on a member-private input (`private_input`) and
    are terms of the shared channel otherwise (`primitives.linear.SPLIT_DELTA`); the init and grown parts need an input
    change and are absent. -/
theorem delta_linear_split_shared_run (op : OpInfo) (hk : op.kind = "linear") (e : Exp) (hr : op.supportOver = some e)
    (ctx : Ctx) (hsh : ctx.channel = "shared") (st : String) (hst : structureOf op ctx.assumptions = pure st)
    (rk : Option Exp) (hrank : rankOf op ctx.assumptions = pure rk) (cgs ogs : List Exp)
    (hcg : updateGainsPart (fans op).1 (fans op).2 st (positionsOf op) rk "coherent" = pure cgs)
    (hog : updateGainsPart (fans op).1 (fans op).2 st (positionsOf op) rk "own" = pure ogs) (pg : Exp)
    (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg) (k : Exp)
    (hf : ctx.factor = some k) (x σ g : Exp) (xr : List Exp) (dr : List (Option Exp)) (s : Effects) :
    (delta op (x :: xr) (none :: dr) (some ⟨some σ, some g, none⟩) ctx).run s
      = .ok (cgs.map (fun c => ((g.add c).add k).add x) ++
          (if op.privateInput = true then [] else ogs.map (fun o => ((g.add o).add k).add x)),
          { s with emits := s.emits ++ (if op.privateInput = true
              then ogs.map (fun o => ("local", ((g.add o).add k).add x)) else []) }) := by
  obtain ⟨cs, hc⟩ : ∃ cs, propagationGainPart (fans op).1 (fans op).2 (shareOf op ctx.assumptions) "clt" = pure cs := by
    rcases propagationGainPart_split hpg with ⟨-, hc⟩ | ⟨_, _, _, -, -, hc, -⟩
    · exact ⟨_, hc⟩
    · exact ⟨_, hc⟩
  simp [delta, hk, hst, hrank, hf, hr, hsh, nth, need, hcg, hog, hc, emitAll_run, ← List.map_eq_flatMap,
    Gen.linearSplitDelta, Gen.linearCoherentGains, Gen.linearOwnGains, Gen.linearBuilt, Gen.linearClt]
  by_cases hn : shareOf op ctx.assumptions = none
  · simp [hn]
    cases op.privateInput <;> simp [Function.comp_def]
  · obtain ⟨bs, hbs⟩ : ∃ bs, propagationGainPart (fans op).1 (fans op).2 (shareOf op ctx.assumptions) "built" = pure bs := by
      rcases propagationGainPart_split hpg with ⟨h0, -⟩ | ⟨_, _, _, -, hb, -, -⟩
      · exact absurd h0 hn
      · exact ⟨_, hb⟩
    simp [hn, hbs]
    cases op.privateInput <;> simp [Function.comp_def]

/-- `delta_linear_run` as an equation of computations (a change of the effects, then the terms). -/
theorem delta_linear_eq (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option Exp) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k) (hpg : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (x σ : Exp) (mu gr dx : Option Exp) (xr : List Exp) (dr : List (Option Exp))
    (hplain : Plain op) :
    delta op (x :: xr) (dx :: dr) (some ⟨some σ, mu, gr⟩) ctx
      = (do
        modify fun s => { s with emits := s.emits ++
          ((if ctx.channel = "shared" then (sumOpt [some σ, some pg, dx, some k]).toList else []).map
            fun e => ("local", e)) }
        pure (keep ((gs.map (·.add k)).map (fun u => sumOpt [mu, some u, some x])
          ++ [if ctx.channel = "shared" then none else sumOpt [some σ, some pg, dx, some k]]
          ++ (gs.map (·.add k)).map (fun u => sumOpt [gr, some u, dx])))) := by
  funext s
  exact delta_linear_run op hk ctx st hst rk hrank gs hug pg k hf hpg x σ mu gr dx xr dr s hplain

end TensorEngine.Rules
