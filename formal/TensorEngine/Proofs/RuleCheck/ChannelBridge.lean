/- Bridges from the per-op delta theorems to the change graph: `DeltaHyp` packages, op kind by op kind, the
   hypotheses of the per-op delta theorem for every channel; `deltaHyp_sound` derives the node's channel soundness
   (`DeltaChannelsSound`), using that no op but `linear` emits (`ke_delta`) so `deltaChannels` of such an op is its
   three channels' delta terms; `change_graph_sound_of_claims` instantiates the change graph theorem for whole
   graphs. The norm's delta reads its input's EXACT forward scale (a lower bound), which upper-bound propagation does
   not supply: it has no constructor here. -/
import TensorEngine.Proofs.RuleCheck.ChannelGraph
import TensorEngine.Proofs.RuleCheck.NoEmit

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- Channel c (0 shared, 1 local, 2 prop) of a change quantity / value; its name, parameters (live only in shared),
    context. -/
def chq (q : ChangeQ) : Fin 3 → (ℝ → ℝ)
  | 0 => q.2.1
  | 1 => q.2.2.1
  | 2 => q.2.2.2

def chv (v : ChangeVal) : Fin 3 → Option Exp
  | 0 => v.2.1
  | 1 => v.2.2.1
  | 2 => v.2.2.2

def chName : Fin 3 → String
  | 0 => "shared"
  | 1 => "local"
  | 2 => "prop"

def chParam (p : Option ParamScales) : Fin 3 → Option ParamScales
  | 0 => p
  | _ => p.map fun q => ({ q with mu := none } : ParamScales)

theorem ChangeR.fwd {q : ChangeQ} {v : ChangeVal} (h : ChangeR A r q v) : Upper A r q.1 v.1 := h.1

theorem ChangeR.ch {q : ChangeQ} {v : ChangeVal} (h : ChangeR A r q v) (c : Fin 3) : OptScale A r (chq q c) (chv v c) := by
  obtain ⟨_, h1, h2, h3⟩ := h
  match c with
  | 0 => exact h1
  | 1 => exact h2
  | 2 => exact h3

/-- `deltaChannels` of an op that emits nothing: its three channels' delta terms, each run as solve runs it. -/
theorem deltaChannels_split (op : OpInfo) (hk : op.kind ≠ "linear") (xs : List Exp) (dS dL dP : List (Option Exp))
    (p : Option ParamScales) (ctx : Ctx) (s : Effects) (tS tL tP : List Exp) (s' : Effects)
    (h : (deltaChannels op xs dS dL dP p ctx).run s = .ok ((tS, tL, tP), s')) :
    (∃ s1, (delta op xs dS (chParam p 0) { ctx with channel := chName 0 }).run s = .ok (tS, s1)) ∧
    (∃ s1 s2, (delta op xs dL (chParam p 1) { ctx with channel := chName 1 }).run s1 = .ok (tL, s2)) ∧
    (∃ s2 s3, (delta op xs dP (chParam p 2) { ctx with channel := chName 2 }).run s2 = .ok (tP, s3)) := by
  unfold deltaChannels at h
  obtain ⟨s0, s0', hget, h⟩ := run_bind_ok' _ _ _ _ _ h
  change Except.ok (s, s) = Except.ok (s0, s0') at hget
  cases hget
  dsimp only at h
  obtain ⟨a, s1, h1, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨b, s2, h2, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨c, s3, h3, h⟩ := run_bind_ok' _ _ _ _ _ h
  obtain ⟨s4, s4', hget2, h⟩ := run_bind_ok' _ _ _ _ _ h
  change Except.ok (s3, s3) = Except.ok (s4, s4') at hget2
  cases hget2
  have k1 := ke_delta op hk _ _ _ _ s a s1 h1
  have k2 := ke_delta op hk _ _ _ _ s1 b s2 h2
  have k3 := ke_delta op hk _ _ _ _ s2 c s3 h3
  have hdrop : s3.emits.drop s.emits.length = [] := by
    rw [k3, k2, k1]; simp
  simp only [hdrop, List.filter_nil, List.map_nil, List.append_nil] at h
  obtain ⟨hts, -⟩ := Prod.mk.inj (ok_pure_inj h)
  simp only [Prod.mk.injEq] at hts
  obtain ⟨rfl, rfl, rfl⟩ := hts
  exact ⟨⟨s1, h1⟩, ⟨s1, s2, h2⟩, ⟨s2, s3, h3⟩⟩

/-- Channel soundness of a non-emitting op from the soundness of each channel's delta. -/
theorem deltaChannelsSound_of_channels {op : OpInfo} (hk : op.kind ≠ "linear") {p : Option ParamScales} {ctx : Ctx}
    {qIn : List ChangeQ} {qOut : ChangeQ}
    (hch : ∀ c : Fin 3, ∀ vs : List ChangeVal, List.Forall₂ (ChangeR A r) qIn vs → ∀ s ts s',
      (delta op (vs.map (·.1)) (vs.map (chv · c)) (chParam p c) { ctx with channel := chName c }).run s = .ok (ts, s') →
      UpperSum A r (chq qOut c) ts) :
    DeltaChannelsSound A r op p ctx qIn qOut := by
  intro vs hvs tS tL tP de h
  obtain ⟨⟨s1, h1⟩, ⟨s1', s2, h2⟩, ⟨s2', s3, h3⟩⟩ := deltaChannels_split op hk _ _ _ _ p ctx {} tS tL tP de h
  exact ⟨hch 0 vs hvs _ _ _ h1, hch 1 vs hvs _ _ _ h2, hch 2 vs hvs _ _ _ h3⟩

/-- The step's quantity in channel c: the parameter's step in the shared channel, none elsewhere (frozen). -/
noncomputable def muQ (qmu : ℝ → ℝ) : Fin 3 → (ℝ → ℝ)
  | 0 => qmu
  | _ => fun _ => 0

theorem muQ_nonneg {qmu : ℝ → ℝ} (h : Nonneg qmu) (c : Fin 3) : Nonneg (muQ qmu c) := by
  match c with
  | 0 => exact h
  | 1 => intro N _; exact le_refl 0
  | 2 => intro N _; exact le_refl 0

theorem chParam_some (σ mu gr : Option Exp) (c : Fin 3) :
    chParam (some ⟨σ, mu, gr⟩) c = some ⟨σ, if c = 0 then mu else none, gr⟩ := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl

theorem muQ_scale' {qmu : ℝ → ℝ} {mu : Option Exp} (h : OptScale A r qmu mu) (c : Fin 3) :
    OptScale A r (muQ qmu c) (if c = 0 then mu else none) := by
  match c with
  | 0 => exact h
  | 1 => intro N _; rfl
  | 2 => intro N _; rfl

/-- The linear map's `deltaChannels` when its input has no shared change: nothing is emitted, the shared channel is the
    step's action, the local and prop channels the frozen parameter's action on their changes. -/
theorem deltaChannels_linear_sound_none (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option Exp) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k) (hpg : propagationGain (fans op).1 (fans op).2 ctx.assumptions = pure pg)
    (x σ : Exp) (mu gr dL dP : Option Exp) (xr : List Exp) (dr1 dr2 dr3 : List (Option Exp)) (s : Effects)
    (tS tL tP : List Exp) (s' : Effects)
    (h : (deltaChannels op (x :: xr) (none :: dr1) (dL :: dr2) (dP :: dr3) (some ⟨some σ, mu, gr⟩) ctx).run s
      = .ok ((tS, tL, tP), s'))
    (qS qL qP qx qdL qdP qmu qG s2 kk Gq P : ℝ → ℝ) (hx : Upper A r qx x)
    (hdL : OptScale A r qdL dL) (hdP : OptScale A r qdP dP) (hmu : OptScale A r qmu mu) (hG : OptScale A r qG gr)
    (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hP : Upper A r P pg) (hGq : UpperSum A r Gq gs)
    (h0 : Nonneg qx ∧ Nonneg qdL ∧ Nonneg qdP ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg kk ∧
      Nonneg Gq ∧ Nonneg P) (K : ℝ)
    (hidS : ∀ N : ℝ, 1 ≤ N → qS N ≤ K * (Gq N * (kk N * qmu N * qx N)))
    (hidL : ∀ N : ℝ, 1 ≤ N → qL N ≤ K * (kk N * s2 N * P N * qdL N + Gq N * (kk N * qG N * qdL N)))
    (hidP : ∀ N : ℝ, 1 ≤ N → qP N ≤ K * (kk N * s2 N * P N * qdP N + Gq N * (kk N * qG N * qdP N))) :
    UpperSum A r qS tS ∧ UpperSum A r qL tL ∧ UpperSum A r qP tP := by
  obtain ⟨nx, ndL, ndP, nmu, nG, ns2, nkk, nGq, nP⟩ := h0
  simp [deltaChannels, delta, hk, hst, hrank, hug, hf, hpg, nth, need, ctxFactor, sumOpt_none3, emit] at h
  obtain ⟨hts, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
  simp only [Prod.mk.injEq] at hts
  obtain ⟨rfl, rfl, rfl⟩ := hts
  have nL : ∀ q : ℝ → ℝ, Nonneg q → Nonneg (fun N => kk N * s2 N * P N * q N) := fun q nq N hN =>
    mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (ns2 N hN)) (nP N hN)) (nq N hN)
  have nGk : ∀ q1 q2 : ℝ → ℝ, Nonneg q1 → Nonneg q2 → Nonneg (fun N => Gq N * (kk N * q1 N * q2 N)) :=
    fun q1 q2 n1 n2 N hN => mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (nkk N hN) (n1 N hN)) (n2 N hN))
  have hR : ∀ (K' : ℝ) (dz : Option Exp) (qz : ℝ → ℝ), OptScale A r qz dz → Nonneg qz →
      UpperSum A r (fun N => max K' 0 * (kk N * s2 N * P N * qz N)) (keep [sumOpt [some σ, some pg, dz, some k]]) := by
    intro K' dz qz hz nz
    cases dz with
    | none => exact upperSum_nil fun N hN => by simp [(hz : ∀ N : ℝ, 1 ≤ N → qz N = 0) N hN]
    | some e =>
      rw [sumOpt_some4]
      exact upperSum_single (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_mul hkk hs2 nkk ns2) hP
        (nonneg_mul nkk ns2) nP) (hz : Upper A r qz e) (nonneg_mul (nonneg_mul nkk ns2) nP) nz) K' (nL qz nz))
        (by simp; ring))
  have hzero : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) := fun _ _ => rfl
  have frozen : ∀ (K' : ℝ) (dz : Option Exp) (qz qc : ℝ → ℝ), OptScale A r qz dz → Nonneg qz →
      (∀ N : ℝ, 1 ≤ N → qc N ≤ K' * (kk N * s2 N * P N * qz N + Gq N * (kk N * qG N * qz N))) →
      UpperSum A r qc (keep (List.map ((fun u => sumOpt [none, some u, some x]) ∘ fun x => x.add k) gs ++
        sumOpt [some σ, some pg, dz, some k] :: List.map ((fun u => sumOpt [gr, some u, dz]) ∘ fun x => x.add k) gs)) := by
    intro K' dz qz qc hz nz hc
    have uC := upperSum_keep_map gs k gr dz Gq kk qG qz hGq hkk hG hz nGq nkk nG nz
    have uA := upperSum_keep_map gs k none (some x) Gq kk (fun _ => 0) qx hGq hkk hzero hx nGq nkk
      (fun _ _ => le_refl 0) nx
    rw [keep_append, show (sumOpt [some σ, some pg, dz, some k] ::
        List.map ((fun u => sumOpt [gr, some u, dz]) ∘ fun x => x.add k) gs)
      = [sumOpt [some σ, some pg, dz, some k]] ++ List.map ((fun u => sumOpt [gr, some u, dz]) ∘ fun x => x.add k) gs
      from rfl, keep_append]
    refine upperSum_of_le (upperSum_append uA (upperSum_append (hR K' dz qz hz nz) uC (fun N _ => le_refl _))
      (fun N _ => le_refl _)) (max K' 0 + 1) (fun N hN => ?_) (fun N hN => ?_)
    · have e := hc N hN
      have a1 := nL qz nz N hN; have a2 := nGk qG qz nG nz N hN
      simp only [mul_zero, zero_mul, zero_add]
      nlinarith [le_max_left K' 0, le_max_right K' 0, mul_nonneg (le_max_right K' 0) a1]
    · have a1 := nL qz nz N hN; have a2 := nGk qG qz nG nz N hN
      simp only [mul_zero, zero_mul, zero_add]
      have := le_max_right K' 0
      positivity
  refine ⟨?_, frozen K dL qdL qL hdL ndL hidL, frozen K dP qdP qP hdP ndP hidP⟩
  have uA := upperSum_keep_map gs k mu (some x) Gq kk qmu qx hGq hkk hmu hx nGq nkk nmu nx
  have uC := upperSum_keep_map gs k gr none Gq kk qG (fun _ => 0) hGq hkk hG hzero nGq nkk nG (fun _ _ => le_refl 0)
  rw [keep_append, keep_cons_none]
  exact upperSum_of_le (upperSum_append uA uC (fun N _ => by simp)) K hidS (nGk qmu qx nmu nx)

/-- The linear map's node: its channels from `deltaChannels_linear_sound(_none)`, whether or not its input has a
    shared change. -/
theorem deltaHyp_linear_sound {op : OpInfo} {σ : Exp} {mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ}
    {rest : List ChangeQ} {qz : ChangeQ} {st : String} {rk : Option Exp} {gs : List Exp} {pg k : Exp}
    {qmu qG s2 kk Gq P : ℝ → ℝ}
    (hk : op.kind = "linear") (hst : structureOf op ctx.assumptions = pure st)
    (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (hf : ctx.factor = some k)
    (hpg : propagationGain (fans op).1 (fans op).2 ctx.assumptions = pure pg) (hmu : OptScale A r qmu mu)
    (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hP : Upper A r P pg)
    (hGq : UpperSum A r Gq gs)
    (hn : Nonneg q1.1 ∧ Nonneg (chq q1 0) ∧ Nonneg (chq q1 1) ∧ Nonneg (chq q1 2) ∧ Nonneg qmu ∧ Nonneg qG ∧
      Nonneg s2 ∧ Nonneg kk ∧ Nonneg Gq ∧ Nonneg P) (K : ℝ)
    (hidS : ∀ N : ℝ, 1 ≤ N → chq qz 0 N ≤ K * (Gq N * (kk N * qmu N * q1.1 N) + Gq N * (kk N * qG N * chq q1 0 N)))
    (hidL : ∀ N : ℝ, 1 ≤ N → chq qz 1 N ≤ K * (kk N * s2 N * P N * chq q1 1 N + Gq N * (kk N * qG N * chq q1 1 N)
      + kk N * s2 N * P N * chq q1 0 N))
    (hidP : ∀ N : ℝ, 1 ≤ N → chq qz 2 N ≤ K * (kk N * s2 N * P N * chq q1 2 N + Gq N * (kk N * qG N * chq q1 2 N))) :
    DeltaChannelsSound A r op (some ⟨some σ, mu, gr⟩) ctx (q1 :: rest) qz := by
  intro vs hvs tS tL tP de h
  cases hvs with
  | @cons _ v1 _ vs' h1 _ =>
    obtain ⟨x, dS, dL, dP⟩ := v1
    obtain ⟨hx, hdS, hdL, hdP⟩ := h1
    simp only [List.map_cons] at h
    obtain ⟨n1, nS, nL, nP, nmu, nG, ns2, nkk, nGq, nPP⟩ := hn
    cases dS with
    | some d =>
      exact deltaChannels_linear_sound op hk ctx _ hst _ hrank _ hug _ _ hf hpg x σ d mu gr dL dP _ _ _ _ {} tS tL tP
        de h _ _ _ _ _ _ _ _ _ _ _ _ _ hx hdS hdL hdP hmu hG hs2 hkk hP hGq
        ⟨n1, nS, nL, nP, nmu, nG, ns2, nkk, nGq, nPP⟩ K hidS hidL hidP
    | none =>
      have z : ∀ N : ℝ, 1 ≤ N → chq q1 0 N = 0 := hdS
      exact deltaChannels_linear_sound_none op hk ctx _ hst _ hrank _ hug _ _ hf hpg x σ mu gr dL dP _ _ _ _ {} tS tL
        tP de h _ _ _ _ _ _ _ _ _ _ _ _ hx hdL hdP hmu hG hs2 hkk hP hGq ⟨n1, nL, nP, nmu, nG, ns2, nkk, nGq, nPP⟩ K
        (fun N hN => by have := hidS N hN; rw [z N hN] at this; simpa [chq] using this)
        (fun N hN => by have := hidL N hN; rw [z N hN] at this; simpa [chq] using this) hidP

theorem forall₂_zip_concat_ch (c : Fin 3) {qIn : List ChangeQ} {vs : List ChangeVal} {sizes : List Exp}
    {ns : List (ℝ → ℝ)} (hvs : List.Forall₂ (ChangeR A r) qIn vs)
    (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns sizes)
    (h0 : ∀ q ∈ qIn, Nonneg (chq q c)) :
    List.Forall₂ (ConcatPart A r) ((vs.map (chv · c)).zip sizes) ((qIn.map (chq · c)).zip ns) := by
  induction hvs generalizing sizes ns with
  | nil => simp
  | @cons q v qs vs' hqv _ ih =>
    cases hns with
    | nil => simp
    | @cons n sz ns' sizes' hn hrest =>
      simp only [List.map_cons, List.zip_cons_cons]
      exact List.Forall₂.cons ⟨hqv.ch c, h0 q List.mem_cons_self, hn⟩
        (ih hrest (fun q' hq' => h0 q' (List.mem_cons_of_mem _ hq')))

theorem delta_concat_run (op : OpInfo) (hk : op.kind = "concat") (x : Exp) (xr : List Exp) (d : Option Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) (s : Effects) :
    (delta op (x :: xr) (d :: dr) p ctx).run s = (concat op (d :: dr)).run s := by
  simp [delta, hk, nth, need]

/-- What a (non-stream, non-norm) op's change node needs per channel: the hypotheses of its per-op delta theorem,
    with `hid c` the claim on channel c's quantities. Change quantities are nonnegative (`hn`). -/
inductive DeltaHyp (A : Finset String) (r : String → ℝ) : OpInfo → Option ParamScales → Ctx → List ChangeQ →
    ChangeQ → Prop
  | add {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      (hk : op.kind = "add") (hn : ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + chq q2 c N)) :
      DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | act {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      (hk : op.kind = "act") (hn : ∀ c, Nonneg (chq q1 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * chq q1 c N) : DeltaHyp A r op p ctx (q1 :: rest) qz
  | passthrough {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} (hk : op.kind = "reshape" ∨ op.kind = "expand" ∨ op.kind = "rope" ∨ op.kind = "offset")
      (hn : ∀ c, Nonneg (chq q1 c)) (K : ℝ) (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * chq q1 c N) :
      DeltaHyp A r op p ctx (q1 :: rest) qz
  | bias {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {qmu : ℝ → ℝ} (hk : op.kind = "bias") (hmu : OptScale A r qmu mu)
      (hn : ∀ c, Nonneg (chq q1 c)) (nmu : Nonneg qmu) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + muQ qmu c N)) :
      DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: rest) qz
  | mul {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      (hk : op.kind = "mul") (hn : Nonneg q1.1 ∧ Nonneg q2.1 ∧ ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N * q2.1 N + q1.1 N * chq q2 c N +
        chq q1 c N * chq q2 c N)) : DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | scale {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {k : Exp} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} {kk : ℝ → ℝ} (hk : op.kind = "scale") (hf : ctx.factor = some k) (hkk : Upper A r kk k)
      (hn : Nonneg kk ∧ ∀ c, Nonneg (chq q1 c)) (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N = kk N * chq q1 c N) :
      DeltaHyp A r op p ctx (q1 :: rest) qz
  | gain {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {qw qmu qG : ℝ → ℝ} (hk : op.kind = "gain") (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu)
      (hG : OptScale A r qG gr) (hn : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg q1.1 ∧ ∀ c, Nonneg (chq q1 c))
      (K : ℝ) (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (qw N * chq q1 c N + muQ qmu c N * q1.1 N +
        qG N * chq q1 c N)) : DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: rest) qz
  | lerp {op : OpInfo} {σ mu gr : Option Exp} {ctx : Ctx} {q1 q2 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {qw qmu qG : ℝ → ℝ} (hk : op.kind = "lerp") (hw : OptScale A r qw σ) (hmu : OptScale A r qmu mu)
      (hG : OptScale A r qG gr) (hn : Nonneg qw ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧
        ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (chq q1 c N + qw N * chq q2 c N + qw N * chq q1 c N +
        muQ qmu c N * q1.1 N + muQ qmu c N * q2.1 N + qG N * chq q2 c N + qG N * chq q1 c N)) :
      DeltaHyp A r op (some ⟨σ, mu, gr⟩) ctx (q1 :: q2 :: rest) qz
  | contract {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {o ag k : Exp} {q1 q2 : ChangeQ}
      {rest : List ChangeQ} {qz : ChangeQ} {G kk : ℝ → ℝ} (hk : op.kind = "contract") (ho : op.over = some o)
      (hf : ctx.factor = some k) (hag : alignedGain o ctx.assumptions.activationAlignment = pure ag)
      (hG : Upper A r G ag) (hkk : Upper A r kk k)
      (hn : Nonneg G ∧ Nonneg kk ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧ ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * ((G N * kk N) * (chq q1 c N * q2.1 N + q1.1 N * chq q2 c N +
        chq q1 c N * chq q2 c N))) : DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | attend {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {kx ag : Exp} {q1 q2 : ChangeQ}
      {rest : List ChangeQ} {qz : ChangeQ} {G : ℝ → ℝ} (hk : op.kind = "attend") (hkeys : op.keys = some kx)
      (hag : alignedGain kx ctx.assumptions.activationAlignment = pure ag) (hG : Upper A r G ag)
      (hn : Nonneg G ∧ Nonneg q1.1 ∧ Nonneg q2.1 ∧ ∀ c, Nonneg (chq q1 c) ∧ Nonneg (chq q2 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N ≤ K * (G N * (chq q1 c N * q2.1 N + q1.1 N * chq q2 c N +
        chq q1 c N * chq q2 c N))) : DeltaHyp A r op p ctx (q1 :: q2 :: rest) qz
  | softmax {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {kx : Exp} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} {n : ℝ → ℝ} (hk : op.kind = "softmax") (hkeys : op.keys = some kx)
      (hnk : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r kx) (hn : ∀ c, Nonneg (chq q1 c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N * n N ^ 2 ≤ K * chq q1 c N) : DeltaHyp A r op p ctx (q1 :: rest) qz

  | linear {op : OpInfo} {σ : Exp} {mu gr : Option Exp} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ}
      {qz : ChangeQ} {st : String} {rk : Option Exp} {gs : List Exp} {pg k : Exp} {qmu qG s2 kk Gq P : ℝ → ℝ}
      (hk : op.kind = "linear") (hst : structureOf op ctx.assumptions = pure st)
      (hrank : rankOf op ctx.assumptions = pure rk)
      (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (hf : ctx.factor = some k)
      (hpg : propagationGain (fans op).1 (fans op).2 ctx.assumptions = pure pg) (hmu : OptScale A r qmu mu)
      (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hP : Upper A r P pg)
      (hGq : UpperSum A r Gq gs)
      (hn : Nonneg q1.1 ∧ Nonneg (chq q1 0) ∧ Nonneg (chq q1 1) ∧ Nonneg (chq q1 2) ∧ Nonneg qmu ∧ Nonneg qG ∧
        Nonneg s2 ∧ Nonneg kk ∧ Nonneg Gq ∧ Nonneg P) (K : ℝ)
      (hidS : ∀ N : ℝ, 1 ≤ N → chq qz 0 N ≤ K * (Gq N * (kk N * qmu N * q1.1 N) + Gq N * (kk N * qG N * chq q1 0 N)))
      (hidL : ∀ N : ℝ, 1 ≤ N → chq qz 1 N ≤ K * (kk N * s2 N * P N * chq q1 1 N + Gq N * (kk N * qG N * chq q1 1 N)
        + kk N * s2 N * P N * chq q1 0 N))
      (hidP : ∀ N : ℝ, 1 ≤ N → chq qz 2 N ≤ K * (kk N * s2 N * P N * chq q1 2 N + Gq N * (kk N * qG N * chq q1 2 N))) :
      DeltaHyp A r op (some ⟨some σ, mu, gr⟩) ctx (q1 :: rest) qz

  | concat {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {q1 : ChangeQ} {rest : List ChangeQ} {qz : ChangeQ}
      {tot : Exp} (hk : op.kind = "concat") (htot : concatTotal op = pure tot) (ns : List (ℝ → ℝ))
      (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns op.inputSizes)
      (hn : ∀ q ∈ q1 :: rest, ∀ c, Nonneg (chq q c)) (K : ℝ)
      (hid : ∀ c (N : ℝ), 1 ≤ N → chq qz c N * N ^ val A r tot ≤
        K * ((((q1 :: rest).map (chq · c)).zip ns).map fun qn => qn.2 N * qn.1 N).sum) :
      DeltaHyp A r op p ctx (q1 :: rest) qz

/-- **Channel soundness of a change node from its per-op delta theorems.** -/
theorem deltaHyp_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx} {qIn : List ChangeQ}
    {qOut : ChangeQ} (hyp : DeltaHyp A r op p ctx qIn qOut) : DeltaChannelsSound A r op p ctx qIn qOut := by
  cases hyp with
  | linear hk hst hrank hug hf hpg hmu hG hs2 hkk hP hGq hn K hidS hidL hidP =>
    exact deltaHyp_linear_sound hk hst hrank hug hf hpg hmu hG hs2 hkk hP hGq hn K hidS hidL hidP
  | concat hk htot ns hns hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    have hvs' := hvs
    cases hvs with | @cons _ v1 _ vs' h1 _ =>
    simp only [List.map_cons] at h
    rw [delta_concat_run op hk] at h
    have hparts := forall₂_zip_concat_ch c hvs' hns (fun q hq => hn q hq c)
    simp only [List.map_cons] at hparts
    exact concat_sound hr op _ _ htot s ts s' h _ _ hparts K (by simpa using hid c)
  | add hk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_add_sound op hk _ _ _ _ _ _ _ _ s ts s' h _ _ _ (h1.ch c) (h2.ch c) (hn c) K (hid c)
  | act hk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    exact delta_act_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
  | passthrough hk hn K hid =>
    refine deltaChannelsSound_of_channels (by rcases hk with hk | hk | hk | hk <;> rw [hk] <;> decide)
      fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    rcases hk with hk | hk | hk | hk
    · exact delta_reshape_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
    · exact delta_expand_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
    · exact delta_rope_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
    · exact delta_offset_sound op hk _ _ _ _ _ _ s ts s' h _ _ (h1.ch c) (hn c) K (hid c)
  | bias hk hmu hn nmu K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    rw [chParam_some] at h
    exact delta_bias_sound op hk _ _ _ _ _ _ _ _ s ts s' h _ _ (muQ _ c) (h1.ch c) (muQ_scale' hmu c)
      ⟨hn c, muQ_nonneg nmu c⟩ K (hid c)
  | mul hk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_mul_sound op hk _ _ _ _ _ _ _ _ s ts s' h _ _ _ _ _ h1.fwd h2.fwd (h1.ch c) (h2.ch c)
      ⟨hn.1, hn.2.1, (hn.2.2 c).1, (hn.2.2 c).2⟩ K (hid c)
  | scale hk hf hkk hn hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    exact delta_scale_sound op hk _ { ctx with channel := chName c } hf _ _ _ _ _ s ts s' h _ _ _ (h1.ch c) hkk ⟨hn.2 c, hn.1⟩ (hid c)
  | gain hk hw hmu hG hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    rw [chParam_some] at h
    exact delta_gain_sound op hk _ _ _ _ _ _ _ _ s ts s' h _ _ _ (muQ _ c) _ _ hw (h1.ch c) (muQ_scale' hmu c)
      h1.fwd hG ⟨hn.1, hn.2.2.2.2 c, muQ_nonneg hn.2.1 c, hn.2.2.2.1, hn.2.2.1⟩ K (hid c)
  | lerp hk hw hmu hG hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    rw [chParam_some] at h
    exact delta_lerp_sound op hk _ _ _ _ _ _ _ _ _ _ s ts s' h _ _ _ _ (muQ _ c) _ _ _ (h1.ch c) (h2.ch c) hw
      (muQ_scale' hmu c) h1.fwd h2.fwd hG ⟨(hn.2.2.2.2.2 c).1, (hn.2.2.2.2.2 c).2, hn.1, muQ_nonneg hn.2.1 c,
        hn.2.2.2.1, hn.2.2.2.2.1, hn.2.2.1⟩ K (hid c)
  | contract hk ho hf hag hG hkk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_contract_sound op hk _ _ _ ho { ctx with channel := chName c } hf hag _ _ _ _ _ _ _ s ts s' h
      _ _ _ _ _ _ _ h1.fwd h2.fwd (h1.ch c) (h2.ch c) hG hkk
      ⟨hn.2.2.1, hn.2.2.2.1, (hn.2.2.2.2 c).1, (hn.2.2.2.2 c).2, hn.1, hn.2.1⟩ K (hid c)
  | attend hk hkeys hag hG hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 hvs => cases hvs with | cons h2 _ =>
    simp only [List.map_cons] at h
    exact delta_attend_sound op hk _ _ hkeys { ctx with channel := chName c } hag _ _ _ _ _ _ _ s ts s' h
      _ _ _ _ _ _ h1.fwd h2.fwd (h1.ch c) (h2.ch c) hG
      ⟨hn.2.1, hn.2.2.1, (hn.2.2.2 c).1, (hn.2.2.2 c).2, hn.1⟩ K (hid c)
  | softmax hk hkeys hnk hn K hid =>
    refine deltaChannelsSound_of_channels (by rw [hk]; decide) fun c vs hvs s ts s' h => ?_
    cases hvs with | cons h1 _ =>
    simp only [List.map_cons] at h
    exact delta_softmax_sound op hk _ hkeys _ _ _ _ _ _ s ts s' h _ _ _ (h1.ch c) hnk (hn c) K (hid c)

/-- **The change graph from the claims**: every op has its forward per-op hypotheses (`FwdHyp`) and its per-channel
    delta hypotheses (`DeltaHyp`), change quantities are nonnegative; then the forward scales and the three channels'
    changes the model propagates bound the real quantities. -/
theorem change_graph_sound_of_claims (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ) (ops : List FOp)
    (env final : List ChangeVal)
    (h : propagateV env (ops.map fun o => changeNode o.op o.inputs o.p o.ctx) = some final)
    (henv : ∀ i (hi : i < env.length), ChangeR A r (q i) env[i])
    (hfwd : ∀ k (hk : k < ops.length), FwdHyp A r ops[k].op ops[k].p ops[k].ctx
      ((ops[k].inputs.map q).map (·.1)) (q (env.length + k)).1)
    (hdel : ∀ k (hk : k < ops.length), DeltaHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q)
      (q (env.length + k)))
    (hnn : ∀ i, Nonneg (q i).2.1 ∧ Nonneg (q i).2.2.1 ∧ Nonneg (q i).2.2.2) :
    ∀ i (hi : i < final.length), ChangeR A r (q i) final[i] :=
  change_graph_sound q ops env final h henv fun k hk =>
    changeNode_localSound hr (hfwd k hk) (deltaHyp_sound hr (hdel k hk)) (hnn _) _

end TensorEngine.Rules
