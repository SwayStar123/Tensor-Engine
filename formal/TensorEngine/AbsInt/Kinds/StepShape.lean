/- Local soundness at step t of the shape-preserving kinds under `Pre/StepShape.lean`: the init part from
   `Kinds/Shape.lean`, the change part from the generated change rules (`change 0`; reshape:
   `RESHAPE_FORWARD` of the change; scale: `GAIN_FORWARD` of the factor and the change, each channel shifted by the
   factor) and the executed op acting on the change as on the input. -/
import TensorEngine.AbsInt.Pre.StepShape
import TensorEngine.AbsInt.Step
import TensorEngine.AbsInt.Deterministic
import TensorEngine.AbsInt.Kinds.Shape

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}

/-- A change node's value: the forward rule's exponent and each channel's max of `deltaChannels`. -/
theorem changeNode_some {vs : List ChangeVal} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (h : (changeNode op inputs p ctx).rule vs = some (f, ch)) :
    (forwardNode op inputs p ctx).rule (vs.map (·.1)) = some f ∧ ∃ tS tL tP tG de,
      (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2))
        p ctx).run {} = .ok ((tS, tL, tP, tG), de) ∧ ch = (maxList tS, maxList tL, maxList tP, maxList tG) := by
  simp only [changeNode] at h
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error => rw [hf] at h; cases h
  | ok fr =>
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1))
        (vs.map (·.2.2.2.2)) p ctx).run {} with
    | error => rw [hf, hd] at h; cases h
    | ok dr =>
      obtain ⟨fts, fe⟩ := fr
      obtain ⟨⟨tS, tL, tP, tG⟩, de⟩ := dr
      rw [hf, hd] at h
      simp only at h
      split_ifs at h with hreq
      obtain ⟨f', hf', hv⟩ := Option.map_eq_some_iff.mp h
      simp only [Prod.mk.injEq] at hv
      obtain ⟨rfl, rfl⟩ := hv
      simp only [Bool.and_eq_true] at hreq
      refine ⟨?_, tS, tL, tP, tG, de, rfl, rfl⟩
      simp only [forwardNode, hf, hreq.1, ite_true, hf']

theorem maxList_toList (o : Option Exp) : maxList o.toList = o := by cases o <;> rfl

theorem identity_deltaChannels (hk : ∃ rs, Gen.deltaRules op.kind = some rs ∧ rs.delta = .change 0) (xs : List Exp)
    (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok ((a.toList, b.toList, c.toList, e.toList), {}) := by
  obtain ⟨rs, hrs, hd⟩ := hk
  simp only [deltaChannels, delta, hrs, RuleSet.runDelta, hd]
  simp [eval, nth, need]
  rfl

/-- A change rule that is a claim `cl` of the change with the one term `x`: each channel `one.add` its input's. -/
theorem claimX_deltaChannels {cl : Claim} (hcl : cl.terms = [[("x", 1)]])
    (hk : ∃ rs, Gen.deltaRules op.kind = some rs ∧ rs.delta = .claim cl (.cons "x" (.change 0) .nil) true)
    (xs : List Exp) (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (((a.map (one.add ·)).toList,
      (b.map (one.add ·)).toList, (c.map (one.add ·)).toList, (e.map (one.add ·)).toList), {}) := by
  obtain ⟨rs, hrs, hd⟩ := hk
  simp only [deltaChannels, delta, hrs, RuleSet.runDelta, hd]
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases e with _ | e <;>
    simp [hcl, eval, nth, need, evalArgs, claimTerms, combinations, Claim.present, Claim.exponent,
      Claim.termValue] <;> rfl

theorem scale_deltaChannels (hk : op.kind = "scale") {k : Exp} (hf : ctx.factor = some k) (xs : List Exp)
    (a b c e : Option Exp) :
    (deltaChannels op xs [a] [b] [c] [e] p ctx).run {} = .ok (((a.map ((one.add k).add ·)).toList,
      (b.map ((one.add k).add ·)).toList, (c.map ((one.add k).add ·)).toList, (e.map ((one.add k).add ·)).toList),
      {}) := by
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c with _ | c <;> rcases e with _ | e <;>
    simp [deltaChannels, delta, hk, RuleSet.runDelta, eval, nth, need, hf, evalArgs, claimTerms, Claims.GAIN_FORWARD,
      combinations, Claim.present, Claim.exponent, Claim.termValue] <;> rfl

end rule

/-- A one-input step node's certificate: the input's `c0` (of order `needs` if changed, as `missing` checks), the
    own draws fresh, the change rule's value `(f, ch)` and the change constants `k` for it, and the certificate built
    from them. -/
theorem stepCertify_one {d : UpdateDecl} {μ : Measure Ω} {n : StepNode Ω} {j : ℕ} {t : Tensor Ω}
    {cs : List StepCert} {c : StepCert}
    (hcs : List.Forall₂ (fun t c => StepConc A r asm S μ t.2 (.ok c)) [(j, t)] cs) (hm : n.missing d cs = none)
    (hc : n.certify d cs = some c) :
    ∃ c0 f ch k, cs = [c0] ∧ ConcF A r asm S μ t.dim t.v0 c0.1 ∧ DConc A r asm μ t c0.2 ∧
      (c0.2.changed → c0.2.order = n.needs) ∧ n.rule.rule [c0.val] = some (f, ch) ∧ n.fresh [c0.1] = true ∧
      n.κΔ d [c0] = some k ∧
      c = (Cert.of f (n.κ [c0.1]) (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups (n.law [c0.1])
          (n.deps [c0.1]),
        ⟨ch, n.order, k.1, if n.twoSided d [c0] then k.2.1 else none, k.2.2,
          (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩) := by
  obtain ⟨c0, h0, rfl⟩ : ∃ c0, StepConc A r asm S μ t (.ok c0) ∧ cs = [c0] := by
    cases hcs with
    | cons h0 h1 => cases h1; exact ⟨_, h0, rfl⟩
  have hord : c0.2.changed → c0.2.order = n.needs := fun hch => by
    by_contra hne
    simp [StepNode.missing, hch, hne] at hm
  unfold StepNode.certify at hc
  split at hc
  · rename_i hf
    simp only [List.map_cons, List.map_nil, Option.bind_eq_some_iff, Option.map_eq_some_iff, List.flatMap_cons,
      List.flatMap_nil, List.append_nil] at hc hf
    obtain ⟨k, hk, ⟨f, ch⟩, he, rfl⟩ := hc
    exact ⟨c0, f, ch, k, rfl, h0.1, h0.2, hord, he, hf, hk, rfl⟩
  · simp at hc

/-- Init part of a one-input step certificate from the kind's init obligation, its stated assumptions widened by
    the change's. -/
theorem step_init {n : StepNode Ω} {μ : Measure Ω} {t : Tensor Ω} {od : ℝ → ℕ} {c0 : StepCert} {f : Exp}
    {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (hloc : n.toNode.LocalSound A r asm S μ ⟨[t.dim], [t.v0]⟩ od) (h0 : ConcF A r asm S μ t.dim t.v0 c0.1)
    (hm : n.toNode.missingFact [c0.1] = none) (hfr : n.fresh [c0.1] = true)
    (he : n.rule.rule [c0.val] = some (f, ch)) :
    ConcF A r asm S μ od (fun N ω => n.exec N ω [t.v0 N ω])
      (Cert.of f (n.κ [c0.1]) (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups (n.law [c0.1])
        (n.deps [c0.1])) := by
  have hf : (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule [c0.1.exp] = some f := (changeNode_some he).1
  have h := hloc [c0.1] _ (List.Forall₂.cons h0 List.Forall₂.nil) hm
    (by simp only [Node.certify, Node.rule, List.map_cons, List.map_nil, hfr, ↓reduceIte]; rw [hf]; rfl)
  have hw : ∀ (hasm : ∀ s ∈ (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups, asm s),
      ∀ s ∈ (n.stated ++ [c0.1].flatMap (·.stated)).eraseDups, asm s := fun hasm s hs => hasm s (by
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_eraseDups, List.mem_append] at hs ⊢
    tauto)
  exact ⟨fun hasm => h.1 (hw hasm), fun hasm => h.2 (hw hasm)⟩

omit [MeasurableSpace Ω] in
theorem dmom_nonneg (k : ℕ) (t : Tensor Ω) (N : ℝ) (ω : Ω) : 0 ≤ dmom k t N ω :=
  div_nonneg (Finset.sum_nonneg fun _ _ => pow_nonneg (abs_nonneg _) _) (Nat.cast_nonneg _)

theorem chanSum_nonneg (c : DCert) {N : ℝ} (hN : 0 ≤ N) : 0 ≤ chanSum A r c N :=
  List.sum_nonneg fun _ hx => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.mp hx
    exact Real.rpow_nonneg hN _

/-- The channels shifted by `s` (each `g e` of value `s + val e`) scale `chanSum` by `N^(k s)`. -/
theorem chanSum_shift {c c0 : DCert} (g : Exp → Exp) (s : ℝ) (hg : ∀ e, val A r (g e) = s + val A r e)
    (hord : c.order = c0.order)
    (hch : c.chans = (c0.chans.1.map g, c0.chans.2.1.map g, c0.chans.2.2.1.map g, c0.chans.2.2.2.map g))
    {N : ℝ} (hN : 0 < N) : chanSum A r c N = N ^ ((c0.order : ℝ) * s) * chanSum A r c0 N := by
  rcases c0 with ⟨⟨a, b, c', e⟩, k0, _, _, _, _⟩
  rcases c with ⟨ch, k, _, _, _, _⟩
  simp only at hch hord hg ⊢
  subst hch hord
  simp only [chanSum]
  have hp : ∀ x, N ^ ((k : ℝ) * val A r (g x)) = N ^ ((k : ℝ) * s) * N ^ ((k : ℝ) * val A r x) :=
    fun x => by rw [hg, mul_add, Real.rpow_add hN]
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c' with _ | c' <;> rcases e with _ | e <;>
    simp [List.filterMap, hp] <;> ring

/-- A change certificate transferred through a map scaling the change's moment by `F N`, within `[b, a] G N` beyond
    the new threshold, the channels' scale multiplied by `G N`. -/
theorem dconc_mul {μ : Measure Ω} {t t' : Tensor Ω} {c0 c : DCert} (F G : ℝ → ℝ) (a b : ℝ)
    (h0 : DConc A r asm μ t c0) (hord : c.order = c0.order) (hst : ∀ s ∈ c0.stated, s ∈ c.stated)
    (hN0 : c0.N0 ≤ c.N0) (hhi : c.hi = a * c0.hi) (hlo : ∀ l, c.lo = some l → ∃ l0, c0.lo = some l0 ∧ l = b * l0)
    (hb : c.lo.isSome → 0 < b) (hdm : ∀ N ω, dmom c0.order t' N ω = F N * dmom c0.order t N ω)
    (hcs : ∀ N : ℝ, 1 ≤ N → chanSum A r c N = G N * chanSum A r c0 N)
    (hF : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → 0 ≤ F N ∧ F N ≤ a * G N ∧ (c.lo.isSome → b * G N ≤ F N)) :
    DConc A r asm μ t' c := by
  intro hasm
  obtain ⟨hi, hh⟩ := h0 fun s hs => hasm s (hst s hs)
  rw [hord]
  have hfun : ∀ N, dmom c0.order t' N = fun ω => F N * dmom c0.order t N ω := fun N => funext (hdm N)
  refine ⟨fun N hN hN' => by rw [hfun]; exact (hi N hN (hN0.trans hN')).const_mul _,
    Within.mul hh F G hN0 hhi hlo hb fun N hN hN' => ?_⟩
  obtain ⟨hF0, hFa, hFb⟩ := hF N hN hN'
  exact ⟨by simp only [hfun, integral_const_mul], hcs N hN, integral_nonneg fun ω => dmom_nonneg _ _ _ ω,
    chanSum_nonneg c0 (by linarith), hF0, hFa, hFb⟩

/-- A certificate's lower constant, two-sided or not, is the constant map's. -/
theorem lo_of_ite {b : Bool} {x : Option ℝ} {l : ℝ} (h : (if b then x else none) = some l) : x = some l := by
  split_ifs at h
  exact h

/-- An unchanged certificate's channels' scale is zero. -/
theorem chanSum_unchanged {c : DCert} (h : c.changed = false) (N : ℝ) : chanSum A r c N = 0 := by
  rcases c with ⟨⟨a, b, c', e⟩, _, _, _, _, _⟩
  rcases a with _ | a <;> rcases b with _ | b <;> rcases c' with _ | c' <;> rcases e with _ | e <;>
    simp_all [DCert.changed, chanSum]

omit [MeasurableSpace Ω] in
/-- A change whose moment of some order is zero is zero, so its moment of every positive order is. -/
theorem dmom_eq_zero {k : ℕ} {t : Tensor Ω} {N : ℝ} {ω : Ω} (h : dmom k t N ω = 0) {k' : ℕ} (hk' : 0 < k') :
    dmom k' t N ω = 0 := by
  have hz : ∀ j ∈ Finset.range (t.dim N), t.vt N ω j - t.v0 N ω j = 0 := fun j hj => by
    have hd : (t.dim N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by have := Finset.mem_range.mp hj; omega)
    rw [dmom, div_eq_zero_iff, or_iff_left hd] at h
    exact abs_eq_zero.mp (eq_zero_of_pow_eq_zero
      ((Finset.sum_eq_zero_iff_of_nonneg fun i _ => pow_nonneg (abs_nonneg _) k).mp h j hj))
  unfold dmom
  rw [Finset.sum_eq_zero fun j hj => by rw [hz j hj, abs_zero, zero_pow hk'.ne'], zero_div]

/-- An unchanged input's certificate (any order) gives an unchanged output's of positive order through a map keeping
    a zero change zero: beyond the threshold both changes are zero almost surely. -/
theorem dconc_unchanged {μ : Measure Ω} {t t' : Tensor Ω} {c0 c : DCert} (h0 : DConc A r asm μ t c0)
    (hc0 : c0.changed = false) (hc : c.changed = false) (hk : 0 < c.order) (hst : ∀ s ∈ c0.stated, s ∈ c.stated)
    (hN0 : c0.N0 ≤ c.N0) (hlo : (∀ l, c0.lo = some l → 0 < l) → ∀ l, c.lo = some l → 0 < l)
    (hz : ∀ N ω, dmom c.order t N ω = 0 → dmom c.order t' N ω = 0) : DConc A r asm μ t' c := by
  intro hasm
  obtain ⟨hi, hlo0, hh⟩ := h0 fun s hs => hasm s (hst s hs)
  have hae : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → dmom c.order t' N =ᵐ[μ] 0 := fun N hN hN' => by
    have hN0' := hN0.trans hN'
    have hle := (hh N hN hN0').1
    rw [chanSum_unchanged hc0, mul_zero] at hle
    have h0' : dmom c0.order t N =ᵐ[μ] 0 :=
      (integral_eq_zero_iff_of_nonneg (fun ω => dmom_nonneg _ _ _ ω) (hi N hN hN0')).mp
        (le_antisymm hle (integral_nonneg fun ω => dmom_nonneg _ _ _ ω))
    filter_upwards [h0'] with ω hω using hz N ω (dmom_eq_zero hω hk)
  refine ⟨fun N hN hN' => (integrable_zero _ _ μ).congr (hae N hN hN').symm, hlo hlo0, fun N hN hN' => ?_⟩
  simp [integral_congr_ae (hae N hN hN'), chanSum_unchanged hc]

/-- Channels mapped by `g` are changed iff the input's are. -/
theorem changed_map {c c0 : DCert} (g : Exp → Exp)
    (hch : c.chans = (c0.chans.1.map g, c0.chans.2.1.map g, c0.chans.2.2.1.map g, c0.chans.2.2.2.map g)) :
    c.changed = c0.changed := by
  simp [DCert.changed, hch]

/-- A one-input change transfer: at the input's order when it is the output's (`hsame`), else for an unchanged
    input by `dconc_unchanged`. -/
theorem dconc_one {μ : Measure Ω} {t t' : Tensor Ω} {c0 c : DCert} (h0 : DConc A r asm μ t c0)
    (hord : c0.changed → c0.order = c.order) (hc : c.changed = c0.changed) (hk : 0 < c.order)
    (hst : ∀ s ∈ c0.stated, s ∈ c.stated) (hN0 : c0.N0 ≤ c.N0)
    (hlo : (∀ l, c0.lo = some l → 0 < l) → ∀ l, c.lo = some l → 0 < l)
    (hz : ∀ N ω, dmom c.order t N ω = 0 → dmom c.order t' N ω = 0)
    (hsame : c0.order = c.order → DConc A r asm μ t' c) : DConc A r asm μ t' c := by
  cases hch : c0.changed
  · exact dconc_unchanged h0 hch (hc.trans hch) hk hst hN0 hlo hz
  · exact hsame (hord hch)

omit [MeasurableSpace Ω] in
/-- The change channels of a one-input node whose change rule maps each channel by `g`. -/
theorem step_chans {n : StepNode Ω} {c0 : StepCert} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (g : Exp → Exp) (he : n.rule.rule [c0.val] = some (f, ch))
    (hd : ∀ (a b c e : Option Exp), ∃ de, (deltaChannels n.op.op [c0.1.exp] [a] [b] [c] [e] n.op.p n.op.ctx).run {} =
      .ok (((a.map g).toList, (b.map g).toList, (c.map g).toList, (e.map g).toList), de)) :
    ch = (c0.2.chans.1.map g, c0.2.chans.2.1.map g, c0.2.chans.2.2.1.map g, c0.2.chans.2.2.2.map g) := by
  obtain ⟨-, tS, tL, tP, tG, de, hdc, rfl⟩ := changeNode_some he
  obtain ⟨de', hd'⟩ := hd c0.2.chans.1 c0.2.chans.2.1 c0.2.chans.2.2.1 c0.2.chans.2.2.2
  simp only [List.map_cons, List.map_nil, StepCert.val] at hdc
  rw [hd'] at hdc
  simp only [Except.ok.injEq, Prod.mk.injEq] at hdc
  obtain ⟨⟨rfl, rfl, rfl, rfl⟩, -⟩ := hdc
  simp only [maxList_toList]

omit [MeasurableSpace Ω] in
/-- The channels of a one-input node whose change rule is a claim of the change with the one term `x`. -/
theorem claimX_chans {n : StepNode Ω} {c0 : StepCert} {f : Exp}
    {ch : Option Exp × Option Exp × Option Exp × Option Exp} {cl : Claim} (hcl : cl.terms = [[("x", 1)]])
    (hk : ∃ rs, Gen.deltaRules n.op.op.kind = some rs ∧ rs.delta = .claim cl (.cons "x" (.change 0) .nil) true)
    (he : n.rule.rule [c0.val] = some (f, ch)) :
    ch = (c0.2.chans.1.map (one.add ·), c0.2.chans.2.1.map (one.add ·), c0.2.chans.2.2.1.map (one.add ·),
      c0.2.chans.2.2.2.map (one.add ·)) :=
  step_chans _ he fun a b c e => ⟨_, claimX_deltaChannels hcl hk _ a b c e⟩

/-- The change constants `passκΔ`: the input's change certificate holds of a change of the same moments (at every
    order) and the same channels' scale. -/
theorem dconc_pass {d : UpdateDecl} {μ : Measure Ω} {n : StepNode Ω} {t t' : Tensor Ω} {c0 : StepCert}
    {ch : Option Exp × Option Exp × Option Exp × Option Exp} {k : ℝ × Option ℝ × ℝ} (hκΔ : n.κΔ = Pre.passκΔ)
    (hk : n.κΔ d [c0] = some k) (hd0 : DConc A r asm μ t c0.2)
    (hord0 : c0.2.changed → c0.2.order = n.needs) (hneeds : n.needs = n.order) (hpos : 0 < n.order)
    (hdm : ∀ k N ω, dmom k t' N ω = dmom k t N ω) (g : Exp → Exp) (hg : ∀ e, val A r (g e) = val A r e)
    (hch : ch = (c0.2.chans.1.map g, c0.2.chans.2.1.map g, c0.2.chans.2.2.1.map g, c0.2.chans.2.2.2.map g)) :
    DConc A r asm μ t' ⟨ch, n.order, k.1, if n.twoSided d [c0] then k.2.1 else none, k.2.2,
      (n.stated ++ (c0.1.stated ++ c0.2.stated)).eraseDups⟩ := by
  rw [hκΔ] at hk
  cases hk
  have hst := stated_sub (st := n.stated) (List.subset_append_right c0.1.stated c0.2.stated)
  refine dconc_one hd0 (fun h => (hord0 h).trans hneeds) (changed_map g hch) hpos hst le_rfl
    (fun h l hl => h l (lo_of_ite hl)) (fun N ω h => by rw [hdm, h]) fun hord => ?_
  refine dconc_mul (fun _ => 1) (fun _ => 1) 1 1 hd0 hord.symm hst le_rfl (one_mul _).symm
    (fun l hl => ⟨l, lo_of_ite hl, (one_mul l).symm⟩) (fun _ => one_pos) (fun N ω => by rw [hdm, one_mul])
    (fun N hN => ?_) fun _ _ _ => ⟨zero_le_one, by norm_num, fun _ => by norm_num⟩
  rw [chanSum_shift g 0 (fun e => by rw [hg, zero_add]) hord.symm hch (by linarith)]
  simp

/-- A change transfer bounded pointwise: the new moment within `[b, a]` times the input's (where a lower constant is
    asked) and measurable, the channels' scale the input's. -/
theorem dconc_le {μ : Measure Ω} {t t' : Tensor Ω} {c0 c : DCert} (a b : ℝ) (h0 : DConc A r asm μ t c0)
    (hord : c.order = c0.order) (hst : ∀ s ∈ c0.stated, s ∈ c.stated) (hN0 : c0.N0 ≤ c.N0)
    (hhi : c.hi = a * c0.hi) (ha : 0 ≤ a) (hlo : ∀ l, c.lo = some l → ∃ l0, c0.lo = some l0 ∧ l = b * l0)
    (hb : c.lo.isSome → 0 < b) (hmeas : ∀ N, AEStronglyMeasurable (dmom c0.order t' N) μ)
    (hdm : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → ∀ ω, 0 ≤ dmom c0.order t' N ω ∧
      dmom c0.order t' N ω ≤ a * dmom c0.order t N ω ∧
      (c.lo.isSome → b * dmom c0.order t N ω ≤ dmom c0.order t' N ω))
    (hcs : ∀ N : ℝ, 1 ≤ N → chanSum A r c N = chanSum A r c0 N) : DConc A r asm μ t' c := by
  intro hasm
  obtain ⟨hi, hlo0, hh⟩ := h0 fun s hs => hasm s (hst s hs)
  rw [hord]
  have hint : ∀ N : ℝ, 1 ≤ N → c.N0 ≤ N → Integrable (dmom c0.order t' N) μ := fun N hN hN' =>
    ((hi N hN (hN0.trans hN')).const_mul a).mono' (hmeas N) (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hdm N hN hN' ω).1]
      exact (hdm N hN hN' ω).2.1)
  refine ⟨hint, fun l hl => ?_, fun N hN hN' => ?_⟩
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl
    exact mul_pos (hb (by simp [hl])) (hlo0 l0 hl0)
  obtain ⟨hu, hd⟩ := hh N hN (hN0.trans hN')
  have hi0 := hi N hN (hN0.trans hN')
  rw [hcs N hN, hhi]
  refine ⟨?_, fun l hl => ?_⟩
  · calc ∫ ω, dmom c0.order t' N ω ∂μ ≤ ∫ ω, a * dmom c0.order t N ω ∂μ :=
          integral_mono (hint N hN hN') (hi0.const_mul a) fun ω => (hdm N hN hN' ω).2.1
      _ = a * ∫ ω, dmom c0.order t N ω ∂μ := integral_const_mul _ _
      _ ≤ a * (c0.hi * chanSum A r c0 N) := mul_le_mul_of_nonneg_left hu ha
      _ = _ := by ring
  · obtain ⟨l0, hl0, rfl⟩ := hlo l hl
    have hb0 := hb (by simp [hl])
    calc b * l0 * chanSum A r c0 N = b * (l0 * chanSum A r c0 N) := by ring
      _ ≤ b * ∫ ω, dmom c0.order t N ω ∂μ := mul_le_mul_of_nonneg_left (hd l0 hl0) hb0.le
      _ = ∫ ω, b * dmom c0.order t N ω ∂μ := (integral_const_mul _ _).symm
      _ ≤ _ := integral_mono (hi0.const_mul b) (hint N hN hN') fun ω => (hdm N hN hN' ω).2.2 (by simp [hl])

omit [MeasurableSpace Ω] in
/-- A step node's certificate from known inputs (any number): the rule's value, fresh own draws, the change
    constants, and the certificate built from them. -/
theorem stepCertify_eq {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert} {c : StepCert}
    (hc : n.certify d cs = some c) : ∃ f ch k, n.rule.rule (cs.map StepCert.val) = some (f, ch) ∧
      n.fresh (cs.map (·.1)) = true ∧ n.κΔ d cs = some k ∧
      c = (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
          (n.law (cs.map (·.1))) (n.deps (cs.map (·.1))),
        ⟨ch, n.order, k.1, if n.twoSided d cs then k.2.1 else none, k.2.2,
          (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups⟩) := by
  unfold StepNode.certify at hc
  split at hc
  · rename_i hf
    obtain ⟨k, hk, hk'⟩ := Option.bind_eq_some_iff.mp hc
    obtain ⟨⟨f, ch⟩, he, rfl⟩ := Option.map_eq_some_iff.mp hk'
    exact ⟨f, ch, k, he, hf, hk, rfl⟩
  · simp at hc

omit [MeasurableSpace Ω] in
/-- With no moment missing, every changed input's certificate is of order `needs`. -/
theorem order_of_missing {d : UpdateDecl} {n : StepNode Ω} {cs : List StepCert} (hm : n.missing d cs = none) :
    ∀ c ∈ cs, c.2.changed → c.2.order = n.needs := fun c hc hch => by
  by_contra hne
  have h : cs.any (fun c => c.2.changed && c.2.order != n.needs) = true :=
    List.any_eq_true.mpr ⟨c, hc, by simp [hch, hne]⟩
  simp [StepNode.missing, h] at hm

/-- Init part of a step certificate (any number of inputs) from the kind's init obligation, its stated assumptions
    widened by the changes'. -/
theorem step_init_list {n : StepNode Ω} {μ : Measure Ω} {ins : List (ℕ × Tensor Ω)} {od : ℝ → ℕ}
    {cs : List StepCert} {f : Exp} {ch : Option Exp × Option Exp × Option Exp × Option Exp}
    (hloc : n.toNode.LocalSound A r asm S μ ⟨ins.map (·.2.dim), ins.map (·.2.v0)⟩ od)
    (h0 : List.Forall₂ (fun t c => StepConc A r asm S μ t.2 (.ok c)) ins cs)
    (hm : n.toNode.missingFact (cs.map (·.1)) = none) (hfr : n.fresh (cs.map (·.1)) = true)
    (he : n.rule.rule (cs.map StepCert.val) = some (f, ch)) :
    ConcF A r asm S μ od (fun N ω => n.exec N ω (ins.map (·.2.v0 N ω)))
      (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups
        (n.law (cs.map (·.1))) (n.deps (cs.map (·.1)))) := by
  have hz : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) ((ins.map (·.2.dim)).zip (ins.map (·.2.v0)))
      (cs.map (·.1)) := by
    clear hloc hm hfr he
    induction h0 with
    | nil => exact .nil
    | cons h _ ih => exact .cons h.1 ih
  have hf : (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule ((cs.map (·.1)).map (·.exp)) = some f := by
    simpa [StepCert.val, List.map_map, Function.comp_def] using (changeNode_some he).1
  have h := hloc _ (Cert.of f (n.κ (cs.map (·.1))) (n.stated ++ (cs.map (·.1)).flatMap (·.stated)).eraseDups
    (n.law (cs.map (·.1))) (n.deps (cs.map (·.1)))) hz hm
    (by simp only [Node.certify, Node.rule, hfr, ↓reduceIte]; rw [hf]; rfl)
  have hw : ∀ (hasm : ∀ s ∈ (n.stated ++ cs.flatMap fun c => c.1.stated ++ c.2.stated).eraseDups, asm s),
      ∀ s ∈ (n.stated ++ (cs.map (·.1)).flatMap (·.stated)).eraseDups, asm s := fun hasm s hs => hasm s (by
    simp only [List.flatMap_map, List.mem_eraseDups, List.mem_append, List.mem_flatMap] at hs ⊢
    rcases hs with hs | ⟨c, hc, hs⟩
    · exact .inl hs
    · exact .inr ⟨c, hc, .inl hs⟩)
  rw [show (fun N ω => n.exec N ω (ins.map (·.2.v0 N ω))) =
    fun N ω => n.exec N ω ((Inputs.mk (ins.map (·.2.dim)) (ins.map (·.2.v0))).vals.map (· N ω)) from
      funext fun N => funext fun ω => by simp [List.map_map, Function.comp_def]]
  exact ⟨fun hasm => h.1 (hw hasm), fun hasm => h.2 (hw hasm)⟩

/-- An input's change certificate read at the node's order `k`: itself when changed (of order `k`), else at order
    `k` (its change is zero beyond its threshold). -/
theorem dconc_at {μ : Measure Ω} {t : Tensor Ω} {c : DCert} {k : ℕ} (h : DConc A r asm μ t c)
    (hord : c.changed → c.order = k) (hk : 0 < k) : DConc A r asm μ t { c with order := k } := by
  cases hch : c.changed
  · exact dconc_unchanged h hch hch hk (fun _ hs => hs) le_rfl id fun _ _ h => h
  · obtain ⟨ch, o, hi, lo, N0, st⟩ := c
    obtain rfl : o = k := hord hch
    exact h

/-- **A kind whose forward rule is `input 0` and change rule `change 0` at step t** (`Gen`'s rule tables), executed
    as the identity at init and at step t: the input's init and change certificates hold unchanged. -/
theorem identity_stepKindSound (k : String) (hf : ∃ rs, Gen.forwardRules k = some rs ∧ rs.forward = .input 0)
    (hd : ∃ rs, Gen.deltaRules k = some rs ∧ rs.delta = .change 0) :
    StepKindSound k (Pre.identityStep (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (identity_kindSound k hf A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, hdd, hv, -, hexec, -, -, hod⟩ := hpre
  cases hdd
  subst hod
  refine ⟨by simpa using hinit, dconc_pass hκΔ hk hd0 hord hneeds hpos (fun k N ω => ?_) id (fun _ => rfl)
    ((step_chans id he fun a b c e => ⟨_, by simpa using identity_deltaChannels (hkind ▸ hd) _ a b c e⟩).trans
      (by simp))⟩
  simp [dmom, hexT, hexec]

/-- The sum over the first `m` entries reindexed by a bijection `σ : Fin m → Fin n` is the sum over the first `n`. -/
theorem sum_range_reindex {m n : ℕ} (σ : Fin m → Fin n) (hσ : Function.Bijective σ) (w : ℕ → ℝ) :
    ∑ i ∈ Finset.range m, (if h : i < m then w (σ ⟨i, h⟩) else 0) = ∑ j ∈ Finset.range n, w j := by
  rw [Finset.sum_range, Finset.sum_range]
  simp only [Fin.is_lt, dite_true, Fin.eta]
  exact (Equiv.ofBijective σ hσ).sum_comp (fun j : Fin n => w j)

/-- **`reshape` at step t**, executed as `Ops.reindex` by a bijection at init and at step t: the change is reindexed
    too, so its moments are kept and the input's change certificate holds unchanged at the rule's channels
    (`RESHAPE_FORWARD` of the change). -/
theorem reshape_stepKindSound : StepKindSound "reshape" (Pre.reshapeStep (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord, he, hfr, hk, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (reshape_kindSound A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, hd, hv, -, σ, hσ, hexec, -, -⟩ := hpre
  cases hd
  have hbij : ∀ N, od N = t.dim N := fun N => by simpa using Fintype.card_congr (Equiv.ofBijective _ (hσ N))
  refine ⟨by simpa using hinit, dconc_pass hκΔ hk hd0 hord hneeds hpos (fun k N ω => ?_) (one.add ·)
    (fun _ => by simp) (claimX_chans rfl (by rw [hkind]; exact ⟨_, rfl, rfl⟩) he)⟩
  simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.reindex]
  have := sum_range_reindex (σ N) (hσ N) fun j => |t.vt N ω j - t.v0 N ω j| ^ k
  simp only [hbij N] at this ⊢
  rw [← this]
  refine congrArg (· / _) (Finset.sum_congr rfl fun i hi => ?_)
  have hi' : i < t.dim N := Finset.mem_range.mp hi
  simp only [hi', dite_true]

/-- `|y|^k` as the rpow `(y²)^(k/2)`. -/
theorem abs_pow_eq_sq_rpow (y : ℝ) (k : ℕ) : |y| ^ k = (y ^ 2) ^ ((k : ℝ) / 2) := by
  rw [← sq_abs, ← Real.rpow_natCast |y| 2, ← Real.rpow_mul (abs_nonneg _), ← Real.rpow_natCast]
  congr 1
  push_cast
  ring

/-- `(c N^(2v))^(k/2) = c^(k/2) N^(k v)`. -/
theorem rpow_half_split {c N v : ℝ} (k : ℕ) (hc : 0 ≤ c) (hN : 0 < N) :
    (c * N ^ (2 * v)) ^ ((k : ℝ) / 2) = c ^ ((k : ℝ) / 2) * N ^ ((k : ℝ) * v) := by
  rw [Real.mul_rpow hc (Real.rpow_nonneg hN.le _), ← Real.rpow_mul hN.le]
  congr 2
  ring

/-- **`scale` at step t**, executed as `Ops.scaleBy` by a deterministic `kf N` at init and at step t
    (`Pre.scale`: `kf²` within `[cLo, cHi] N^(2 val k)` beyond `N0`): the change is scaled too, so its k-th moment is
    `|kf|^k` times the input's; each channel is shifted by the factor (`GAIN_FORWARD` of the change), with upper
    constant `cHi^(k/2) hi`, lower `cLo^(k/2) lo`, threshold `max N0' N0`. -/
theorem scale_stepKindSound (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) :
    StepKindSound "scale" (Pre.scaleStep kf cHi cLo N0 (Ω := Ω)) := by
  rintro A r hr asm S d n μ U ins od hkind ⟨j, t, rfl, hpre, hexT, hκΔ, hneeds, hpos⟩ - - cs c hcs hm hc
  obtain ⟨c0, f, ch, κ, rfl, h0, hd0, hord0, he, hfr, hkΔ, rfl⟩ := stepCertify_one hcs hm hc
  have hinit := step_init (scale_kindSound kf cHi cLo N0 A r hr asm S n.toNode μ _ od hkind hpre)
    h0 (StepNode.missing_init hm) hfr he
  obtain ⟨dd, v, kx, hd, hv, -, hf, hexec, -, -, hod, hcLo, hk⟩ := hpre
  cases hd
  subst hod
  have hch := step_chans _ he fun a b c e => ⟨_, scale_deltaChannels hkind hf _ a b c e⟩
  refine ⟨by simpa using hinit, ?_⟩
  rw [hκΔ] at hkΔ
  cases hkΔ
  have hst := stated_sub (st := n.stated) (List.subset_append_right c0.1.stated c0.2.stated)
  refine dconc_one hd0 (fun h => (hord0 h).trans hneeds) (changed_map _ hch) hpos hst
    (le_max_left _ _) (fun h l hl => ?_) (fun N ω h => ?_) fun hord => ?_
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp (lo_of_ite hl)
    exact mul_pos (Real.rpow_pos_of_pos hcLo _) (h l0 hl0)
  · simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.scaleBy, ← sub_mul, abs_mul,
      mul_pow, ← Finset.sum_mul] at h ⊢
    rw [mul_div_right_comm, h, zero_mul]
  set o := c0.2.order
  refine dconc_mul (fun N => |kf N| ^ o) (fun N => N ^ ((o : ℝ) * val A r kx)) (cHi ^ ((o : ℝ) / 2))
    (cLo ^ ((o : ℝ) / 2)) hd0 hord.symm hst (le_max_left _ _) rfl
    (fun l hl => lo_map l (lo_of_ite hl)) (fun _ => Real.rpow_pos_of_pos hcLo _) (fun N ω => ?_)
    (fun N hN => chanSum_shift _ _ (fun e => by simp) hord.symm hch (by linarith)) fun N hN hN' => ?_
  · simp only [dmom, hexT, hexec, List.map_cons, List.map_nil, List.headD_cons, Ops.scaleBy, ← sub_mul, abs_mul,
      mul_pow, ← Finset.sum_mul]
    ring
  · have hN0 : N0 ≤ N := (le_max_right _ _).trans hN'
    have hNp : 0 < N := by linarith
    obtain ⟨hku, hkl⟩ := hk N hN hN0
    have hp := Real.rpow_pos_of_pos hNp (2 * val A r kx)
    have hcHi : 0 ≤ cHi := by
      by_contra hneg
      nlinarith [sq_nonneg (kf N)]
    refine ⟨pow_nonneg (abs_nonneg _) _, ?_, fun _ => ?_⟩
    · rw [abs_pow_eq_sq_rpow, ← rpow_half_split o hcHi hNp]
      exact Real.rpow_le_rpow (sq_nonneg _) hku (by positivity)
    · rw [abs_pow_eq_sq_rpow, ← rpow_half_split o hcLo.le hNp]
      exact Real.rpow_le_rpow (mul_nonneg hcLo.le hp.le) hkl (by positivity)

/-! ### Non-vacuity -/

/-- The witness input: one entry, `0` at init and `1` at step t. -/
abbrev unitStep : Tensor Ω := ⟨fun _ => 1, fun _ _ _ => 0, fun _ _ _ => 1⟩

/-- Its certificate: init exponent `1` (upper `1`), a function of no draw, a changed shared channel of exponent `1`,
    order 2, exact. -/
def unitStepCert : StepCert :=
  (⟨one, 1, none, 1, [], {}, some []⟩, ⟨(some one, none, none, none), 2, 1, some 1, 1, []⟩)

theorem unitStep_conc (A : Finset String) (r : String → ℝ) (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω)
    (μ : Measure Ω) [IsProbabilityMeasure μ] : StepConc A r asm S μ unitStep (.ok unitStepCert) := by
  refine ⟨⟨fun _ => ⟨fun _ _ => by simp [ms], ⟨fun _ h => by simp [unitStepCert] at h,
    fun N _ _ => ⟨by simp [ems, ms, unitStepCert], fun _ h => by simp [unitStepCert] at h⟩⟩⟩,
    fun _ => ⟨lawHolds_unknown _ _ _ _ _, depsHold_const S _ [] fun _ _ => 0,
      fun _ _ => measurable_const (a := fun _ => (0 : ℝ))⟩⟩,
    fun _ => ⟨fun N _ _ => ?_, fun l h => ?_, fun N _ _ => ?_⟩⟩
  · rw [show dmom unitStepCert.2.order unitStep N = fun _ : Ω => (1 : ℝ) from funext fun _ => by simp [dmom]]
    exact integrable_const _
  · simp only [unitStepCert, Option.some.injEq] at h
    simp [← h]
  · simp [dmom, unitStepCert, chanSum]

/-- `identityStep` holds, with a changed input meeting the node's order (no moment missing) and a certificate. -/
theorem identity_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl) (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "stop_gradient" ∧
      Pre.identityStep A r asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧ StepConc A r asm S μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  refine ⟨{
      op := ⟨{ kind := "stop_gradient" }, [0], none, {}⟩
      exec := fun _ _ xs => xs.headD fun _ => 0
      κ := Pre.passκ
      law := Pre.passLaw
      execT := fun _ _ _ xs => xs.headD fun _ => 0
      order := 2
      needs := 2
      κΔ := Pre.passκΔ }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨_, _, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩, rfl, rfl, rfl, two_pos⟩, rfl,
    unitStep_conc A r asm S μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "stop_gradient" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `reshapeStep` holds (the identity bijection of one entry), with a changed input and a certificate. -/
theorem reshape_step_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) [IsProbabilityMeasure μ] (d : UpdateDecl) (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "reshape" ∧
      Pre.reshapeStep A r asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧ StepConc A r asm S μ t (.ok c0) ∧
      n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs i => if h : i < 1 then
    Ops.reindex (fun _ : Fin 1 => (0 : Fin 1)) (fun t : Fin 1 => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0
  refine ⟨{
      op := ⟨{ kind := "reshape" }, [0], none, {}⟩
      exec := ex
      κ := Pre.passκ
      law := Pre.passLaw
      execT := fun _ => ex
      order := 2
      needs := 2
      κΔ := Pre.passκΔ }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨_, _, rfl, rfl, rfl, fun _ _ => 0,
      fun _ => ⟨fun a b _ => Subsingleton.elim a b, fun _ => ⟨0, Subsingleton.elim _ _⟩⟩, rfl, rfl, rfl⟩,
      rfl, rfl, rfl, two_pos⟩, rfl, unitStep_conc A r asm S μ, ?_, ?_⟩
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "reshape" } [0] none {}).rule [unitStepCert.val]).isSome)

/-- `scaleStep` holds on the growing ray with the multiplier `N^(-1/2)` (exponent `width (-1/2)`), with a changed
    input and a certificate. -/
theorem scale_step_witness (asm : String → Prop) (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω)
    [IsProbabilityMeasure μ] (d : UpdateDecl) (U : Update Ω) :
    ∃ (n : StepNode Ω) (t : Tensor Ω) (c0 : StepCert), n.op.op.kind = "scale" ∧
      Pre.scaleStep (fun N => N ^ (-1 / 2 : ℝ)) 1 1 1 wA wr asm S d n μ U [(0, t)] t.dim ∧ c0.2.changed ∧
      StepConc wA wr asm S μ t (.ok c0) ∧ n.missing d [c0] = none ∧ (n.certify d [c0]).isSome := by
  let ex : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs i => Ops.scaleBy ((xs.headD fun _ => 0) i) (N ^ (-1 / 2 : ℝ))
  refine ⟨{
      op := ⟨{ kind := "scale" }, [0], none, { factor := some (Mlp2.width (-1 / 2)) }⟩
      exec := ex
      κ := Pre.scaleκ 1 1 1
      law := Pre.scaleLaw 1
      execT := fun _ => ex
      order := 2
      needs := 2
      κΔ := Pre.scaleκΔ 1 1 1 }, unitStep, unitStepCert, rfl,
    ⟨0, unitStep, rfl, ⟨_, _, Mlp2.width (-1 / 2), rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, one_pos,
      fun N hN _ => ?_⟩, rfl, rfl, rfl, two_pos⟩, rfl, unitStep_conc wA wr asm S μ, ?_, ?_⟩
  · have hv : (2 : ℝ) * val wA wr (Mlp2.width (-1 / 2)) = -1 := by
      rw [val_width]; push_cast; norm_num
    rw [hv, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
    norm_num
  · simp [StepNode.missing, StepNode.live, unitStepCert, DCert.changed]
  · simp only [StepNode.certify]
    exact (by decide : ((changeNode { kind := "scale" } [0] none { factor := some (Mlp2.width (-1 / 2)) }).rule
      [unitStepCert.val]).isSome)

end TensorEngine.AbsInt
